"""Candidate retrieval for one destination in fixture or live mode.

Fixture mode replays a stored, sanitized pool and never calls a provider. Live
mode reads the Redis provider cache first; a miss reserves spend through the
fail-closed guard before calling SerpAPI, then caches the normalized result.
"""
import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx
from redis.asyncio import Redis

from services.common.contracts import (
    CandidatePool, EvidenceRef, FlightOption, LodgingOption, LodgingSearchScope, ProviderUsage, ToolEnvelope,
    ToolTripQuery,
)
from services.common.freshness import freshness_seconds, is_stale
from services.common.logging import event
from services.common.spend import SpendGuard
from services.tools.app import serpapi

FIXTURE_DIR = Path("fixtures")
SYNTHETIC_CASES = {
    "complete": FIXTURE_DIR / "m11-synthetic.json",
    "incomplete_fees": FIXTURE_DIR / "m11-incomplete-fees.json",
    # All four options of DUMMY-SCENARIO.md, so its two-budget result cards can be reproduced.
    "full_scenario": FIXTURE_DIR / "dummy-scenario-full.json",
}
CACHE_TTL_SECONDS = int(os.environ.get("PROVIDER_CACHE_TTL_SECONDS", 6 * 3600))
SERPAPI_URL = "https://serpapi.com/search.json"


class ProviderRejected(RuntimeError):
    """The provider answered but found nothing for this search, or refused its parameters.

    Not retried: the same query would get the same answer. Network errors, 429 and 5xx stay
    PROVIDER_ERROR, which the Planner retries once.
    """

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


class LimitReached(RuntimeError):
    pass


def trip_key(query: ToolTripQuery) -> dict:
    """The trip a fixture or cache entry covers; nearby-airport fields appear only when used."""
    key = query.model_dump(mode="json", include={"origin", "destination", "outbound_date", "return_date",
                                                  "adults", "rooms", "currency"})
    for name in ("origin_airports", "destination_airports", "stay_area"):
        if getattr(query, name):
            key[name] = getattr(query, name)
    if query.hotel_match == "only":
        # Recorded pools are city-wide searches; they never stand in for one named hotel's search.
        key["hotel_name"] = query.hotel_name
    return key


def error_envelope(query: ToolTripQuery, code: str, warning: str, usage: ProviderUsage | None = None) -> ToolEnvelope:
    return ToolEnvelope(schema_version=2, status="error", execution_mode=query.execution_mode, payload=None,
                        evidence_refs=[], warnings=[warning], usage=usage or ProviderUsage(), error_code=code)


def fixture_envelope(query: ToolTripQuery, fixture_case: str) -> ToolEnvelope:
    """A recorded pool, with a preferred named hotel marked when the recording lists it."""
    if query.hotel_match == "only":
        return error_envelope(query, "FIXTURE_NOT_AVAILABLE",
                              f"Recorded sample prices don't include a search for {query.hotel_name}; "
                              "live prices are needed to price one named hotel.")
    envelope = _recorded_envelope(query, fixture_case)
    if query.hotel_match != "prefer" or envelope.payload is None:
        return envelope
    scope = LodgingSearchScope(destination=query.destination, check_in=query.outbound_date,
                               check_out=query.return_date, adults=query.adults, rooms=query.rooms,
                               currency=query.currency, hotel_name=query.hotel_name, hotel_match="prefer")
    lodging, note = serpapi.select_named(envelope.payload.lodging, scope)
    return envelope.model_copy(update={"payload": envelope.payload.model_copy(update={"lodging": lodging}),
                                       "warnings": [*envelope.warnings, *([note] if note else [])]})


def _recorded_envelope(query: ToolTripQuery, fixture_case: str) -> ToolEnvelope:
    """A sample pool for this exact trip, else the small synthetic fixture when it matches."""
    key = trip_key(query)
    for path in sorted((FIXTURE_DIR / "samples").glob("*.json")):
        raw = json.loads(path.read_text())
        if raw["request_key"] == key:
            return ToolEnvelope(
                schema_version=2, status="ok", execution_mode="fixture", provider=raw["provider"],
                captured_at=raw["captured_at"],
                payload=CandidatePool(candidate_pool_id=raw["dataset_id"], flights=raw["flights"],
                                      lodging=raw["lodging"]),
                evidence_refs=raw["evidence_refs"],
                warnings=["Synthetic sample prices with fictional stays; not live offers."])
    raw = json.loads(SYNTHETIC_CASES[fixture_case].read_text())
    if raw["request_key"] != key:
        covered = ", ".join(sorted(f"{item['request_key']['origin']}→{item['request_key']['destination']} "
                                   f"{item['request_key']['outbound_date']}–{item['request_key']['return_date']}, "
                                   f"{item['request_key']['adults']} adults, {item['request_key']['rooms']} room(s)"
                                   for item in fixture_catalog()))
        return error_envelope(query, "FIXTURE_NOT_AVAILABLE",
                              f"Fixture mode has no recorded prices for this trip. Recorded trips: {covered}.")
    refs = sorted({ref for option in [*raw["flights"], *raw["lodging"]] for ref in option["evidence_refs"]})
    return ToolEnvelope(
        schema_version=2, status="ok", execution_mode="fixture",
        payload=CandidatePool(candidate_pool_id=raw["dataset_id"], flights=raw["flights"], lodging=raw["lodging"]),
        evidence_refs=[EvidenceRef(
            evidence_id=ref, origin="synthetic", sanitizer_version=raw["sanitizer_version"],
            sanitized_payload_key=f"{SYNTHETIC_CASES[fixture_case]}#{'flights' if ':flight:' in ref else 'lodging'}/"
                                  f"{ref.rsplit(':', 1)[-1]}",
        ) for ref in refs],
        warnings=["Synthetic development data; prices are not live offers."])


def fixture_catalog() -> list[dict]:
    paths = [*sorted((FIXTURE_DIR / "samples").glob("*.json")), SYNTHETIC_CASES["complete"]]
    return [json.loads(path.read_text()) for path in paths]


class LiveRetriever:
    def __init__(self, redis: Redis, guard: SpendGuard, api_key: str | None, http: httpx.AsyncClient | None = None):
        self.redis = redis
        self.guard = guard
        self.api_key = api_key
        self.http = http or httpx.AsyncClient(timeout=45)

    async def _search(self, params: dict, request_id: str, usage: ProviderUsage, kind: str = "options") -> dict:
        """A sanitized-mapping input: cached normalized result, or one guarded provider call."""
        cache_key = f"provider:v2:{serpapi.request_key(params)}"
        try:
            cached = await self.redis.get(cache_key)
        except Exception:
            cached = None  # Losing the cache costs a call, never correctness.
        if cached:
            try:
                record = json.loads(cached)
                captured = datetime.fromisoformat(record["captured_at"])
                if not is_stale(captured):
                    usage.cache_hits += 1
                    return record
            except (KeyError, TypeError, ValueError):
                pass
        outcome = await self.guard.reserve_provider_call(request_id)
        if outcome != "OK":
            raise LimitReached(outcome)
        usage.provider_calls += 1
        usage.estimated_cost_usd += self.guard.limits.provider_call_usd
        response = await self.http.get(SERPAPI_URL, params={**params, "api_key": self.api_key})
        payload = response.json()
        if response.status_code == 429 or response.status_code >= 500:
            raise RuntimeError("provider unavailable")
        if response.status_code != 200 or serpapi.provider_error(payload):
            raise ProviderRejected(kind)
        record = {"captured_at": datetime.now(timezone.utc).isoformat(), "response": {
            # Only the allowlisted parts the mappers read are kept; tokens and URLs are dropped.
            "search_metadata": {"id": payload.get("search_metadata", {}).get("id")},
            "search_parameters": {k: v for k, v in payload.get("search_parameters", {}).items()
                                  if k in params and k != "api_key"},
            "best_flights": [_flight_fields(item) for item in payload.get("best_flights") or []],
            "other_flights": [_flight_fields(item) for item in payload.get("other_flights") or []],
            "properties": [_property_fields(item) for item in (payload.get("properties") or [])[:20]],
            # A query naming one property can return its details at the top level instead of a list.
            **({"property": _property_fields(payload)}
               if not payload.get("properties") and payload.get("name") else {}),
        }}
        try:
            await self.redis.set(cache_key, json.dumps(record), ex=min(CACHE_TTL_SECONDS, freshness_seconds()))
        except Exception:
            pass
        return record

    async def retrieve(self, query: ToolTripQuery) -> ToolEnvelope:
        usage = ProviderUsage()
        if not self.api_key:
            return error_envelope(query, "PROVIDER_ERROR", "Live mode is not configured on the Tool Service.")
        try:
            flights_record = await self._search(serpapi.flight_params(query), query.request_id, usage, "flights")
            flights, flight_refs = serpapi.map_flights(flights_record["response"], query,
                                                       flights_record["captured_at"])
            arrivals, unknown = serpapi.arrival_coverage(flights_record["response"], query)
            if not flights:
                return ToolEnvelope(
                    schema_version=2, status="partial", execution_mode="live", provider=serpapi.PROVIDER,
                    captured_at=flights_record["captured_at"],
                    payload=CandidatePool(candidate_pool_id="serpapi:" + serpapi.request_key(serpapi.flight_params(query)),
                                          flights=[], lodging=[]),
                    evidence_refs=flight_refs, usage=usage,
                    warnings=["The provider returned no priced flights for this trip; I did not search hotels."])
            arrival = min(arrivals) if arrivals else query.outbound_date
            selected, flight_refs = (serpapi.map_flights(flights_record["response"], query,
                                                            flights_record["captured_at"], arrival_filter=arrival)
                                     if arrivals else (flights, flight_refs))
            if arrival >= query.return_date:
                return ToolEnvelope(
                    schema_version=2, status="partial", execution_mode="live", provider=serpapi.PROVIDER,
                    captured_at=flights_record["captured_at"],
                    payload=CandidatePool(candidate_pool_id="serpapi:" + serpapi.request_key(serpapi.flight_params(query)),
                                          flights=selected, lodging=[]),
                    evidence_refs=flight_refs, usage=usage,
                    warnings=[f"Your flight lands {arrival:%B} {arrival.day}, on or after the day you'd leave. "
                              "I did not search hotels or make a trip total for this date."])
            scope = LodgingSearchScope(destination=query.destination, check_in=arrival, check_out=query.return_date,
                                       adults=query.adults, rooms=query.rooms, currency=query.currency,
                                       stay_area=query.stay_area, hotel_name=query.hotel_name,
                                       hotel_match=query.hotel_match)
            hotel_search = serpapi.hotel_params(scope)
            hotels_record = await self._search(hotel_search, query.request_id, usage, "hotels")
            stays, stay_refs = serpapi.map_hotels(hotels_record["response"], scope, hotels_record["captured_at"])
            stays, hotel_note = serpapi.select_named(stays, scope)
            stay_refs = [ref for ref in stay_refs
                         if any(ref.evidence_id in stay.evidence_refs for stay in stays)] if stays else []
        except LimitReached as exc:
            event("tool-service", "provider_limit", query.request_id, query.trace_id, limit=str(exc))
            return error_envelope(query, "PROVIDER_LIMIT_REACHED",
                                  f"Live search limit reached ({exc}); no further provider call was made.", usage)
        except ProviderRejected as exc:
            event("tool-service", "provider_no_results", query.request_id, query.trace_id, kind=exc.kind)
            return error_envelope(query, "PROVIDER_NO_RESULTS",
                                  f"The provider found no {exc.kind} from {query.origin} to {query.destination} "
                                  "for the dates searched.", usage)
        except serpapi.CurrencyMismatch:
            return error_envelope(query, "PROVIDER_CURRENCY_MISMATCH", "The provider returned prices in a different currency; "
                                  "no prices were used.", usage)
        except Exception as exc:
            event("tool-service", "provider_error", query.request_id, query.trace_id, error_type=type(exc).__name__)
            return error_envelope(query, "PROVIDER_ERROR", "The live provider could not be reached.", usage)
        captured_at = min(flights_record["captured_at"], hotels_record["captured_at"])
        pool_id = "serpapi:" + serpapi.request_key({**serpapi.flight_params(query), **hotel_search,
                                                     "captured_at": captured_at})
        event("tool-service", "live_candidates", query.request_id, query.trace_id, tool_call_id=query.tool_call_id,
              flights=len(selected), lodging=len(stays), provider_calls=usage.provider_calls,
              cache_hits=usage.cache_hits)
        warnings = []
        if len(arrivals) > 1:
            warnings.append(f"For the {query.outbound_date:%B} {query.outbound_date.day} departure, I priced flights "
                            f"landing {arrival:%B} {arrival.day}; flights landing on other days aren't included.")
        if unknown and arrivals:
            warnings.append("Some flights had no landing time and were not included in this hotel price.")
        if not arrivals:
            warnings.append("The provider gave no flight landing times, so hotel check-in uses the outbound date.")
        if hotel_note:
            warnings.append(hotel_note)
        elif not stays:
            warnings.append("The provider returned no lodging for this stay; no trip total was made.")
        return ToolEnvelope(
            schema_version=2, status="ok" if selected and stays else "partial", execution_mode="live",
            provider=serpapi.PROVIDER, captured_at=captured_at,
            payload=CandidatePool(candidate_pool_id=pool_id, flights=selected, lodging=stays),
            evidence_refs=[*flight_refs, *stay_refs], usage=usage, warnings=warnings)


def _flight_fields(item: dict) -> dict:
    segments = item.get("flights") or []

    def final_time(index: int, segment: dict) -> str | None:
        if index != len(segments) - 1:
            return None
        value = (segment.get("arrival_airport") or {}).get("time")
        return value if serpapi.local_arrival_date(value) is not None else None

    return {"price": item.get("price"), "type": item.get("type"), "flights": [{
        "airline": segment.get("airline"),
        "departure_airport": {"id": (segment.get("departure_airport") or {}).get("id")},
        "arrival_airport": {"id": (segment.get("arrival_airport") or {}).get("id"),
                            "time": final_time(index, segment)},
    } for index, segment in enumerate(segments)]}


def _property_fields(item: dict) -> dict:
    return {"name": item.get("name"), "type": item.get("type"), "overall_rating": item.get("overall_rating"),
            "extracted_hotel_class": item.get("extracted_hotel_class"),
            "total_rate": {"extracted_lowest": (item.get("total_rate") or {}).get("extracted_lowest")},
            "rate_per_night": {"extracted_lowest": (item.get("rate_per_night") or {}).get("extracted_lowest")}}


def usage_total(envelopes: list[ToolEnvelope]) -> Decimal:
    return sum((item.usage.estimated_cost_usd for item in envelopes), Decimal("0"))

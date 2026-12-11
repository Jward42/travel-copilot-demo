"""SerpAPI Google Flights and Google Hotels mapping.

Raw provider responses are untrusted. Only allowlisted fields cross into typed
options; free text is reduced to short, sanitized display strings and never
becomes an instruction. Each quote declares its basis and scope:

- Flight `price` for a round-trip search is the displayed whole-party amount.
  The response does not label the passenger unit, so the scope is `inferred`.
- Hotel `total_rate` is the displayed full-stay amount. Listings do not prove
  room capacity, room count, or every mandatory fee, so those stay unknown.
"""
import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from services.common.contracts import (
    EvidenceRef, FlightOption, FlightQuote, LodgingOption, LodgingQuote, LodgingSearchScope, Money, PriceBasis,
    ToolTripQuery, hotel_key,
)
from services.tools.app.airports import CITIES, hotel_query

PROVIDER = "SerpAPI"
SANITIZER_VERSION = "serpapi-allowlist-v1"
MAX_OPTIONS = 8
# With several airports, options are kept per airport pair so no airport drops out (the provider test's
# first-8 cap dropped LGA entirely), up to an overall cap.
MAX_PER_AIRPORT_PAIR = 3
MAX_GROUP_OPTIONS = 12
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩]")
MARKUP = re.compile(r"<[^>]*>|[{}\[\]`]")
# Prices come only from typed amount fields; money written inside a name is provider text, not evidence.
MONEY_TEXT = re.compile(r"(?:US\$|USD|\$|€|£)\s?\d[\d,.]*|\d[\d,.]*\s?(?:USD|dollars|euros)\b", re.IGNORECASE)


def clean_text(value: object, limit: int = 80) -> str | None:
    """A short display string: no control or bidi characters, markup, template braces, or money amounts."""
    if not isinstance(value, str):
        return None
    text = MONEY_TEXT.sub("[amount removed]", MARKUP.sub(" ", CONTROL.sub(" ", value)))
    text = " ".join(text.split())
    return text[:limit].rstrip() or None


def flight_params(query: ToolTripQuery) -> dict:
    # Budgets never appear here: one search serves every budget for this destination.
    # A nearby-airport group is one search: SerpAPI accepts comma-separated airports.
    return {"engine": "google_flights", "departure_id": ",".join(query.origin_airports or [query.origin]),
            "arrival_id": ",".join(query.destination_airports or [query.destination]),
            "outbound_date": query.outbound_date.isoformat(), "return_date": query.return_date.isoformat(),
            "type": "1", "adults": str(query.adults), "currency": query.currency, "gl": "us", "hl": "en"}


def hotel_params(scope: LodgingSearchScope) -> dict:
    place = f"hotels in {scope.stay_area}" if scope.stay_area else hotel_query(scope.destination)
    if scope.hotel_match == "only" and scope.hotel_name:
        # One search for the named property, in the same place: "Conrad, Las Vegas".
        place = f"{scope.hotel_name}, {scope.stay_area or CITIES.get(scope.destination) or scope.destination}"
    return {"engine": "google_hotels", "q": place,
            "check_in_date": scope.check_in.isoformat(), "check_out_date": scope.check_out.isoformat(),
            "adults": str(scope.adults), "currency": scope.currency, "gl": "us", "hl": "en"}


def request_key(params: dict) -> str:
    """Stable identity of a provider query; credentials are never part of it."""
    canonical = json.dumps({k: v for k, v in sorted(params.items()) if k != "api_key"}, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def provider_error(response: dict) -> bool:
    return bool(response.get("error")) or response.get("search_metadata", {}).get("status") == "Error"


def _amount(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    if not amount.is_finite() or amount <= 0:
        return None
    return amount.quantize(Decimal("0.01"))


def _echo(response: dict, key: str, requested: str) -> str:
    return str(response.get("search_parameters", {}).get(key, requested))


class CurrencyMismatch(ValueError):
    pass


def _check_currency(response: dict, requested: str) -> None:
    if _echo(response, "currency", requested).upper() != requested:
        raise CurrencyMismatch("The provider returned prices in a different currency.")


def _evidence(search_id: str, path: str, captured_at) -> EvidenceRef:
    return EvidenceRef(evidence_id=f"serpapi:{search_id}:{path}", origin="provider", provider=PROVIDER,
                       captured_at=captured_at, sanitizer_version=SANITIZER_VERSION,
                       sanitized_payload_key=f"serpapi:search/{search_id}#{path}")


ARRIVAL_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?$")


def local_arrival_date(value: object) -> date | None:
    """Use the provider's destination-local wall date, never a duration or guessed zone."""
    if not isinstance(value, str) or not ARRIVAL_TIME.fullmatch(value):
        return None
    try:
        return datetime.fromisoformat(value.replace(" ", "T")).date()
    except ValueError:
        return None


def arrival_coverage(response: dict, query: ToolTripQuery) -> tuple[set[date], int]:
    """Landing-date groups among priced, routed flights; count flights without a date."""
    _check_currency(response, query.currency)
    origins = set(query.origin_airports or [query.origin])
    destinations = set(query.destination_airports or [query.destination])
    dates, unusable = set(), 0
    for group in ("best_flights", "other_flights"):
        for raw in response.get(group) or []:
            segments = raw.get("flights") or []
            if not segments or _amount(raw.get("price")) is None or raw.get("type") != "Round trip":
                continue
            first = segments[0].get("departure_airport") or {}
            last = segments[-1].get("arrival_airport") or {}
            arrival = local_arrival_date(last.get("time"))
            if first.get("id") not in origins or last.get("id") not in destinations:
                continue
            if arrival is not None:
                dates.add(arrival)
            else:
                unusable += 1
    return dates, unusable


def map_flights(response: dict, query: ToolTripQuery, captured_at,
                arrival_filter: date | None = None) -> tuple[list[FlightOption], list[EvidenceRef]]:
    _check_currency(response, query.currency)
    search_id = clean_text(response.get("search_metadata", {}).get("id"), 64) or "unknown"
    adults = int(_echo(response, "adults", str(query.adults)))
    outbound = date.fromisoformat(_echo(response, "outbound_date", query.outbound_date.isoformat()))
    returning = date.fromisoformat(_echo(response, "return_date", query.return_date.isoformat()))
    valid = []
    for group in ("best_flights", "other_flights"):
        for index, raw in enumerate(response.get(group) or []):
            segments = raw.get("flights") or []
            amount = _amount(raw.get("price"))
            if not segments or amount is None or raw.get("type") != "Round trip":
                continue
            first, last = segments[0].get("departure_airport") or {}, segments[-1].get("arrival_airport") or {}
            if arrival_filter is not None and local_arrival_date(last.get("time")) != arrival_filter:
                continue
            if (first.get("id") not in (query.origin_airports or [query.origin])
                    or last.get("id") not in (query.destination_airports or [query.destination])):
                continue
            valid.append((group, index, segments, amount, first, last))
    grouped = len(query.origin_airports) > 1 or len(query.destination_airports) > 1
    if grouped:
        # Round robin over airport pairs: every pair's best option comes before any pair's second, so a
        # pair (an airport near the stay, for example) is never crowded out by the provider's order.
        rank: dict[tuple, int] = {}
        ranked = []
        for position, item in enumerate(valid):
            pair = (item[4].get("id"), item[5].get("id"))
            rank[pair] = rank.get(pair, 0) + 1
            if rank[pair] <= MAX_PER_AIRPORT_PAIR:
                ranked.append((rank[pair], position))
        keep = {position for _, position in sorted(ranked)[:MAX_GROUP_OPTIONS]}
        valid = [item for position, item in enumerate(valid) if position in keep]
    options, evidence = [], []
    for group, index, segments, amount, first, last in valid[:MAX_GROUP_OPTIONS if grouped else MAX_OPTIONS]:
        airlines = []
        for segment in segments:
            name = clean_text(segment.get("airline"), 40)
            if name and name not in airlines:
                airlines.append(name)
        path = f"{group}[{index}]"
        evidence.append(_evidence(search_id, path, captured_at))
        options.append(FlightOption(
            candidate_id=f"{query.destination}-F{len(options) + 1}",
            origin=clean_text(first.get("id"), 3) or "", destination=clean_text(last.get("id"), 3) or "",
            airlines=airlines[:4], stops_each_way=len(segments) - 1, stops_basis="outbound_only",
            arrival_date=local_arrival_date(last.get("time")),
            quote=FlightQuote(
                money=Money(amount=f"{amount}", currency=query.currency, price_basis=PriceBasis.TOTAL),
                amount_scope="full_party", scope_evidence="inferred", queried_adults=adults,
                itinerary_kind="round_trip", outbound_date=outbound, return_date=returning,
                mandatory_fee_status="unknown"),
            evidence_refs=[evidence[-1].evidence_id],
        ))
    return options, evidence


def map_hotels(response: dict, scope: LodgingSearchScope, captured_at) -> tuple[list[LodgingOption], list[EvidenceRef]]:
    _check_currency(response, scope.currency)
    search_id = clean_text(response.get("search_metadata", {}).get("id"), 64) or "unknown"
    adults = int(_echo(response, "adults", str(scope.adults)))
    check_in = date.fromisoformat(_echo(response, "check_in_date", scope.check_in.isoformat()))
    check_out = date.fromisoformat(_echo(response, "check_out_date", scope.check_out.isoformat()))
    options, evidence = [], []
    # A query that names one property can return that property's details instead of a list.
    listed = [(f"properties[{index}]", raw) for index, raw in enumerate(response.get("properties") or [])]
    if not listed and isinstance(response.get("property"), dict):
        listed = [("property", response["property"])]
    for path, raw in listed:
        name = clean_text(raw.get("name"), 120)
        if len(options) >= MAX_OPTIONS and not (scope.hotel_match == "prefer" and scope.hotel_name and name
                                                 and matches_hotel(scope.hotel_name, name)):
            continue  # Past the cap, only a preferred named hotel is still kept.
        total = _amount((raw.get("total_rate") or {}).get("extracted_lowest"))
        nightly = _amount((raw.get("rate_per_night") or {}).get("extracted_lowest"))
        if not name or (total is None and nightly is None):
            continue
        rating = raw.get("overall_rating")
        stars = raw.get("extracted_hotel_class")
        evidence.append(_evidence(search_id, path, captured_at))
        options.append(LodgingOption(
            candidate_id=f"{scope.destination}-H{len(options) + 1}", name=name,
            property_type=clean_text(raw.get("type"), 40),
            guest_rating=_amount(rating) if isinstance(rating, (int, float)) and 0 < rating <= 5 else None,
            hotel_class=stars if isinstance(stars, int) and not isinstance(stars, bool) and 1 <= stars <= 5 else None,
            quote=LodgingQuote(
                # A nightly-only amount stays per_night, so it can never enter a total.
                money=Money(amount=f"{total if total is not None else nightly}", currency=scope.currency,
                            price_basis=PriceBasis.TOTAL),
                amount_scope="full_stay" if total is not None else "per_night",
                quoted_guests=adults, quoted_rooms=None, room_capacity=None,
                check_in=check_in, check_out=check_out, nights=(check_out - check_in).days,
                mandatory_fee_status="unknown"),
            evidence_refs=[evidence[-1].evidence_id],
        ))
    return options, evidence


def _words(name: str) -> list[str]:
    return [word for word in hotel_key(name).split() if word not in ("hotel", "resort", "and", "casino", "spa")]


def matches_hotel(requested: str, listed: str) -> bool:
    """Every word of the requested name appears in the listed property's name."""
    wanted, words = _words(requested), _words(listed)
    return bool(wanted) and all(word in words for word in wanted)


def select_named(stays: list[LodgingOption], scope: LodgingSearchScope) -> tuple[list[LodgingOption], str | None]:
    """Mark or keep the named hotel; never substitute another property for it.

    "only": the one listed property that matches; an exact or leading-name match settles several
    matches ("Wynn Las Vegas" over "Encore at Wynn"), otherwise the traveler is asked which one.
    "prefer": every stay stays, and the matching ones are marked to rank first.
    """
    if not scope.hotel_name or not scope.hotel_match:
        return stays, None
    dates = f"{scope.check_in:%b} {scope.check_in.day}–{scope.check_out:%b} {scope.check_out.day}"
    found = [stay for stay in stays if matches_hotel(scope.hotel_name, stay.name)]
    if scope.hotel_match == "prefer":
        marked = [stay.model_copy(update={"requested": True}) if stay in found else stay for stay in stays]
        note = None if found else (f"{scope.hotel_name} wasn't among the hotels found for {dates}; other hotels "
                                   f"are shown. You can ask to price only {scope.hotel_name}, searched by name.")
        return marked, note
    names = {stay.name for stay in found}
    if len(names) > 1:
        wanted = " ".join(_words(scope.hotel_name))
        exact = [stay for stay in found if " ".join(_words(stay.name)) == wanted]
        leading = [stay for stay in found if " ".join(_words(stay.name)).startswith(wanted)]
        settled = exact if len({stay.name for stay in exact}) == 1 else (
            leading if len({stay.name for stay in leading}) == 1 else [])
        if not settled:
            listed = "; ".join(sorted(names)[:3])
            return [], (f"Several hotels match {scope.hotel_name}: {listed}. Tell me which one, and I'll price it.")
        found = settled
    priced = [stay.model_copy(update={"requested": True}) for stay in found if stay.quote.amount_scope == "full_stay"]
    if not priced:
        return [], (f"{scope.hotel_name} had no complete price for {dates}." if found
                    else f"{scope.hotel_name} wasn't found with a price for {dates}.")
    return priced[:1], None

"""Budgeted live check that SerpAPI still returns the fields the adapters map.

    SERPAPI_API_KEY=... uv run --no-sync python -m scripts.check_provider_schema

Makes exactly two searches (one Google Flights, one Google Hotels) for SFO → SEA about
30 days ahead, 2 adults, 3 nights. Required fields must be present, and the mappers must
still produce at least one whole-party round-trip flight and one full-stay lodging
option. Optional fields (star class, rating, property type) are reported by coverage.
No response is stored; the JSON summary carries only field coverage and counts. A
missing key is reported as unverified and exits non-zero rather than passing.
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

import httpx

from services.common.contracts import LodgingSearchScope, ToolTripQuery
from services.common.env import load_env
from services.tools.app import serpapi
from services.tools.app.retrieval import SERPAPI_URL

MAX_SEARCHES = 2


def coverage(items: list[dict], *path: str) -> float | None:
    def present(item):
        for key in path:
            item = item.get(key) if isinstance(item, dict) else None
        return item is not None
    return round(sum(present(item) for item in items) / len(items), 2) if items else None


def main() -> int:
    load_env()
    key = os.environ.get("SERPAPI_API_KEY") or os.environ.get("serp_api_token")
    if not key:
        print(json.dumps({"status": "unverified", "reason": "SERPAPI_API_KEY is not set; no search was made"}))
        return 1
    outbound = date.today() + timedelta(days=30)
    query = ToolTripQuery(schema_version=2, request_id="schema-check", trace_id="schema-check", tool_call_id="schema",
                          execution_mode="live", origin="SFO", destination="SEA", outbound_date=outbound,
                          return_date=outbound + timedelta(days=3), adults=2, rooms=1, currency="USD")
    searches = 0
    responses = {}
    with httpx.Client(timeout=60) as client:
        response = client.get(SERPAPI_URL, params={**serpapi.flight_params(query), "api_key": key})
        searches += 1
        responses["flights"] = response.json() if response.status_code == 200 else {"error": response.status_code}
        flights, _ = serpapi.map_flights(responses["flights"], query, datetime.now(timezone.utc))
        arrivals = [item.arrival_date for item in flights if item.arrival_date is not None]
        arrival = min(arrivals) if arrivals else query.outbound_date
        if not flights or arrival >= query.return_date:
            print(json.dumps({"status": "unavailable", "reason": "no priced flight or arrival on checkout",
                              "searches": searches}))
            return 1
        scope = LodgingSearchScope(destination=query.destination, check_in=arrival, check_out=query.return_date,
                                   adults=query.adults, rooms=query.rooms, currency=query.currency)
        response = client.get(SERPAPI_URL, params={**serpapi.hotel_params(scope), "api_key": key})
        searches += 1
        responses["hotels"] = response.json() if response.status_code == 200 else {"error": response.status_code}
    captured = datetime.now(timezone.utc).isoformat()
    flights_raw = [*(responses["flights"].get("best_flights") or []), *(responses["flights"].get("other_flights") or [])]
    hotels_raw = responses["hotels"].get("properties") or []
    stays, _ = serpapi.map_hotels(responses["hotels"], scope, captured)
    required = {
        "flights.search_metadata.id": bool((responses["flights"].get("search_metadata") or {}).get("id")),
        "flights.price": (coverage(flights_raw, "price") or 0) > 0,
        "flights.segments.airports": (coverage(flights_raw, "flights") or 0) > 0,
        "hotels.search_metadata.id": bool((responses["hotels"].get("search_metadata") or {}).get("id")),
        "hotels.name": (coverage(hotels_raw, "name") or 0) > 0,
        "hotels.total_rate.extracted_lowest": (coverage(hotels_raw, "total_rate", "extracted_lowest") or 0) > 0,
        "mapped whole-party flight": any(item.quote.amount_scope == "full_party" for item in flights),
        "mapped full-stay lodging": any(item.quote.amount_scope == "full_stay" for item in stays),
    }
    report = {
        "status": "ok" if all(required.values()) else "drift",
        "checked_at": captured, "searches": searches, "trip": f"SFO→SEA {outbound} +3 nights, 2 adults",
        "required": required,
        "counts": {"flights_raw": len(flights_raw), "flights_mapped": len(flights),
                   "hotels_raw": len(hotels_raw), "lodging_mapped": len(stays)},
        "optional_coverage": {
            "hotels.extracted_hotel_class": coverage(hotels_raw, "extracted_hotel_class"),
            "hotels.overall_rating": coverage(hotels_raw, "overall_rating"),
            "hotels.type": coverage(hotels_raw, "type"),
            "hotels.rate_per_night.extracted_lowest": coverage(hotels_raw, "rate_per_night", "extracted_lowest"),
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

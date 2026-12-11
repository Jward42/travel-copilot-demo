"""Arrival evidence controls hotel dates, pairing, and the traveler-visible boundary."""
import asyncio
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from services.common.contracts import LodgingSearchScope, PlanResult, Selection
from services.planner.app.domain import evaluate_alternative
from services.planner.app.explain import check_explanation, explanation_facts, template_explanation
from services.planner.app.graph import PlanningStopped, build_planning_graph
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from services.tools.app import serpapi
from services.tools.app.retrieval import LiveRetriever, _flight_fields
from tests.test_domain import envelope, flight, request, stay
from tests.test_flexible_dates import flexible_request
from tests.test_intake_graph import ScriptedExtractor
from tests.test_serpapi import QUERY


@pytest.mark.parametrize("timestamp,expected", [
    ("2027-05-02 00:05", date(2027, 5, 2)),
    ("2027-05-03 23:59", date(2027, 5, 3)),
    ("2027-05-04 01:00", date(2027, 5, 4)),
    ("2027-05-01T00:15+14:00", date(2027, 5, 1)),  # date-line crossing stays local
    ("2027-06-01 00:00", date(2027, 6, 1)),
    ("2028-01-01 00:00", date(2028, 1, 1)),
    ("2028-02-29 23:55", date(2028, 2, 29)),
    (None, None), ("2027-02-29 01:00", None), ("2027-05-02", None), ("tomorrow", None),
])
def test_arrival_timestamp_uses_the_provider_local_calendar_date(timestamp, expected):
    assert serpapi.local_arrival_date(timestamp) == expected


def test_only_final_outbound_arrival_timestamp_survives_sanitization():
    raw = {"price": 500, "type": "Round trip", "flights": [
        {"airline": "A", "departure_airport": {"id": "SFO"},
         "arrival_airport": {"id": "HNL", "time": "2027-05-01 18:00"}},
        {"airline": "A", "departure_airport": {"id": "HNL"},
         "arrival_airport": {"id": "SEA", "time": "2027-05-02 02:00"}}]}
    sanitized = _flight_fields(raw)
    assert sanitized["flights"][0]["arrival_airport"]["time"] is None
    assert sanitized["flights"][-1]["arrival_airport"]["time"] == "2027-05-02 02:00"
    assert "departure_token" not in json.dumps(sanitized)
    response = {"search_metadata": {"id": "synthetic"}, "best_flights": [sanitized]}
    [mapped], _ = serpapi.map_flights(response, QUERY, "2026-10-01T00:00:00+00:00")
    assert mapped.arrival_date == date(2027, 5, 2)


def test_pairing_requires_exact_arrival_checkin_checkout_and_nights():
    trip = request()
    arriving = flight("F1", "600.00").model_copy(update={"arrival_date": date(2027, 4, 13)})
    hotel = stay("H1", "700.00")
    correct = hotel.model_copy(update={"quote": hotel.quote.model_copy(update={
        "check_in": date(2027, 4, 13), "nights": 3})})
    wrong_day = hotel
    wrong_nights = correct.model_copy(update={"quote": correct.quote.model_copy(update={"nights": 4})})
    wrong_checkout = correct.model_copy(update={"quote": correct.quote.model_copy(update={
        "check_out": date(2027, 4, 17), "nights": 4})})
    for invalid in (wrong_day, wrong_nights, wrong_checkout):
        assert evaluate_alternative(trip, "SEA", envelope([arriving], [invalid])).budget_results[0].selection is None
    selection = evaluate_alternative(trip, "SEA", envelope([arriving], [correct])).budget_results[0].selection
    assert (selection.arrival_date, selection.check_in, selection.check_out, selection.hotel_nights) == (
        date(2027, 4, 13), date(2027, 4, 13), date(2027, 4, 16), 3)
    for bad_arrival in (date(2027, 4, 16), date(2027, 4, 17)):
        bad = arriving.model_copy(update={"arrival_date": bad_arrival})
        assert evaluate_alternative(trip, "SEA", envelope([bad], [correct])).budget_results[0].selection is None
    fallback = evaluate_alternative(trip, "SEA", envelope([flight("F2", "600.00")], [hotel]))
    assert fallback.budget_results[0].selection.check_in == trip.outbound_date


def test_old_saved_selection_loads_but_new_inconsistent_dates_are_rejected():
    selection = evaluate_alternative(request(), "SEA", envelope([flight("F1", "900.00")],
                                                             [stay("H1", "720.00")])).budget_results[0].selection
    saved = selection.model_dump(mode="json")
    for field in ("arrival_date", "check_in", "check_out", "hotel_nights"):
        saved.pop(field)
    assert Selection.model_validate(saved).hotel_nights is None
    with pytest.raises(ValueError, match="selected hotel dates"):
        Selection.model_validate({**selection.model_dump(mode="json"), "hotel_nights": 8})


class FakeRedis:
    def __init__(self):
        self.values = {}

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value, ex):
        self.values[key] = value


class FakeGuard:
    def __init__(self, cap=8):
        self.calls = 0
        self.cap = cap
        self.limits = SimpleNamespace(provider_call_usd=Decimal("0.015"))
        self.lock = asyncio.Lock()

    async def reserve_provider_call(self, _request_id):
        async with self.lock:
            if self.calls >= self.cap:
                return "RUN_LIMIT"
            self.calls += 1
            return "OK"


class FakeHttp:
    def __init__(self, arrivals=(1,), hotel_failures=0):
        self.arrivals = arrivals
        self.hotel_failures = hotel_failures
        self.calls = []

    async def get(self, _url, params):
        self.calls.append(dict(params))
        if params["engine"] == "google_flights":
            outbound = date.fromisoformat(params["outbound_date"])
            flights = [{"price": 400 + index * 50, "type": "Round trip", "flights": [{
                "airline": "Synthetic Air", "departure_airport": {"id": "SFO"},
                "arrival_airport": {"id": "SEA", "time": f"{outbound + timedelta(days=offset)} 02:10"}}]}
                for index, offset in enumerate(self.arrivals)]
            body = {"search_metadata": {"id": "synthetic-flight"}, "search_parameters": {
                "currency": "USD", "adults": 2, "outbound_date": params["outbound_date"],
                "return_date": params["return_date"]}, "best_flights": flights}
            return SimpleNamespace(status_code=200, json=lambda: body)
        if self.hotel_failures:
            self.hotel_failures -= 1
            return SimpleNamespace(status_code=503, json=lambda: {})
        body = {"search_metadata": {"id": "synthetic-hotel"}, "search_parameters": {
            "currency": "USD", "adults": 2, "check_in_date": params["check_in_date"],
            "check_out_date": params["check_out_date"]}, "properties": [{
                "name": "Synthetic Harbor Hotel", "type": "hotel", "overall_rating": 4.5,
                "total_rate": {"extracted_lowest": 600}}]}
        return SimpleNamespace(status_code=200, json=lambda: body)


def test_live_search_prices_earliest_arrival_group_and_discloses_other_groups():
    async def scenario():
        redis, guard, http = FakeRedis(), FakeGuard(), FakeHttp(arrivals=(2, 1, 3))
        retriever = LiveRetriever(redis, guard, "synthetic-key", http)
        result = await retriever.retrieve(QUERY)
        assert result.status == "ok" and result.usage.provider_calls == 2
        assert [item.arrival_date for item in result.payload.flights] == [date(2027, 4, 13)]
        assert result.payload.lodging[0].quote.check_in == date(2027, 4, 13)
        assert result.payload.lodging[0].quote.nights == 3
        assert http.calls[1]["check_in_date"] == "2027-04-13"
        assert "landing April 13" in result.warnings[0] and "other days aren't included" in result.warnings[0]
        second = await retriever.retrieve(QUERY.model_copy(update={"request_id": "again"}))
        assert second.usage.provider_calls == 0 and second.usage.cache_hits == 2
        assert len(http.calls) == guard.calls == 2
        assert all(key.startswith("provider:v2:") for key in redis.values)
    asyncio.run(scenario())


def test_earliest_arrival_is_found_even_when_it_is_beyond_the_flight_display_cap():
    async def scenario():
        http = FakeHttp(arrivals=(1,) * 8 + (0,))
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(QUERY)
        assert result.status == "ok"
        assert [item.arrival_date for item in result.payload.flights] == [QUERY.outbound_date]
        assert http.calls[1]["check_in_date"] == "2027-04-12"
        assert "other days aren't included" in result.warnings[0]
    asyncio.run(scenario())


@pytest.mark.parametrize("arrival", [None, "bad-time", "2027-04-12 12:30"])
@pytest.mark.parametrize("airport,wrong_code", [("departure_airport", "LAX"), ("arrival_airport", "PDX")])
def test_wrong_route_never_starts_a_hotel_search(arrival, airport, wrong_code):
    async def scenario():
        http, guard = FakeHttp(), FakeGuard()
        original = http.get

        async def wrong_route(url, params):
            response = await original(url, params)
            body = response.json()
            if params["engine"] == "google_flights":
                segment = body["best_flights"][0]["flights"][0]
                segment[airport]["id"] = wrong_code
                segment["arrival_airport"]["time"] = arrival
            return SimpleNamespace(status_code=200, json=lambda: body)

        http.get = wrong_route
        result = await LiveRetriever(FakeRedis(), guard, "synthetic-key", http).retrieve(QUERY)
        assert result.status == "partial" and not result.payload.flights and not result.payload.lodging
        assert result.usage.provider_calls == guard.calls == len(http.calls) == 1
        assert "did not search hotels" in result.warnings[0]
    asyncio.run(scenario())


def test_wrong_routes_cannot_crowd_out_a_valid_grouped_flight_without_landing_times():
    response = {"best_flights": [{"price": 400, "type": "Round trip", "flights": [{
        "departure_airport": {"id": origin}, "arrival_airport": {"id": destination}}]}
        for origin, destination in [("LAX", "PDX")] * 20 + [("SJC", "SEA")]]}
    query = QUERY.model_copy(update={"origin_airports": ["SFO", "SJC"]})
    flights, refs = serpapi.map_flights(response, query, "2026-10-24T00:00:00+00:00")
    assert [(flight.origin, flight.destination) for flight in flights] == [("SJC", "SEA")]
    assert len(refs) == 1 and refs[0].sanitized_payload_key.endswith("#best_flights[20]")


@pytest.mark.parametrize("outbound,returning,arrival_offset,expected_nights", [
    (date(2027, 4, 12), date(2027, 4, 16), 0, 4),
    (date(2027, 4, 12), date(2027, 4, 16), 2, 2),
    (date(2027, 5, 31), date(2027, 6, 3), 1, 2),
    (date(2027, 12, 31), date(2028, 1, 3), 1, 2),
    (date(2028, 2, 28), date(2028, 3, 2), 1, 2),
])
def test_search_uses_actual_stay_across_day_month_year_and_leap_boundaries(
        outbound, returning, arrival_offset, expected_nights):
    async def scenario():
        query = QUERY.model_copy(update={"outbound_date": outbound, "return_date": returning})
        http = FakeHttp(arrivals=(arrival_offset,))
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(query)
        assert result.status == "ok"
        assert result.payload.flights[0].arrival_date == outbound + timedelta(days=arrival_offset)
        assert result.payload.lodging[0].quote.check_in == outbound + timedelta(days=arrival_offset)
        assert result.payload.lodging[0].quote.check_out == returning
        assert result.payload.lodging[0].quote.nights == expected_nights
        assert http.calls[1]["check_in_date"] == (outbound + timedelta(days=arrival_offset)).isoformat()
    asyncio.run(scenario())


def test_no_hotel_listing_returns_a_partial_pool_with_flight_evidence():
    async def scenario():
        http = FakeHttp(arrivals=(1,))
        original = http.get
        async def no_stays(url, params):
            result = await original(url, params)
            if params["engine"] == "google_hotels":
                body = result.json()
                body["properties"] = []
                return SimpleNamespace(status_code=200, json=lambda: body)
            return result
        http.get = no_stays
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(QUERY)
        assert result.status == "partial" and result.payload.flights and not result.payload.lodging
        assert result.usage.provider_calls == 2
        assert "no trip total" in result.warnings[0]
    asyncio.run(scenario())


def test_a_flight_without_arrival_is_disclosed_when_another_can_be_priced():
    async def scenario():
        http = FakeHttp(arrivals=(0, 1))
        original = http.get
        async def one_unknown(url, params):
            result = await original(url, params)
            if params["engine"] == "google_flights":
                body = result.json()
                body["best_flights"][1]["flights"][-1]["arrival_airport"].pop("time")
                return SimpleNamespace(status_code=200, json=lambda: body)
            return result
        http.get = one_unknown
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(QUERY)
        assert result.status == "ok" and len(result.payload.flights) == 1
        assert any("no landing time" in warning for warning in result.warnings)
    asyncio.run(scenario())


@pytest.mark.parametrize("arrival", [None, "bad-time"])
def test_missing_or_malformed_arrival_uses_departure_date_fallback(arrival):
    async def scenario():
        http = FakeHttp()
        original = http.get
        async def bad_time(url, params):
            answer = await original(url, params)
            if params["engine"] == "google_flights":
                body = answer.json()
                body["best_flights"][0]["flights"][-1]["arrival_airport"]["time"] = arrival
                return SimpleNamespace(status_code=200, json=lambda: body)
            return answer
        http.get = bad_time
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(QUERY)
        assert result.status == "ok" and result.payload.flights[0].arrival_date is None
        assert result.payload.lodging[0].quote.check_in == QUERY.outbound_date
        assert result.usage.provider_calls == 2 and len(http.calls) == 2
        assert any("hotel check-in uses the outbound date" in warning for warning in result.warnings)
    asyncio.run(scenario())


@pytest.mark.parametrize("arrival_offset", [4, 5])
def test_arrival_on_or_after_checkout_has_no_hotel_search(arrival_offset):
    async def scenario():
        http = FakeHttp(arrivals=(arrival_offset,))
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(QUERY)
        assert result.status == "partial" and result.payload.lodging == []
        assert result.usage.provider_calls == 1 and len(http.calls) == 1
        assert "on or after the day you'd leave" in result.warnings[0]
    asyncio.run(scenario())


def test_hotel_retry_reuses_flights_and_never_exceeds_eight_searches():
    async def scenario():
        redis, guard, http = FakeRedis(), FakeGuard(cap=8), FakeHttp(arrivals=(1,), hotel_failures=1)
        live = LiveRetriever(redis, guard, "synthetic-key", http)
        graph = build_planning_graph(tool=live.retrieve)
        state = await graph.ainvoke({"request": request(budgets=()), "trace_id": "synthetic",
                                     "execution_mode": "live", "warnings": []})
        result = state["result"]
        assert result.alternatives[0].cost_discovery.lowest.hotel_nights == 3
        assert [call["engine"] for call in http.calls] == ["google_flights", "google_hotels", "google_hotels"]
        assert guard.calls == 3 and state["provider_usage"]["provider_calls"] == 3
        assert any("recovered after one retry" in warning for warning in result.warnings)

        limited_http = FakeHttp(arrivals=(1,), hotel_failures=10)
        limited = LiveRetriever(FakeRedis(), FakeGuard(cap=8), "synthetic-key", limited_http)
        with pytest.raises(PlanningStopped, match="more live searches than one plan allows"):
            await build_planning_graph(tool=limited.retrieve).ainvoke({
                "request": flexible_request(), "trace_id": "synthetic", "execution_mode": "live", "warnings": []})
        assert len(limited_http.calls) == 8
        assert limited.guard.calls == 8
    asyncio.run(scenario())


def test_confirmation_discloses_the_arrival_based_hotel_rule():
    async def scenario():
        extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"],
                                                  window_start="2027-05-02", window_end="2027-05-17",
                                                  nights=3, adults=2, rooms=1, cost_discovery=True))
        service = IntakeService(extractor)
        first = await service.start("SFO to Seattle, 3 nights between May 2 and 17, two adults, one room. "
                                    "What will it cost?", today=date(2026, 10, 1))
        assert first.status == "awaiting_confirmation"
        assert any("Hotel nights start on the day your flight lands" in note for note in first.notes)
    asyncio.run(scenario())


def test_explanation_has_typed_stay_facts_and_rejects_invented_hotel_nights():
    trip = request(budgets=())
    arriving = flight("F1", "600.00").model_copy(update={"arrival_date": date(2027, 4, 13)})
    lodging = stay("H1", "700.00")
    lodging = lodging.model_copy(update={"quote": lodging.quote.model_copy(update={
        "check_in": date(2027, 4, 13), "nights": 3})})
    from services.planner.app.domain import build_plan
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", envelope([arriving], [lodging]))], [])
    pick = plan.alternatives[0].cost_discovery.lowest
    assert pick.arrival_date == pick.check_in and pick.hotel_nights == 3
    assert explanation_facts(plan)["alternatives"][0]["cost_discovery"]["lowest"]["hotel_nights"] == 3
    assert "April 13" in template_explanation(plan)
    assert check_explanation(template_explanation(plan), plan) == []
    assert any("hotel nights" in item for item in check_explanation("The hotel has 4 nights.", plan))

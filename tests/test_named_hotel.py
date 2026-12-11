"""A named hotel is searched by name, never substituted, and disclosed (PR 7)."""
import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from services.common.contracts import (
    LodgingSearchScope, UnsupportedItem, blocks_search, named_hotel,
)
from services.planner.app import api
from services.planner.app.domain import build_plan, evaluate_alternative
from services.planner.app.explain import check_explanation
from services.planner.app.graph import build_tool_query
from services.planner.app.intake import ExtractionResult, confirmation_notes, find_issues, post_extraction
from services.planner.app.unsupported import ExtractedUnsupportedItem
from services.tools.app import serpapi
from services.tools.app.retrieval import LiveRetriever, fixture_envelope
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import envelope, flight, request, stay
from tests.test_flexible_dates import flexible_request
from tests.test_overnight import FakeGuard, FakeHttp, FakeRedis
from tests.test_serpapi import QUERY

TODAY = date(2026, 10, 22)
ONLY = [UnsupportedItem(kind="specific_hotel", strength="required", name="Conrad")]
PREFER = [UnsupportedItem(kind="specific_hotel", strength="preferred", name="Wynn")]


def scope(name="Conrad", match="only"):
    return LodgingSearchScope(destination="LAS", check_in=date(2027, 5, 12), check_out=date(2027, 5, 16),
                              adults=2, rooms=1, currency="USD", hotel_name=name, hotel_match=match)


def named(name, amount="900.00", scope_kind="full_stay"):
    option = stay(name.replace(" ", "")[:8], amount, scope=scope_kind)
    return option.model_copy(update={"name": name})


def test_a_named_property_is_searched_by_name_in_the_same_city():
    params = serpapi.hotel_params(scope())
    assert params["q"] == "Conrad, Las Vegas"
    assert params["check_in_date"] == "2027-05-12" and params["adults"] == "2"
    city_wide = serpapi.hotel_params(scope().model_copy(update={"hotel_name": None, "hotel_match": None}))
    preferred = serpapi.hotel_params(scope("Wynn", "prefer"))
    # A preference shares the city-wide search, so it costs no extra search.
    assert preferred == city_wide and serpapi.request_key(params) != serpapi.request_key(city_wide)


@pytest.mark.parametrize("listed,expected", [
    (["Conrad Las Vegas at Resorts World", "Hilton Las Vegas at Resorts World"], "Conrad Las Vegas at Resorts World"),
    (["Encore at Wynn Las Vegas", "Wynn Las Vegas"], "Wynn Las Vegas"),
])
def test_only_mode_keeps_the_one_matching_property(listed, expected):
    name = "Wynn" if "Wynn" in expected else "Conrad"
    stays, note = serpapi.select_named([named(item) for item in listed], scope(name))
    assert [item.name for item in stays] == [expected] and stays[0].requested and note is None


def test_several_matching_properties_ask_instead_of_guessing():
    listed = ["Hilton Grand Vacations Club Paradise", "Hilton Garden Inn Las Vegas Strip South",
              "Hilton Las Vegas at Resorts World"]
    stays, note = serpapi.select_named([named(item) for item in listed], scope("Hilton"))
    assert stays == [] and note.startswith("Several hotels match Hilton") and "Tell me which one" in note


@pytest.mark.parametrize("listed,phrase", [
    (["Bellagio", "Aria Resort & Casino"], "wasn't found with a price for May 12–May 16"),
    (["Conrad Las Vegas at Resorts World"], "had no complete price for May 12–May 16"),
])
def test_missing_or_nightly_only_hotel_is_never_substituted(listed, phrase):
    nightly = "per_night" if len(listed) == 1 else "full_stay"
    stays, note = serpapi.select_named([named(item, scope_kind=nightly) for item in listed], scope())
    assert stays == [] and note == f"Conrad {phrase}."


def test_prefer_mode_keeps_every_hotel_and_marks_the_named_one():
    listed = [named("Bellagio", "700.00"), named("Wynn Las Vegas", "1100.00")]
    stays, note = serpapi.select_named(listed, scope("Wynn", "prefer"))
    assert [item.requested for item in stays] == [False, True] and note is None
    missing, note = serpapi.select_named(listed[:1], scope("Wynn", "prefer"))
    assert missing == listed[:1] and "wasn't among the hotels found" in note


def test_a_single_property_response_maps_like_a_list():
    response = {"search_metadata": {"id": "s"}, "search_parameters": {
        "currency": "USD", "adults": 2, "check_in_date": "2027-05-12", "check_out_date": "2027-05-16"},
        "property": {"name": "Conrad Las Vegas at Resorts World", "type": "hotel", "overall_rating": 4.4,
                     "total_rate": {"extracted_lowest": 1180}}}
    [option], [evidence] = serpapi.map_hotels(response, scope(), "2026-10-22T00:00:00+00:00")
    assert option.name.startswith("Conrad") and option.quote.money.amount == 1180
    assert evidence.sanitized_payload_key.endswith("property")


class NamedHotelHttp(FakeHttp):
    """Flights from the overnight fake; the hotel search answers with the given listing or one property."""

    def __init__(self, hotels=None, single=None):
        super().__init__()
        self.hotels, self.single = hotels or [], single

    async def get(self, url, params):
        if params["engine"] == "google_flights":
            return await super().get(url, params)
        self.calls.append(dict(params))
        body = {"search_metadata": {"id": "synthetic-hotel"}, "search_parameters": {
            "currency": "USD", "adults": 2, "check_in_date": params["check_in_date"],
            "check_out_date": params["check_out_date"], "q": params["q"]}}
        if self.single:
            body.update(self.single)
        else:
            body["properties"] = [{"name": name, "type": "hotel", "total_rate": {"extracted_lowest": amount}}
                                  for name, amount in self.hotels]
        return SimpleNamespace(status_code=200, json=lambda: body)


def live_query(**update):
    return QUERY.model_copy(update={"hotel_name": "Conrad", "hotel_match": "only", **update})


@pytest.mark.parametrize("http,found", [
    (NamedHotelHttp(single={"name": "Conrad Seattle", "type": "hotel", "total_rate": {"extracted_lowest": 980}}), True),
    (NamedHotelHttp(hotels=[("Conrad Seattle", 980), ("Hotel Nine", 400)]), True),
    (NamedHotelHttp(hotels=[("Hotel Nine", 400), ("Harbor Inn", 450)]), False),
])
def test_live_named_search_uses_the_same_two_searches_and_never_substitutes(http, found):
    async def scenario():
        result = await LiveRetriever(FakeRedis(), FakeGuard(), "synthetic-key", http).retrieve(live_query())
        assert result.usage.provider_calls == 2 and http.calls[1]["q"] == "Conrad, Seattle"
        if found:
            assert [item.name for item in result.payload.lodging] == ["Conrad Seattle"]
            assert result.payload.lodging[0].requested and result.status == "ok"
            assert {ref.evidence_id for ref in result.evidence_refs} >= set(result.payload.lodging[0].evidence_refs)
        else:
            # No other hotel stands in, and no extra search runs without the traveler's go.
            assert result.payload.lodging == [] and result.status == "partial"
            assert any("Conrad wasn't found" in warning for warning in result.warnings)
    asyncio.run(scenario())


def test_recorded_prices_never_stand_in_for_a_named_hotel_search():
    result = fixture_envelope(live_query(execution_mode="fixture"), "complete")
    assert result.error_code == "FIXTURE_NOT_AVAILABLE" and "Conrad" in result.warnings[0]


def test_every_flexible_window_searches_the_named_hotel():
    trip = flexible_request().model_copy(update={"unsupported_items": ONLY})
    query = build_tool_query(trip, trip.destinations[0], "r", "t", "c", "live")
    assert (query.hotel_name, query.hotel_match) == ("Conrad", "only")
    plain = build_tool_query(flexible_request(), "SEA", "r", "t", "c", "live")
    assert plain.hotel_name is None and plain.hotel_match is None


def test_a_preferred_hotel_ranks_first_and_the_plan_names_it():
    trip = request(budgets=("3000.00",)).model_copy(update={"unsupported_items": PREFER})
    cheap, wanted = stay("H1", "700.00"), stay("H2", "1100.00").model_copy(update={"requested": True,
                                                                                    "name": "Wynn Las Vegas"})
    alternative = evaluate_alternative(trip, "SEA", envelope([flight("F1", "600.00")], [cheap, wanted]))
    best = alternative.budget_results[0].selection
    assert best.lodging.label == "Wynn Las Vegas" and best.lodging.requested
    plan = build_plan(trip, "t", "p", [alternative], [])
    assert (plan.requested_hotel, plan.requested_hotel_match) == ("Wynn", "prefer")
    assert any("Wynn is ranked first" in warning for warning in plan.warnings)


def test_explanation_cannot_compare_the_named_hotel_with_unsearched_hotels():
    trip = request().model_copy(update={"unsupported_items": ONLY})
    alternative = evaluate_alternative(trip, "SEA", envelope([flight("F1", "600.00")], [stay("H1", "700.00")]))
    plan = build_plan(trip, "t", "p", [alternative], [])
    assert any("named hotel" in item for item in check_explanation("It is the cheapest hotel in Seattle.", plan))
    assert not any("named hotel" in item for item in check_explanation("Conrad fits your budget.", plan))


@pytest.mark.parametrize("name,strength,blocks,mode", [
    ("Conrad", "required", False, "only"),
    ("the Conrad", "required", False, "only"),
    ("Hilton", "required", True, None),
    ("Marriott", "preferred", False, "prefer"),
    ("Wynn", "unclear", False, "prefer"),
    (None, "required", True, None),
])
def test_only_a_chain_or_missing_name_needs_a_question(name, strength, blocks, mode):
    item = UnsupportedItem(kind="specific_hotel", strength=strength, name=name)
    assert blocks_search(item) is blocks
    assert (named_hotel([item]) or (None, None))[1] == mode


def intake(phrase, name, strength="required"):
    message = f"Two adults from SFO to Las Vegas May 12-16 2027, one room, $1,800. {phrase}"
    return post_extraction(
        __import__("services.common.contracts", fromlist=["DraftFields"]).DraftFields(),
        ExtractionResult(origin="SFO", destinations=["LAS"], outbound_date="2027-05-12", return_date="2027-05-16",
                         adults=2, rooms=1, budgets=["1800"], unsupported_items=[ExtractedUnsupportedItem(
                             kind="specific_hotel", strength=strength, phrase=phrase, name=name)]),
        message, TODAY)


def test_intake_confirms_a_named_property_and_asks_about_a_chain():
    conrad = intake("Only at the Conrad", "Conrad")
    assert find_issues(conrad, TODAY) == []
    assert "Hotel: only Conrad is priced; other hotels aren't compared." in confirmation_notes(conrad, TODAY)
    hilton = intake("Only the Hilton", "Hilton")
    [issue] = find_issues(hilton, TODAY)
    assert issue.code == "unsupported_specific_hotel" and issue.question.startswith("Hilton has several hotels")
    marriott = intake("A Marriott is fine", "Marriott", "preferred")
    assert find_issues(marriott, TODAY) == []
    assert any("Marriott is ranked first" in note for note in confirmation_notes(marriott, TODAY))


def test_compare_all_hotels_is_a_revision_the_traveler_confirms():
    class SavedRunner(RecordingRunner):
        async def create_revision_draft(self, plan_version_id, draft):
            self.revised = draft
            return {"schema_version": 2, "request_id": "r2", "status": "awaiting_confirmation",
                    "draft": draft.model_dump(mode="json")}

    trip = request().model_copy(update={"unsupported_items": ONLY})
    saved = SimpleNamespace(request=trip)

    async def reopen(_plan_version_id):
        return saved

    original = api.reopen_plan
    api.reopen_plan = reopen
    api._runner = runner = SavedRunner()
    try:
        response = TestClient(api.app).post("/plans/p1/revisions", json={"any_hotel": True})
    finally:
        api.reopen_plan = original
    assert response.status_code == 201
    [item] = runner.revised.unsupported_items
    assert item.accepted and named_hotel(runner.revised.unsupported_items) is None
    assert runner.confirmed == []  # nothing is searched until the traveler confirms the revision


def test_a_preferred_hotel_listed_past_the_display_cap_is_kept():
    names = [f"Synthetic Hotel {index}" for index in range(10)] + ["Wynn Las Vegas"]
    response = {"search_metadata": {"id": "s"}, "search_parameters": {
        "currency": "USD", "adults": 2, "check_in_date": "2027-05-12", "check_out_date": "2027-05-16"},
        "properties": [{"name": name, "total_rate": {"extracted_lowest": 500 + index}}
                       for index, name in enumerate(names)]}
    options, _ = serpapi.map_hotels(response, scope("Wynn", "prefer"), "2026-10-22T00:00:00+00:00")
    assert len(options) == serpapi.MAX_OPTIONS + 1 and options[-1].name == "Wynn Las Vegas"
    plain, _ = serpapi.map_hotels(response, scope(None, None), "2026-10-22T00:00:00+00:00")
    assert len(plain) == serpapi.MAX_OPTIONS


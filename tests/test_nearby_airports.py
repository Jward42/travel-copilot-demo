"""Nearby airports: curated groups, exact codes, one search per group, and group-aware pricing."""
import asyncio
from datetime import date

import pytest
from pydantic import ValidationError

from services.common.contracts import DraftFields, LodgingSearchScope, ToolTripQuery
from services.planner.app.domain import evaluate_alternative
from services.planner.app.explain import check_explanation
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import (
    ExtractionResult, apply_airport_groups, find_issues, merge, to_trip_draft, unstated_metro_airports,
)
from services.tools.app import serpapi
from services.tools.app.retrieval import fixture_envelope, trip_key
from tests.test_domain import BACK, OUT, envelope, flight, request, stay
from tests.test_intake import TODAY


def drafted(update: ExtractionResult, message: str, current: DraftFields | None = None) -> DraftFields:
    """The intake pipeline after the model: airport check, merge, then groups."""
    current = current or DraftFields()
    return apply_airport_groups(merge(current, unstated_metro_airports(update, message, current), message), message)


def test_curated_places_become_groups_without_a_question():
    draft = drafted(ExtractionResult(origin_ambiguous="Bay Area", destinations_ambiguous=["New York"]),
                    "Bay Area to New York")
    assert draft.origin == "SFO" and draft.destinations == ["JFK"]
    assert draft.airport_groups == {"SFO": ["SFO", "SJC"], "JFK": ["JFK", "EWR", "LGA"]}
    assert draft.stay_areas == {"JFK": "New York, NY"}
    assert "origin_ambiguous" not in [issue.code for issue in find_issues(draft, TODAY)]


def test_a_named_airport_stays_exact():
    draft = drafted(ExtractionResult(origin="SFO", destinations=["JFK"]), "SFO to JFK")
    assert draft.airport_groups == {} and draft.origin == "SFO" and draft.destinations == ["JFK"]


def test_a_guessed_los_angeles_airport_becomes_the_group_and_irvine_keeps_its_stay_area():
    la = drafted(ExtractionResult(origin="SJC", destinations=["LAX"]), "San Jose to Los Angeles")
    assert la.destinations == ["LAX"] and la.airport_groups["LAX"] == ["LAX", "BUR", "LGB", "SNA"]
    irvine = drafted(ExtractionResult(origin="SJC", destinations=["SNA"]), "San Jose to Irvine for a weekend")
    assert irvine.destinations == ["SNA"] and irvine.stay_areas == {"SNA": "Irvine, CA"}
    assert irvine.airport_groups["SNA"][0] == "SNA"


def test_naming_airports_inside_a_group_narrows_it():
    start = drafted(ExtractionResult(origin_ambiguous="Bay Area", destinations=["SEA"]), "Bay Area to Seattle")
    only_sjc = drafted(ExtractionResult(), "only SJC please", start)
    assert only_sjc.origin == "SJC" and only_sjc.airport_groups == {}
    ny = drafted(ExtractionResult(destinations_ambiguous=["New York"], origin="SFO"), "SFO to New York")
    two = drafted(ExtractionResult(), "just Newark or LGA", ny)
    assert two.destinations == ["EWR"] and two.airport_groups == {"EWR": ["EWR", "LGA"]}
    assert two.stay_areas == {"EWR": "New York, NY"}


def test_cities_outside_the_curated_table_still_ask():
    draft = drafted(ExtractionResult(origin="SFO", destinations_ambiguous=["Chicago"]), "SFO to Chicago")
    assert draft.destinations_ambiguous == ["Chicago"] and draft.airport_groups == {}
    assert "destination_ambiguous" in [issue.code for issue in find_issues(draft, TODAY)]


def test_overlapping_groups_ask_for_a_different_destination():
    draft = DraftFields(origin="SFO", destinations=["SJC"], airport_groups={"SFO": ["SFO", "SJC"]})
    assert "destination_is_origin" in [issue.code for issue in find_issues(draft, TODAY)]


def test_the_confirmed_trip_carries_groups_and_rejects_malformed_ones():
    draft = drafted(ExtractionResult(origin_ambiguous="Bay Area", destinations_ambiguous=["Irvine"],
                                     outbound_date="2027-05-14", return_date="2027-05-17", adults=2, rooms=1,
                                     cost_discovery=True), "Bay Area to Irvine May 14-17 2027")
    trip = to_trip_draft(draft)
    assert trip.airports_for("SFO") == ["SFO", "SJC"] and trip.stay_areas == {"SNA": "Irvine, CA"}
    base = trip.model_dump()
    for bad in ({"airport_groups": {"SFO": ["SJC", "SFO"]}}, {"airport_groups": {"OAK": ["OAK", "SFO"]}},
                {"airport_groups": {"SFO": ["SFO", "SJC"], "SNA": ["SNA", "SJC"]}}, {"stay_areas": {"SFO": "x"}}):
        with pytest.raises(ValidationError):
            type(trip).model_validate({**base, **bad})


def query(**groups) -> ToolTripQuery:
    return ToolTripQuery(schema_version=2, request_id="r", trace_id="t", tool_call_id="c", execution_mode="live",
                         origin="SFO", destination="JFK", outbound_date=OUT, return_date=BACK, adults=2, rooms=1,
                         currency="USD", **groups)


def test_a_group_is_one_flight_search_and_hotels_follow_the_stay_area():
    grouped = query(origin_airports=["SFO", "SJC"], destination_airports=["JFK", "EWR", "LGA"],
                    stay_area="New York, NY")
    stay = LodgingSearchScope(destination=grouped.destination, check_in=grouped.outbound_date,
                              check_out=grouped.return_date, adults=grouped.adults, rooms=grouped.rooms,
                              currency=grouped.currency, stay_area=grouped.stay_area)
    assert serpapi.flight_params(grouped)["departure_id"] == "SFO,SJC"
    assert serpapi.flight_params(grouped)["arrival_id"] == "JFK,EWR,LGA"
    assert serpapi.hotel_params(stay)["q"] == "hotels in New York, NY"
    assert "origin_airports" not in trip_key(query())  # fixtures recorded before airport groups keep matching
    assert trip_key(grouped)["destination_airports"] == ["JFK", "EWR", "LGA"]


def test_options_are_kept_per_airport_pair_so_no_airport_drops_out():
    def item(origin, destination, price):
        return {"price": price, "type": "Round trip", "flights": [
            {"airline": "Air", "departure_airport": {"id": origin}, "arrival_airport": {"id": destination}}]}

    response = {"search_metadata": {"id": "s"}, "best_flights": [item("SFO", "JFK", 800 + n) for n in range(8)],
                "other_flights": [item("SJC", "LGA", 900), item("SJC", "EWR", 733)]}
    grouped = query(origin_airports=["SFO", "SJC"], destination_airports=["JFK", "EWR", "LGA"])
    options, _ = serpapi.map_flights(response, grouped, "2026-10-14T00:00:00+00:00")
    pairs = [(option.origin, option.destination) for option in options]
    assert pairs.count(("SFO", "JFK")) == 3 and ("SJC", "LGA") in pairs and ("SJC", "EWR") in pairs
    single, _ = serpapi.map_flights(response, query(), "2026-10-14T00:00:00+00:00")
    assert len(single) == 8 and {option.destination for option in single} == {"JFK"}  # single-airport behavior unchanged


def test_pricing_accepts_any_airport_of_the_group_and_nothing_outside_it():
    trip = request(destinations=("JFK",)).model_copy(update={
        "airport_groups": {"SFO": ["SFO", "SJC"], "JFK": ["JFK", "EWR", "LGA"]}})
    sjc_ewr = flight("F1", "733.00", destination="EWR").model_copy(update={"origin": "SJC"})
    oak = flight("F2", "500.00", destination="JFK").model_copy(update={"origin": "OAK"})
    alternative = evaluate_alternative(trip, "JFK", envelope([sjc_ewr, oak], [stay("H1", "700.00")]))
    assert alternative.budget_results[0].selection.flight.candidate_id == "F1"
    assert alternative.budget_results[0].selection.flight.detail.startswith("SJC–EWR")
    assert {quote.candidate_id for quote in alternative.informational_quotes} == {"F2"}


def test_the_other_end_of_the_trip_does_not_narrow_a_group_and_a_missing_curated_destination_is_kept():
    overlap = drafted(ExtractionResult(origin_ambiguous="Bay Area", destinations=["SJC"]), "Bay Area to San Jose")
    assert overlap.origin == "SFO" and overlap.airport_groups == {"SFO": ["SFO", "SJC"]}
    assert "destination_is_origin" in [issue.code for issue in find_issues(overlap, TODAY)]
    only_sfo = drafted(ExtractionResult(), "only SFO", overlap.model_copy(update={"destinations": ["SEA"]}))
    assert only_sfo.origin == "SFO" and only_sfo.airport_groups == {}
    dropped = drafted(ExtractionResult(origin="DEN"), "Two of us from Denver to Orange County, April 9-12")
    assert dropped.destinations == ["SNA"] and dropped.stay_areas == {"SNA": "Irvine, CA"}


def test_the_new_york_city_code_becomes_the_new_york_group():
    draft = drafted(ExtractionResult(origin="NYC", destinations=["MIA"]), "NYC to Miami")
    assert draft.origin == "JFK" and draft.airport_groups == {"JFK": ["JFK", "EWR", "LGA"]}
    to_ny = drafted(ExtractionResult(origin="SFO", destinations=["NYC"]), "SFO to NYC")
    assert to_ny.destinations == ["JFK"] and to_ny.stay_areas == {"JFK": "New York, NY"}


def test_an_airport_pair_late_in_the_provider_order_is_never_crowded_out():
    def item(origin, destination, price):
        return {"price": price, "type": "Round trip", "flights": [
            {"airline": "Air", "departure_airport": {"id": origin}, "arrival_airport": {"id": destination}}]}

    early = [item(origin, destination, 500 + n) for origin in ("SFO", "SJC") for destination in ("BUR", "LAX")
             for n in range(4)]
    response = {"search_metadata": {"id": "s"}, "best_flights": early, "other_flights": [item("SJC", "SNA", 610)]}
    grouped = query(origin_airports=["SFO", "SJC"], destination_airports=["SNA", "LGB", "LAX", "BUR"])
    options, _ = serpapi.map_flights(response, grouped, "2026-10-14T00:00:00+00:00")
    assert ("SJC", "SNA") in [(option.origin, option.destination) for option in options]
    assert len(options) == serpapi.MAX_GROUP_OPTIONS


def irvine_plan(budgets=(), preference_order=None):
    """The recorded Bay Area -> Irvine pool, 2027-05-14 to 2027-05-17."""
    async def tool(q):
        return fixture_envelope(q, "complete")

    trip = request(destinations=("SNA",), budgets=budgets).model_copy(update={
        "outbound_date": date(2027, 5, 14), "return_date": date(2027, 5, 17),
        "airport_groups": {"SFO": ["SFO", "SJC"], "SNA": ["SNA", "LGB", "LAX", "BUR"]},
        "stay_areas": {"SNA": "Irvine, CA"}, **({"preference_order": preference_order} if preference_order else {})})
    return asyncio.run(build_planning_graph(tool=tool).ainvoke(
        {"request": trip, "trace_id": "t", "execution_mode": "fixture", "warnings": []}))["result"]


def test_a_far_arrival_airport_is_flagged_never_reranked_and_a_nearer_one_is_offered():
    plan = irvine_plan()
    found = plan.alternatives[0].cost_discovery
    assert found.lowest.flight.route == ["SFO", "BUR"] and found.lowest.total.amount == 878  # still the lowest
    transfer = found.lowest.arrival_transfer
    assert (transfer.airport, transfer.typical_drive_minutes, transfer.closest_airport, transfer.far) == (
        "BUR", 65, "SNA", True)
    near = found.lowest_near_airport
    assert not near.arrival_transfer.far and near.total.amount > found.lowest.total.amount
    text = plan.explanation.text
    assert text.startswith("For Irvine (SNA)") and check_explanation(text, plan) == []
    silent = text.replace("BUR", "Burbank")
    assert any("lands at BUR" in item for item in check_explanation(silent, plan))
    vague = text.replace("65-minute", "longer")  # naming the airport without the typical drive is not enough
    assert any("65-minute" in item for item in check_explanation(vague, plan))


def test_a_budget_pick_that_lands_far_comes_with_a_nearer_option_within_the_budget():
    [result] = irvine_plan(("1100.00",)).alternatives[0].budget_results
    assert result.selection.arrival_transfer.far
    reasons = {other.reason: other for other in result.other_options}
    near = reasons["NEAR_AIRPORT_WITHIN_BUDGET"].selection
    assert not near.arrival_transfer.far and near.total.amount <= 1100


def test_trips_without_a_stay_area_have_no_drive_times():
    [result] = evaluate_alternative(request(), "SEA", envelope([flight("F1", "900.00")],
                                                               [stay("H1", "720.00")])).budget_results
    assert result.selection.arrival_transfer is None

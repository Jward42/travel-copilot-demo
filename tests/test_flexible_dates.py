"""Flexible date windows: bounded sampling, intake rules, contracts, and date choice."""
import asyncio
from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from services.common.contracts import DateOption, DraftFields, ToolEnvelope, complete_money
from services.planner.app.date_windows import MAX_CHECKED_DATES, checked_windows, sample, start_dates
from services.planner.app.domain import choose_date, date_option
from services.planner.app.explain import check_explanation, states_dates_checked
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import ExtractionResult, confirmation_notes, find_issues, merge, to_trip_draft
from tests.test_domain import envelope, flight, request, stay

TODAY = date(2026, 10, 1)
MAY_2, MAY_17 = date(2027, 5, 2), date(2027, 5, 17)
FLEXIBLE = DraftFields(origin="SFO", destinations=["SEA"], outbound_date=MAY_2, return_date=MAY_17, adults=2,
                       rooms=1, cost_discovery=True, flexible_dates=True, nights=3)


def codes(draft: DraftFields) -> list[str]:
    return [issue.code for issue in find_issues(draft, TODAY)]


def flexible_request(nights=3, weekend_only=False, budgets=()):
    return request(budgets=budgets).model_copy(update={
        "outbound_date": MAY_2, "return_date": MAY_17, "nights": nights, "weekend_only": weekend_only})


# Sampling


def test_every_start_date_must_return_by_the_end_of_the_range():
    starts = start_dates(MAY_2, MAY_17, 3)
    assert starts[0] == MAY_2 and starts[-1] == date(2027, 5, 14) and len(starts) == 13


def test_weekend_trips_leave_on_a_thursday_or_friday():
    assert {day.strftime("%a") for day in start_dates(MAY_2, MAY_17, 3, weekend_only=True)} == {"Thu", "Fri"}


def test_at_most_four_evenly_spaced_dates_are_checked_including_both_ends():
    windows = checked_windows(MAY_2, MAY_17, 3)
    assert [outbound.day for outbound, _ in windows] == [2, 6, 10, 14]
    assert all(returning - outbound == timedelta(days=3) for outbound, returning in windows)
    assert sample([MAY_2, MAY_17]) == [MAY_2, MAY_17]  # short ranges are checked in full


@given(st.integers(0, 61), st.integers(1, 21), st.booleans())
def test_samples_stay_bounded_distinct_and_inside_the_range(extra_days, nights, weekend_only):
    end = MAY_2 + timedelta(days=nights + extra_days)
    candidates = start_dates(MAY_2, end, nights, weekend_only)
    picked = sample(candidates)
    assert len(picked) == min(len(candidates), MAX_CHECKED_DATES) and len(set(picked)) == len(picked)
    assert set(picked) <= set(candidates) and (not candidates or picked[0] == candidates[0])
    assert all(day + timedelta(days=nights) <= end for day in picked)


# Contracts


def test_flexible_dates_are_one_destination_with_a_fitting_trip_length_and_a_bounded_range():
    assert flexible_request().flexible_dates
    for bad in ({"nights": 16}, {"return_date": MAY_2 + timedelta(days=63)}, {"destinations": ["SEA", "PDX"]}):
        with pytest.raises(ValidationError):
            type(flexible_request()).model_validate({**flexible_request().model_dump(), **bad})
    with pytest.raises(ValidationError, match="weekend-only"):
        type(request()).model_validate({**request().model_dump(), "weekend_only": True})


def test_requests_saved_before_flexible_dates_still_load_as_fixed_dates():
    saved = request().model_dump(mode="json")
    saved.pop("nights"), saved.pop("weekend_only")
    loaded = type(request()).model_validate(saved)
    assert loaded.nights is None and not loaded.flexible_dates


# Intake


def test_a_range_from_the_model_becomes_flexible_dates_and_fixed_dates_replace_it():
    ranged = merge(DraftFields(), ExtractionResult(window_start="2027-05-02", window_end="2027-05-17", nights=3))
    assert ranged.flexible_dates and ranged.nights == 3 and ranged.outbound_date == MAY_2
    fixed = merge(ranged, ExtractionResult(outbound_date="2027-05-06", return_date="2027-05-09"))
    assert not fixed.flexible_dates and fixed.nights is None and fixed.outbound_date == date(2027, 5, 6)


def test_a_trip_length_answer_fills_only_a_flexible_draft():
    waiting = FLEXIBLE.model_copy(update={"nights": None})
    assert codes(waiting) == ["nights_missing"]
    assert merge(waiting, ExtractionResult(nights=4)).nights == 4
    fixed = DraftFields(outbound_date=MAY_2, return_date=MAY_17)
    assert merge(fixed, ExtractionResult(nights=4)).nights is None


def test_next_weekend_cannot_supply_a_range_either():
    guess = ExtractionResult(window_start="2026-10-09", window_end="2026-10-11", nights=2, weekend_only=True)
    assert not merge(DraftFields(), guess, "Denver to Vegas next weekend").flexible_dates


def test_flexible_date_issues_are_asked_in_code():
    assert codes(FLEXIBLE) == []
    assert codes(FLEXIBLE.model_copy(update={"return_date": MAY_2 + timedelta(days=70)})) == ["date_range_too_long"]
    assert codes(FLEXIBLE.model_copy(update={"nights": 20})) == ["nights_invalid"]
    assert "flexible_dates_two_destinations" in codes(FLEXIBLE.model_copy(update={"destinations": ["SEA", "PDX"]}))
    no_weekend = FLEXIBLE.model_copy(update={"outbound_date": date(2027, 5, 1), "return_date": date(2027, 5, 5),
                                             "nights": 2, "weekend_only": True})
    assert codes(no_weekend) == ["no_weekend_in_range"]


def test_the_confirmed_draft_and_its_notes_carry_the_range():
    draft = to_trip_draft(FLEXIBLE)
    assert draft.nights == 3 and draft.outbound_date == MAY_2 and draft.return_date == MAY_17
    assert confirmation_notes(FLEXIBLE)[0].startswith("Flexible dates: up to 4 start dates")
    assert to_trip_draft(FLEXIBLE.model_copy(update={"flexible_dates": False})).nights is None


# Choosing dates


def option(day, amount=None, kind="estimated"):
    return DateOption(outbound_date=date(2027, 5, day), return_date=date(2027, 5, day + 3),
                      status="available" if amount else "unavailable", reason_code=None if amount else "NO_COMPLETE_TOTAL",
                      lowest_total=complete_money(amount) if amount else None, total_kind=kind if amount else None)


def test_the_lowest_total_wins_with_verified_first_and_earlier_dates_on_ties():
    assert choose_date([option(2, 1000), option(6, 990), option(10, 990)]) == 1
    assert choose_date([option(2, 900), option(6, 1000, "verified")]) == 1
    assert choose_date([option(2), option(6)]) == 0


@given(st.lists(st.tuples(st.one_of(st.none(), st.integers(100, 3000)), st.sampled_from(["verified", "estimated"])),
                min_size=1, max_size=4))
def test_the_chosen_date_is_the_cheapest_in_the_strongest_tier(entries):
    options = [option(2 + 4 * index, amount, kind) for index, (amount, kind) in enumerate(entries)]
    chosen = options[choose_date(options)]
    priced = [item for item in options if item.lowest_total]
    if not priced:
        assert chosen is options[0]
        return
    tier = [item for item in priced if item.total_kind == "verified"] or priced
    assert chosen in tier and chosen.lowest_total.amount == min(item.lowest_total.amount for item in tier)


def dated_pool(outbound, nights, flight_amount, stay_amount):
    returning = outbound + timedelta(days=nights)
    trip = flight("F1", flight_amount)
    trip = trip.model_copy(update={"quote": trip.quote.model_copy(update={"outbound_date": outbound,
                                                                           "return_date": returning})})
    room = stay("H1", stay_amount)
    room = room.model_copy(update={"quote": room.quote.model_copy(update={"check_in": outbound, "check_out": returning,
                                                                          "nights": nights})})
    return envelope([trip], [room], pool=f"pool-{outbound}")


def test_a_flexible_run_searches_each_checked_date_once_and_plans_the_cheapest():
    stays = {2: "500.00", 6: "350.00", 10: "420.00"}
    searched = []

    async def tool(query):
        searched.append(query.outbound_date)
        if query.outbound_date.day == 14:
            return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                                evidence_refs=[], warnings=["No recorded prices for this date."],
                                error_code="FIXTURE_NOT_AVAILABLE")
        return dated_pool(query.outbound_date, 3, "646.00", stays[query.outbound_date.day])

    state = asyncio.run(build_planning_graph(tool=tool).ainvoke({
        "request": flexible_request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []}))
    result = state["result"]
    assert sorted(day.day for day in searched) == [2, 6, 10, 14]  # not retried: a missing fixture is not an outage
    assert [(item.outbound_date.day, item.status, item.chosen) for item in result.date_options] == [
        (2, "available", False), (6, "available", True), (10, "available", False), (14, "unavailable", False)]
    assert result.date_options[3].reason_code == "FIXTURE_NOT_AVAILABLE"
    [alternative] = result.alternatives
    assert alternative.cost_discovery.lowest.total.amount == 996
    assert alternative.cost_discovery.lowest.lodging.money.amount == 350


def test_fixed_date_runs_have_no_date_options():
    async def tool(query):
        return dated_pool(query.outbound_date, 4, "900.00", "720.00")

    state = asyncio.run(build_planning_graph(tool=tool).ainvoke({
        "request": request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []}))
    assert state["result"].date_options == []


async def _recorded(query):
    from services.tools.app.retrieval import fixture_envelope

    return fixture_envelope(query, "complete")


def test_the_recorded_flexible_scenario_prices_all_four_dates_in_fixture_mode():
    """SFO → SEA, 3 nights between 2027-05-02 and 2027-05-17: four captured SerpAPI pools."""
    result = asyncio.run(build_planning_graph(tool=_recorded).ainvoke({
        "request": flexible_request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []}))["result"]
    assert [item.status for item in result.date_options] == ["available"] * 4
    chosen = next(item for item in result.date_options if item.chosen)
    assert chosen.lowest_total.amount == min(item.lowest_total.amount for item in result.date_options)
    assert result.display_label.startswith("Sample prices")
    # Dates are compared on standard stays: the cheaper hostel on the chosen date is shown, flagged, beside them.
    found = result.alternatives[0].cost_discovery
    assert found.lowest.stay_flags == ["HOSTEL"] and found.lowest.total.amount < chosen.lowest_total.amount
    assert found.lowest_standard.total == chosen.lowest_total and not chosen.stay_flags
    text = result.explanation.text
    assert check_explanation(text, result) == [] and text.startswith("Of the 4 start dates checked, May 10 to May 13")


def test_a_hostel_cannot_make_a_date_look_cheapest():
    hostel = dated_pool(date(2027, 5, 2), 3, "600.00", "200.00")
    hostel.payload.lodging[0] = hostel.payload.lodging[0].model_copy(update={"name": "Harbor Hostel"})
    hotel = dated_pool(date(2027, 5, 6), 3, "600.00", "300.00")
    trip = flexible_request()
    options = [date_option(trip, "SEA", date(2027, 5, 2), date(2027, 5, 5), hostel),
               date_option(trip, "SEA", date(2027, 5, 6), date(2027, 5, 9), hotel)]
    assert options[0].stay_flags == ["HOSTEL"] and choose_date(options) == 1


def test_the_explanation_must_say_how_many_dates_were_checked():
    result = asyncio.run(build_planning_graph(tool=_recorded).ainvoke({
        "request": flexible_request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []}))["result"]
    silent = result.explanation.text.split(". ", 1)[1]
    assert any("start dates were checked" in item for item in check_explanation(silent, result))
    for said in ("We checked four start dates.", "Among the 4 checked dates", "of 4 start dates"):
        assert states_dates_checked(said, 4), said
    assert not states_dates_checked("the 4 nights", 4)

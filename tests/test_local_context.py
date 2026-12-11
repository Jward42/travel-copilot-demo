"""Annual events and holidays: curated, cited, matched to the planned dates, never in a total."""
import asyncio
from datetime import date

from services.planner.app.explain import explanation_facts
from services.planner.app.graph import build_planning_graph
from services.planner.app.local_context import EVENTS, local_context, us_federal_holidays
from tests.test_flexible_dates import _recorded, flexible_request


def test_federal_holidays_follow_their_rules():
    days = {name: day for day, name in us_federal_holidays(2027).items()}
    assert days["Memorial Day"] == date(2027, 5, 31) and days["Labor Day"] == date(2027, 9, 6)
    assert days["Thanksgiving"] == date(2027, 11, 25) and days["Martin Luther King Jr. Day"] == date(2027, 1, 18)
    assert {name: day for day, name in us_federal_holidays(2026).items()}["Thanksgiving"] == date(2026, 11, 26)


def test_events_and_holidays_match_the_trip_dates_and_each_event_cites_a_source():
    memorial = local_context("SEA", date(2027, 5, 28), date(2027, 6, 1))
    assert [item.name for item in memorial.annual_events] == [
        "Northwest Folklife Festival", "Seattle International Film Festival", "Seattle Pride"]
    # Events are matched by their usual dates, not the month: May 10-13 misses Memorial Day weekend.
    assert [item.name for item in local_context("SEA", date(2027, 5, 10), date(2027, 5, 13)).annual_events] == []
    assert [item.name for item in local_context("SFO", date(2027, 5, 14), date(2027, 5, 17)).annual_events] == [
        "Bay to Breakers"]
    assert [(item.name, item.date) for item in memorial.holidays] == [("Memorial Day", date(2027, 5, 31))]
    assert local_context("SNA", date(2027, 10, 8), date(2027, 10, 11)).annual_events[0].name == \
        "Newport Beach Film Festival"
    assert local_context("DEN", date(2027, 5, 28), date(2027, 6, 1)).annual_events == []  # no curated list
    assert all(item.source.startswith("https://en.wikipedia.org/wiki/") for items in EVENTS.values() for item in items)


def test_a_flexible_plan_uses_the_chosen_dates_and_the_explanation_never_sees_local_context():
    plan = asyncio.run(build_planning_graph(tool=_recorded).ainvoke({
        "request": flexible_request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []}))["result"]
    context = plan.alternatives[0].local_context  # planned May 10-13, 2027: before Folklife, SIFF, and any holiday
    assert context.annual_events == [] and context.holidays == []
    assert "local_context" not in str(explanation_facts(plan))

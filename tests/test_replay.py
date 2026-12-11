"""Replay mode: recorded model answers go through the real chains, graphs, and checks."""
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from services.common.contracts import ConfirmedTripRequest
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import to_trip_draft
from services.planner.app.intake_graph import IntakeService
from services.planner.app.replay import (
    NotRecorded, ReplayLibrary, ReplayModelPort, replay_clock, replay_tool,
)
from services.planner.app.trace import MemoryTraceLog, tracing
from services.tools.app.retrieval import fixture_envelope

SCENARIOS = {path.stem: json.loads(path.read_text()) for path in sorted(Path("replay").glob("*.json"))}


async def _samples(query):
    return fixture_envelope(query, "complete")


def play(name: str):
    """Run one recorded conversation end to end, as the API does, with no network and no paid call."""
    library, log, request_id = ReplayLibrary(), MemoryTraceLog(), f"replay-{name}"
    port = ReplayModelPort(library, speed=0)
    intake = IntakeService(port.extract, suggest=port.suggest, clarify=port.clarify, clock=replay_clock())
    graph = build_planning_graph(port.explain, tool=replay_tool(library, _samples))

    async def run():
        async with tracing(log, request_id, "replay"):
            turns = SCENARIOS[name]["turns"]
            state = await intake.start(turns[0], timezone_name="America/Los_Angeles", request_id=request_id)
            states = [state]
            for turn in turns[1:]:
                state = await intake.reply(request_id, turn, timezone_name="America/Los_Angeles")
                states.append(state)
            draft = to_trip_draft(state.draft)
            await intake.confirm(request_id)
            request = ConfirmedTripRequest.model_validate({
                **draft.model_dump(mode="json"), "request_id": request_id,
                "confirmed_at": datetime(2026, 12, 10, tzinfo=timezone.utc)})
            result = await graph.ainvoke({"request": request, "trace_id": "t", "execution_mode": "fixture",
                                          "warnings": []})
            return states, result["result"]

    states, plan = asyncio.run(run())
    return states, plan, [(item.step, item.status) for item in log.items[request_id] if item.status != "running"]


ORDER = ["two-cities", "missing-details", "flexible-dates", "nearby-airports", "over-budget", "change-of-mind",
         "outside-limits", "chinese-request", "bad-explanation", "api-hiccup"]


def test_the_demo_scenarios_are_recorded():
    assert set(SCENARIOS) == set(ORDER)
    assert {name for name, raw in SCENARIOS.items() if raw.get("scripted_failure")} == {"bad-explanation", "api-hiccup"}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_replays_to_a_plan_with_a_checked_model_explanation(name):
    _, plan, _ = play(name)
    assert plan.outcome == "delivered" and plan.explanation.source == "model"
    assert all(item.cost_discovery or item.budget_results for item in plan.alternatives)


def test_two_cities_prices_each_destination_and_applies_both_budgets():
    states, plan, steps = play("two-cities")
    assert states[0].status == "awaiting_confirmation"
    assert [item.destination for item in plan.alternatives] == ["SEA", "PDX"]
    assert [str(budget.budget) for budget in plan.alternatives[0].budget_results] == ["1000.00", "1400.00"]
    assert ("search_SEA", "ok") in steps and ("search_PDX", "ok") in steps


def test_missing_details_asks_in_code_before_anything_is_searched():
    states, _, steps = play("missing-details")
    assert [state.status for state in states] == ["clarification_needed", "awaiting_confirmation"]
    assert steps[:4] == [("extract_request", "ok"), ("validate_fields", "blocked"), ("write_question", "ok"),
                         ("wait_for_answer", "waiting")]
    assert steps.index(("wait_for_confirmation", "waiting")) < steps.index(("search_SEA", "ok"))


def test_the_bad_explanation_is_blocked_by_the_amount_check_then_rewritten():
    _, plan, steps = play("bad-explanation")
    assert steps[-4:] == [("write_explanation", "ok"), ("check_explanation", "blocked"),
                          ("write_explanation", "ok"), ("check_explanation", "ok")]
    assert plan.explanation.attempts == 2
    fault = SCENARIOS["bad-explanation"]["calls"]["explain"]["first"]["injected_fault"]
    assert fault["to"] not in plan.explanation.text


def test_flexible_dates_price_a_bounded_set_of_start_dates():
    _, plan, steps = play("flexible-dates")
    assert [step for step in steps if step[0] == "search_SEA"] == [("search_SEA", "ok")] * 4
    assert plan.alternatives[0].budget_results[0].status == "feasible"


def test_a_budget_that_nothing_fits_is_reported_as_infeasible():
    _, plan, _ = play("over-budget")
    assert [budget.status for budget in plan.alternatives[0].budget_results] == ["infeasible"]


def test_a_change_before_confirming_replaces_the_destination_and_budget():
    states, plan, _ = play("change-of-mind")
    assert [state.status for state in states] == ["awaiting_confirmation", "awaiting_confirmation"]
    assert [item.destination for item in plan.alternatives] == ["PDX"]
    assert [str(budget.budget) for budget in plan.alternatives[0].budget_results] == ["1400.00"]


def test_a_requirement_outside_the_limits_is_stated_before_anything_is_searched():
    states, _, steps = play("outside-limits")
    assert states[0].status == "clarification_needed" and "premium cabins aren't searched" in states[0].questions[0]
    assert steps.index(("validate_fields", "blocked")) < steps.index(("search_SEA", "ok"))
    assert any("economy" in note for note in states[1].notes)


def test_a_request_in_chinese_fills_the_same_fields():
    states, plan, _ = play("chinese-request")
    draft = states[0].draft
    assert (draft.origin, draft.destinations, draft.adults, draft.rooms) == ("SFO", ["SEA"], 2, 1)
    assert plan.alternatives[0].budget_results[0].status == "feasible"


def test_the_scripted_provider_failure_is_retried_once():
    _, plan, steps = play("api-hiccup")
    assert [status for step, status in steps if step == "search_SNA"] == ["retry", "ok"]
    assert "The source recovered after one retry." in plan.warnings


def test_an_unrecorded_request_gets_a_plain_boundary_not_a_guess():
    library = ReplayLibrary()
    port = ReplayModelPort(library, speed=0)
    intake = IntakeService(port.extract, suggest=port.suggest, clarify=port.clarify, clock=replay_clock())

    async def run():
        async with tracing(MemoryTraceLog(), "free-text", "replay"):
            await intake.start("Somewhere warm in February for my parents", request_id="free-text")

    with pytest.raises(NotRecorded, match="recorded examples"):
        asyncio.run(run())


def test_the_catalog_lists_examples_in_order_with_their_scripted_failures():
    catalog = ReplayLibrary().catalog()
    assert [item["id"] for item in catalog] == ORDER
    assert all(item["turns"] and item["category"] and item["label"] and item["description"] for item in catalog)
    assert len({item["category"] for item in catalog}) == len(catalog)

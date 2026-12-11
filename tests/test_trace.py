"""The step-by-step trace: one record per piece of work, the same shape for every run."""
import asyncio
from datetime import date

from fastapi.testclient import TestClient

from services.planner.app import api
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall
from services.planner.app.trace import MemoryTraceLog, tracing
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import envelope, flight, request, stay
from tests.test_explain import ScriptedExplainer


def planning_trace(explainer=None, tool=None):
    log = MemoryTraceLog()

    async def good_tool(query):
        return envelope([flight("F1", "900.00")], [stay("H1", "720.00")])

    async def run():
        async with tracing(log, "r1", "fixture"):
            return await build_planning_graph(explainer, tool=tool or good_tool).ainvoke(
                {"request": request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []})

    return asyncio.run(run())["result"], log.items["r1"]


def closed(events):
    """(step, kind, status) of each finished step, in order."""
    return [(item.step, item.kind, item.status) for item in events if item.status != "running"]


def test_a_planning_run_emits_each_step_once_with_its_kind_and_a_duration():
    _, events = planning_trace()
    assert closed(events) == [("search_SEA", "api", "ok"), ("total_and_rank", "code", "ok"),
                              ("template_explanation", "code", "ok")]
    assert [item.sequence for item in events] == list(range(1, len(events) + 1))
    for item in events:  # every step opens with `running` and closes under the same step_id
        assert sum(other.step_id == item.step_id for other in events) == 2
        assert (item.duration_ms is None) == (item.status == "running")


def test_the_evaluation_step_reports_the_money_rules_it_enforced():
    _, events = planning_trace()
    rank = next(item for item in events if item.step == "total_and_rank" and item.status == "ok")
    assert {check.name: check.passed for check in rank.guardrails} == {
        "every_option_cites_evidence": True, "unverified_totals_labeled_estimates": True,
        "only_addable_amounts_in_totals": True}
    assert rank.output_summary["destinations"]["SEA"]["budgets"]["1800.00"]["pick"]["total"] == "USD 1620.00"


def test_an_explanation_with_a_wrong_amount_is_blocked_then_rewritten():
    explainer = ScriptedExplainer("It costs $1,500.", "It costs USD 1,620.00 and leaves USD 180.00.")
    plan, events = planning_trace(explainer)
    assert closed(events)[2:] == [("write_explanation", "llm", "ok"), ("check_explanation", "code", "blocked"),
                                  ("write_explanation", "llm", "ok"), ("check_explanation", "code", "ok")]
    blocked = next(item for item in events if item.status == "blocked")
    assert [(check.passed, check.detail) for check in blocked.guardrails] == [(False, "amount not in the plan: $1,500")]
    assert plan.explanation.source == "model" and plan.explanation.attempts == 2


def test_a_provider_error_is_retried_once_and_the_retry_is_visible():
    calls = []

    async def flaky(query):
        calls.append(query.destination)
        if len(calls) == 1:
            raise ConnectionError("provider timeout")
        return envelope([flight("F1", "900.00")], [stay("H1", "720.00")])

    plan, events = planning_trace(tool=flaky)
    assert closed(events)[:2] == [("search_SEA", "api", "retry"), ("search_SEA", "api", "ok")]
    assert "The source recovered after one retry." in plan.warnings


def intake_trace(result: ExtractionResult, message: str):
    log = MemoryTraceLog()

    async def extract(**_):
        return ExtractionCall(result=result, model="stub", prompt_version="test", input_tokens=120,
                              output_tokens=30, latency_ms=1)

    async def run():
        async with tracing(log, "c1", "fixture"):
            return await IntakeService(extract).start(message, today=date(2026, 12, 1), request_id="c1")

    return asyncio.run(run()), log.items["c1"]


def test_a_request_with_missing_details_is_blocked_in_code_and_waits_for_the_person():
    state, events = intake_trace(ExtractionResult(origin="SFO", destinations=["SEA"], adults=2, rooms=1),
                                 "Two of us from SFO to Seattle, one room")
    assert state.status == "clarification_needed"
    assert closed(events) == [("extract_request", "llm", "ok"), ("validate_fields", "code", "blocked"),
                              ("wait_for_answer", "human", "waiting")]
    validate = events[3]
    assert {check.name for check in validate.guardrails if not check.passed} == {"dates_valid", "budget_valid"}
    assert events[1].tokens.input == 120 and events[1].tokens.output == 30


def test_a_complete_request_passes_every_check_and_waits_for_confirmation():
    state, events = intake_trace(
        ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-05-14", return_date="2027-05-17",
                         adults=2, rooms=1, budgets=["1400"]),
        "Two of us from SFO to Seattle, May 14 to 17 2027, one room, budget $1,400")
    assert state.status == "awaiting_confirmation"
    assert closed(events) == [("extract_request", "llm", "ok"), ("validate_fields", "code", "ok"),
                              ("wait_for_confirmation", "human", "waiting")]


def test_the_trace_stream_replays_after_last_event_id(monkeypatch):
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(origin="SFO"), model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=1)

    monkeypatch.setattr(api, "KEEPALIVE_MS", 20)
    monkeypatch.setattr(api, "TRACE_IDLE_LIMIT", 1)
    api._intake, api._runner = IntakeService(extract), RecordingRunner()
    api._runner.trace_log = MemoryTraceLog()
    client = TestClient(api.app)
    request_id = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
    started = client.post("/conversations", json={"message": "From SFO", "request_id": request_id})
    assert started.status_code == 200 and started.json()["request_id"] == request_id
    assert client.post("/conversations", json={"message": "again", "request_id": request_id}).status_code == 409

    def ids(headers=None):
        body = client.get(f"/requests/{request_id}/trace", headers=headers or {}).text
        return [int(line[4:]) for line in body.splitlines() if line.startswith("id: ")]

    assert ids() == [1, 2, 3, 4, 5]
    assert ids({"Last-Event-ID": "3"}) == [4, 5]


def test_the_trace_stream_ends_itself_once_the_plan_is_saved(monkeypatch):
    """An open stream holds a request slot, so it closes at the last step without waiting out the idle limit."""
    monkeypatch.setattr(api, "KEEPALIVE_MS", 20)
    monkeypatch.setattr(api, "TRACE_IDLE_LIMIT", 10_000)  # only the end frame can finish this request
    log = MemoryTraceLog()
    api._runner = RecordingRunner()
    api._runner.trace_log = log

    async def record():
        async with tracing(log, "saved", "fixture") as tracer:
            async with tracer.step("save", "save_plan_version", "code", "Save an immutable plan version"):
                pass

    asyncio.run(record())
    body = TestClient(api.app).get("/requests/saved/trace").text
    assert body.count("event: step") == 2 and body.endswith(api.TRACE_END)


def test_a_trace_store_that_fails_never_fails_the_run():
    class BrokenLog:
        async def append(self, request_id, fields):
            raise ConnectionError("the event store is down")

    async def good_tool(query):
        return envelope([flight("F1", "900.00")], [stay("H1", "720.00")])

    async def run():
        async with tracing(BrokenLog(), "r1", "fixture"):
            return await build_planning_graph(None, tool=good_tool).ainvoke(
                {"request": request(), "trace_id": "t", "execution_mode": "fixture", "warnings": []})

    assert asyncio.run(run())["result"].alternatives

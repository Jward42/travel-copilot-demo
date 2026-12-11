"""Controlled required-source failures must end visibly without unsupported totals."""
import asyncio

import pytest
from langchain_core.callbacks import AsyncCallbackHandler

from services.common.contracts import CandidatePool, ToolEnvelope
from services.planner.app.graph import PlanningStopped, build_planning_graph
from services.tools.app.retrieval import fixture_envelope
from tests.test_domain import request


def _run(graph, destinations=("SEA",), budgets=("1800.00",)):
    return asyncio.run(graph.ainvoke({"request": request(destinations, budgets), "trace_id": "test",
                                     "execution_mode": "fixture", "warnings": []}))


def test_one_destination_failure_preserves_the_other_result_after_bounded_retry():
    calls = {"SEA": 0, "PDX": 0}

    async def tool(query):
        calls[query.destination] += 1
        if query.destination == "SEA":
            return fixture_envelope(query, "complete")
        return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                            evidence_refs=[], warnings=["Lodging and flight source unavailable."],
                            error_code="PROVIDER_ERROR")

    result = _run(build_planning_graph(tool=tool), ("SEA", "PDX"))["result"]
    assert calls == {"SEA": 1, "PDX": 2}
    assert result.outcome == "partially_delivered"
    available, missing = result.alternatives
    assert available.availability == "available" and available.budget_results[0].hard_total is not None
    assert missing.availability == "unavailable" and missing.reason_code == "PROVIDER_ERROR"
    assert missing.budget_results[0].status == "unavailable"
    assert missing.budget_results[0].hard_total is None and missing.budget_results[0].selection is None
    assert result.comparison.status == "not_ranked"


def test_missing_flights_keeps_lodging_evidence_but_never_forms_a_total():
    async def tool(query):
        complete = fixture_envelope(query, "complete")
        return complete.model_copy(update={"status": "partial", "payload": CandidatePool(
            candidate_pool_id="lodging-only", flights=[], lodging=complete.payload.lodging)})

    result = _run(build_planning_graph(tool=tool))["result"]
    alternative = result.alternatives[0]
    assert alternative.reason_code == "FLIGHTS_MISSING"
    assert alternative.availability == "unavailable"
    assert alternative.budget_results[0].reason_code == "FLIGHTS_MISSING"
    assert alternative.budget_results[0].hard_total is None
    assert result.outcome == "partially_delivered"


def test_all_required_sources_missing_is_a_terminal_failure_without_a_plan():
    calls = 0

    async def tool(query):
        nonlocal calls
        calls += 1
        return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                            evidence_refs=[], warnings=["No recorded trip evidence."],
                            error_code="FIXTURE_NOT_AVAILABLE")

    with pytest.raises(PlanningStopped) as stopped:
        _run(build_planning_graph(tool=tool), ("SEA", "PDX"))
    assert stopped.value.error_code == "REQUIRED_EVIDENCE_MISSING"
    assert calls == 2  # deterministic missing fixtures are not retried


def test_a_search_the_provider_rejects_is_not_retried_and_its_reason_is_said_once():
    """A rejected search is final: no retry, and identical reasons are said once."""
    calls = 0

    async def tool(query):
        nonlocal calls
        calls += 1
        return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                            evidence_refs=[], error_code="PROVIDER_NO_RESULTS",
                            warnings=["The provider found no flights from SFO to SEA for the dates searched."])

    with pytest.raises(PlanningStopped) as stopped:
        _run(build_planning_graph(tool=tool), ("SEA", "PDX"))
    assert calls == 2  # one per destination, never a retry
    assert stopped.value.error_code == "REQUIRED_EVIDENCE_MISSING"
    message = str(stopped.value)
    assert message.count("I couldn't find both flights and hotels from SFO to SEA or PDX") == 1
    assert "PROVIDER" not in message and "_" not in message  # codes stay in logs, never on the page


def test_mismatched_provider_currency_stops_without_retry_or_a_total():
    calls = 0

    async def tool(query):
        nonlocal calls
        calls += 1
        return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                            evidence_refs=[], error_code="PROVIDER_CURRENCY_MISMATCH",
                            warnings=["The provider returned prices in a different currency; no prices were used."])

    with pytest.raises(PlanningStopped) as stopped:
        _run(build_planning_graph(tool=tool))
    assert calls == 1
    assert stopped.value.error_code == "REQUIRED_EVIDENCE_MISSING"
    assert "prices in another currency" in stopped.value.message
    assert "try again" not in stopped.value.message


def test_one_mismatched_destination_discloses_the_currency_and_has_no_total():
    calls = {"SEA": 0, "PDX": 0}

    async def tool(query):
        calls[query.destination] += 1
        if query.destination == "SEA":
            return fixture_envelope(query, "complete")
        return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                            evidence_refs=[], error_code="PROVIDER_CURRENCY_MISMATCH",
                            warnings=["The provider returned prices in a different currency; no prices were used."])

    result = _run(build_planning_graph(tool=tool), ("SEA", "PDX"))["result"]
    assert calls == {"SEA": 1, "PDX": 1}
    assert result.outcome == "partially_delivered"
    assert result.alternatives[1].reason_code == "PROVIDER_CURRENCY_MISMATCH"
    assert result.alternatives[1].budget_results[0].hard_total is None
    assert "provider returned prices in another currency" in result.explanation.text


def test_every_stopped_run_explains_its_cause_without_codes():
    from services.planner.app.messages import stopped_message

    def envelope(code, warning=""):
        return ToolEnvelope(schema_version=2, status="error", execution_mode="live", payload=None,
                            evidence_refs=[], warnings=[warning] if warning else [], error_code=code)

    trip = request(("SEA",), ())
    limit = stopped_message(trip, [envelope("PROVIDER_LIMIT_REACHED", "Live search limit reached (RUN_LIMIT); x")])
    daily = stopped_message(trip, [envelope("PROVIDER_LIMIT_REACHED", "Live search limit reached (DAILY_CALL_LIMIT)")])
    paused = stopped_message(trip, [envelope("PROVIDER_LIMIT_REACHED", "Live search limit reached (NO_LEDGER)")])
    assert "more live searches than one plan allows (8)" in limit and "tomorrow" in daily and "paused" in paused
    assert "sample trips" in stopped_message(trip, [envelope("FIXTURE_NOT_AVAILABLE")])
    assert "try again in a minute" in stopped_message(trip, [envelope("PROVIDER_ERROR")])
    for text in (limit, daily, paused):
        assert "_" not in text and "LIMIT" not in text


def test_weather_source_failure_omits_context_without_losing_the_plan():
    async def tool(query):
        return fixture_envelope(query, "complete")

    async def weather(_query):
        raise ConnectionError("weather service down")

    result = _run(build_planning_graph(tool=tool, weather=weather))["result"]
    assert result.outcome == "delivered"
    assert result.alternatives[0].weather.status == "unavailable"
    assert result.alternatives[0].weather.reason_code == "WEATHER_SOURCE_FAILED"
    assert result.alternatives[0].budget_results[0].hard_total is not None


def test_template_explanation_marks_the_planning_run():
    class RecordingCallback(AsyncCallbackHandler):
        def __init__(self):
            self.runs = []

        async def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                                 name=None, metadata=None, **kwargs):
            self.runs.append({"name": name, "run_id": run_id, "parent_run_id": parent_run_id,
                              "metadata": metadata or {}})

    callback = RecordingCallback()

    async def tool(query):
        return fixture_envelope(query, "complete")

    result = asyncio.run(build_planning_graph(tool=tool).ainvoke(
        {"request": request(("SEA",), ("1800.00",)), "trace_id": "test",
         "execution_mode": "fixture", "warnings": []},
        config={"callbacks": [callback], "metadata": {"langfuse_session_id": "test-session"}}))["result"]
    assert result.explanation.source == "template"
    fallback = [run for run in callback.runs if run["name"] == "explanation_fallback"]
    assert len(fallback) == 1
    assert fallback[0]["parent_run_id"] in {run["run_id"] for run in callback.runs if run["name"] == "compose"}
    assert fallback[0]["metadata"]["source"] == "template"
    assert fallback[0]["metadata"]["langfuse_session_id"] == "test-session"
    assert fallback[0]["metadata"]["attempts"] == 0

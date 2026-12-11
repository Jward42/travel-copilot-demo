import asyncio
from datetime import date
from fastapi.testclient import TestClient
from types import SimpleNamespace

import pytest

from services.planner.app import api
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall, ModelUnavailable
from services.common.contracts import ConfirmationIntent, TripRevision
from tests.test_domain import request


class RecordingRunner:
    """Stands in for PostgreSQL and Redis; records which requests were handed to planning."""

    def __init__(self):
        self.drafts: list[str] = []
        self.confirmed: list[str] = []
        self.fail_create_once = False
        self.fail_confirm_once = False
        self.store = SimpleNamespace(request_outcome=self.request_outcome)

    async def request_outcome(self, request_id):
        if request_id in self.confirmed:
            return "planning", None
        if request_id in self.drafts:
            return "awaiting_confirmation", None
        return None

    async def create_draft(self, draft, request_id=None):
        if self.fail_create_once:
            self.fail_create_once = False
            raise ConnectionError("temporary database failure")
        self.drafts.append(request_id)

    async def choose_mode(self, live_requested):
        return "fixture", []

    def trace_mode(self, execution_mode):
        return execution_mode

    async def confirm(self, request_id, live_requested=False, chosen=None):
        if self.fail_confirm_once:
            self.fail_confirm_once = False
            raise ConnectionError("temporary confirmation failure")
        self.confirmed.append(request_id)


def client_with(extract) -> TestClient:
    api._intake = IntakeService(extract)
    api._runner = RecordingRunner()
    return TestClient(api.app, raise_server_exceptions=False)


def test_provider_outage_is_a_retryable_503():
    async def unavailable(**_):
        raise ModelUnavailable("ServerError")

    response = client_with(unavailable).post("/conversations", json={"message": "SFO to SEA"})
    assert response.status_code == 503
    assert "try again" in response.json()["detail"]


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "x" * 2001},
                                  {"message": "A synthetic trip", "timezone": "Mars/Olympus"}])
def test_invalid_input_gets_a_plain_message_without_calling_the_model(body):
    calls = []

    async def extract(**kwargs):
        calls.append(kwargs)
        raise AssertionError("Validation must stop before extraction")

    response = client_with(extract).post("/conversations", json=body)
    assert response.status_code == 422 and not calls
    assert isinstance(response.json()["detail"], str)
    assert "input" not in response.json() and "Mars/Olympus" not in response.text


def test_internal_value_error_is_not_presented_as_a_traveler_mistake():
    async def broken(**_):
        raise ValueError("SYNTHETIC_INTERNAL_DETAIL: failed model parsing")

    response = client_with(broken).post("/conversations", json={"message": "A synthetic trip"})
    assert response.status_code == 502
    assert "try again" in response.json()["detail"].lower()
    assert "SYNTHETIC_INTERNAL_DETAIL" not in response.text


def test_confirmed_cost_discovery_is_planned_without_a_budget():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA", "PDX"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, cost_discovery=True),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    state = client.post("/conversations", json={"message": "What would SFO to SEA or PDX cost?"}).json()
    assert state["status"] == "awaiting_confirmation"
    confirmed = client.post(f"/conversations/{state['request_id']}/confirm",
                            json={"draft_version": state["draft_version"]}).json()
    assert confirmed["status"] == "planning"
    assert api._runner.confirmed == [state["request_id"]]


def test_invalid_live_token_is_refused_before_confirmation():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    state = client.post("/conversations", json={"message": "SFO to SEA"}).json()
    response = client.post(f"/conversations/{state['request_id']}/confirm",
                           headers={"X-Live-Mode-Token": "wrong"},
                           json={"draft_version": state["draft_version"]})
    assert response.status_code == 403
    assert api._runner.confirmed == []
    assert api._intake is not None
    assert client.post(f"/conversations/{state['request_id']}/confirm",
                       json={"draft_version": state["draft_version"]}).status_code == 200


def test_confirmed_plannable_trip_is_handed_to_planning():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    state = client.post("/conversations", json={"message": "SFO to SEA, two adults, $1800"}).json()
    confirmed = client.post(f"/conversations/{state['request_id']}/confirm",
                            json={"draft_version": state["draft_version"]}).json()
    assert confirmed["status"] == "planning"
    assert api._runner.drafts == api._runner.confirmed == [state["request_id"]]


def test_confirmation_retries_after_a_temporary_draft_write_failure_without_starting_twice():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    api._runner.fail_create_once = True
    state = client.post("/conversations", json={"message": "SFO to SEA"}).json()
    url = f"/conversations/{state['request_id']}/confirm"
    intent = {"draft_version": state["draft_version"]}
    failed = client.post(url, json=intent)
    assert failed.status_code == 500 and "try again" in failed.json()["detail"].lower()
    assert "temporary database failure" not in failed.text
    assert client.post(url, json=intent).status_code == 200
    assert client.post(url, json=intent).status_code == 200
    assert api._runner.confirmed == [state["request_id"]]


def test_confirmation_retries_after_the_graph_closes_but_before_the_run_starts():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    api._runner.fail_confirm_once = True
    state = client.post("/conversations", json={"message": "SFO to SEA"}).json()
    url = f"/conversations/{state['request_id']}/confirm"
    intent = {"draft_version": state["draft_version"]}
    assert client.post(url, json=intent).status_code == 500
    retry = client.post(url, json=intent)
    assert retry.status_code == 200 and retry.json()["status"] == "planning"
    assert api._runner.confirmed == [state["request_id"]]


def test_simultaneous_confirmation_starts_one_run():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    async def scenario():
        api._intake = IntakeService(extract)
        api._runner = RecordingRunner()
        state = await api._intake.start("SFO to SEA", today=date(2026, 10, 8))
        intent = ConfirmationIntent(draft_version=state.draft_version)
        answers = await asyncio.gather(api.confirm_conversation(state.request_id, None, intent),
                                       api.confirm_conversation(state.request_id, None, intent))
        assert [item.status for item in answers] == ["planning", "planning"]
        assert api._runner.confirmed == [state.request_id]

    asyncio.run(scenario())


def test_duplicate_budgets_are_clarified_before_confirmation():
    async def extract(**_):
        return ExtractionCall(
            result=ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                    return_date="2027-04-16", adults=2, rooms=1, budgets=["1800", "1800.00"]),
            model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    state = client.post("/conversations", json={"message": "SFO to SEA, same budget twice"}).json()
    assert state["status"] == "clarification_needed"
    assert any("same amount" in question for question in state["questions"])
    assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
    assert api._runner.confirmed == []


def test_clarification_model_outage_can_be_retried_with_a_corrected_answer():
    calls = 0

    async def extract(**_):
        nonlocal calls
        calls += 1
        if calls == 1:
            result = ExtractionResult(origin="SFO", destinations=["SEA"], adults=2, rooms=1, budgets=["1800"])
        elif calls == 2:
            raise ModelUnavailable("temporary outage")
        else:
            result = ExtractionResult(outbound_date="2027-04-12", return_date="2027-04-16")
        return ExtractionCall(result=result, model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)

    client = client_with(extract)
    state = client.post("/conversations", json={"message": "SFO to SEA"}).json()
    url = f"/conversations/{state['request_id']}/messages"
    assert client.post(url, json={"message": "Apr 12-16"}).status_code == 503
    retried = client.post(url, json={"message": "April 12 to 16, 2027"})
    assert retried.status_code == 200 and retried.json()["status"] == "awaiting_confirmation"
    assert calls == 3


def test_unknown_conversation_is_404():
    async def never_called(**_):
        raise AssertionError("no model call expected")

    response = client_with(never_called).post("/conversations/missing/messages", json={"message": "hi"})
    assert response.status_code == 404


def test_revision_changes_only_explicit_fields_and_requires_confirmation(monkeypatch):
    class RevisionRunner:
        prepared = []

        async def create_revision_draft(self, source, draft):
            self.prepared.append((source, draft))
            return {"schema_version": 2, "request_id": "r2", "draft": draft, "status": "awaiting_confirmation"}

    async def reopen(_plan_id):
        return SimpleNamespace(request=request(budgets=("1800.00",)))

    async def scenario():
        monkeypatch.setattr(api, "reopen_plan", reopen)
        api._runner = RevisionRunner()
        response = await api.revise_plan("p1", TripRevision(budgets=["2500.00"]))
        assert response["status"] == "awaiting_confirmation"
        source, draft = api._runner.prepared[0]
        assert source == "p1" and draft.budgets == ["2500.00"]
        assert draft.origin == "SFO" and draft.destinations == ["SEA"]
        assert draft.preference_order == request().preference_order
        try:
            await api.revise_plan("p1", TripRevision())
            assert False, "an empty revision should be rejected"
        except api.HTTPException as exc:
            assert exc.status_code == 422
        rerun = await api.revise_plan("p1", TripRevision(rerun=True))
        assert rerun["draft"].budgets == ["1800.00"]

    asyncio.run(scenario())


def test_feedback_is_recorded_for_a_known_plan_and_refused_for_an_unknown_one(monkeypatch):
    from types import SimpleNamespace

    saved = SimpleNamespace(request_id="r1", result=SimpleNamespace(trace_id="t1"))

    async def get_plan_version(plan_version_id):
        return saved if plan_version_id == "p1" else None

    recorded, queued = [], []
    monkeypatch.setattr(api, "record_plan_rating", lambda *args: recorded.append(args) or True)
    monkeypatch.setattr(api, "queue_for_review", lambda plan: queued.append(plan) or True)
    api._runner = SimpleNamespace(store=SimpleNamespace(get_plan_version=get_plan_version))
    client = TestClient(api.app)
    response = client.post("/plans/p1/feedback", json={"helpful": False, "note": "Hotel looks like a hostel."})
    assert response.status_code == 202 and response.json() == {"plan_version_id": "p1", "recorded": True}
    assert recorded == [("r1", "p1", False, "Hotel looks like a hostel.")]
    assert queued == [saved]  # a "not helpful" plan goes to the review dataset
    assert client.post("/plans/p1/feedback", json={"helpful": True}).status_code == 202
    assert queued == [saved]  # a helpful one does not
    assert client.post("/plans/missing/feedback", json={"helpful": True}).status_code == 404

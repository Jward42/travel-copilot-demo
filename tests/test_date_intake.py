import asyncio
from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient

from services.common.contracts import ConversationMessage, TripRevision
from services.common.traveler_time import traveler_today
from services.planner.app import api
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import request


class ScriptedExtractor:
    def __init__(self, *results):
        self.results = iter(results)
        self.today = []

    async def __call__(self, *, message, today, draft, config=None):
        from services.planner.app.model_port import ExtractionCall

        self.today.append(today)
        return ExtractionCall(result=next(self.results), model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)


TRIP = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-02-20",
                        return_date="2027-03-05", adults=2, rooms=1, budgets=["1800"])


@pytest.mark.parametrize(("instant", "expected"), [
    (datetime(2027, 7, 1, 0, 0, tzinfo=timezone.utc), date(2027, 6, 30)),
    (datetime(2027, 7, 1, 6, 59, tzinfo=timezone.utc), date(2027, 6, 30)),
    (datetime(2027, 7, 1, 7, 0, tzinfo=timezone.utc), date(2027, 7, 1)),
    (datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc), date(2026, 12, 31)),
    (datetime(2027, 1, 1, 7, 59, tzinfo=timezone.utc), date(2026, 12, 31)),
    (datetime(2027, 1, 1, 8, 0, tzinfo=timezone.utc), date(2027, 1, 1)),
])
def test_pacific_today_at_utc_and_local_midnight(instant, expected):
    extractor = ScriptedExtractor(TRIP)
    service = IntakeService(extractor, clock=lambda: instant)
    state = asyncio.run(service.start("A synthetic trip", timezone_name="America/Los_Angeles"))
    assert state.status == "awaiting_confirmation"
    assert extractor.today == [expected]
    assert traveler_today(now=instant) == expected  # MCP and typed API default


def test_followup_recomputes_today_and_accepts_another_iana_zone():
    clock = [datetime(2027, 7, 1, 6, 30, tzinfo=timezone.utc)]
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"], adults=2, rooms=1,
                                                  budgets=["1800"]),
                                  ExtractionResult(outbound_date="2027-07-12", return_date="2027-07-16"))
    service = IntakeService(extractor, clock=lambda: clock[0])

    async def scenario():
        first = await service.start("A synthetic trip", timezone_name="America/Los_Angeles")
        clock[0] = datetime(2027, 7, 2, 7, 30, tzinfo=timezone.utc)
        second = await service.reply(first.request_id, "July 12 to 16", timezone_name="America/New_York")
        return second

    assert asyncio.run(scenario()).status == "awaiting_confirmation"
    assert extractor.today == [date(2027, 6, 30), date(2027, 7, 2)]


@pytest.mark.parametrize(("message", "correction"), [
    ("Change it to February 29", ExtractionResult()),
    ("Change it to February 29", ExtractionResult(outbound_date="2027-02-29")),
    ("Change it to 02/29/2027", ExtractionResult()),
    ("Change it to 2027-02-29", ExtractionResult()),
])
def test_invalid_correction_blocks_confirmation_and_provider_then_recovers(message, correction):
    extractor = ScriptedExtractor(TRIP, correction, ExtractionResult(outbound_date="2027-03-01"))
    api._intake = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={"message": "A synthetic trip"}).json()
    url = f"/conversations/{first['request_id']}"
    blocked = client.post(url + "/messages", json={"message": message}).json()
    assert blocked["status"] == "clarification_needed"
    assert any("2027 has no February 29" in item for item in blocked["questions"])
    assert client.post(url + "/confirm").status_code == 409
    assert api._runner.drafts == api._runner.confirmed == []
    fixed = client.post(url + "/messages", json={"message": "March 1, 2027 instead"}).json()
    assert fixed["status"] == "awaiting_confirmation"
    assert fixed["draft"]["outbound_date"] == "2027-03-01"
    assert fixed["draft"]["date_question"] is None


def test_ambiguous_numeric_correction_offers_both_readings_and_reversed_dates_block():
    extractor = ScriptedExtractor(TRIP, ExtractionResult(outbound_date="2027-03-04"),
                                  ExtractionResult(outbound_date="2027-03-10"))
    service = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))

    async def scenario():
        first = await service.start("A synthetic trip")
        ambiguous = await service.reply(first.request_id, "Change departure to 03/04/2027")
        assert ambiguous.status == "clarification_needed"
        assert any("March 4 or April 3" in item for item in ambiguous.questions)
        assert ambiguous.draft.outbound_date == date(2027, 2, 20)
        reversed_trip = await service.reply(first.request_id, "March 10, 2027")
        assert reversed_trip.status == "clarification_needed"
        assert any("return date is not after" in item for item in reversed_trip.questions)

    asyncio.run(scenario())


@pytest.mark.parametrize(("message", "locale", "extracted", "expected_dates", "question"), [
    ("SFO to SEA, 05/10/2027 to 05/14/2027, two adults, one room, $1,800", None,
     ("2027-05-10", "2027-05-14"), (date(2027, 5, 10), date(2027, 5, 14)), None),
    ("SFO to SEA, 05/10/2027 to 05/14/2027, two adults, one room, $1,800", None,
     ("2027-10-05", "2027-05-14"), (date(2027, 5, 10), date(2027, 5, 14)), None),
    ("SFO to SEA, 14/05/2027 to 18/05/2027, two adults, one room, $1,800", "en-US",
     ("2027-05-14", "2027-05-18"), (date(2027, 5, 14), date(2027, 5, 18)), None),
    ("SFO to SEA, depart 05/10/2027, return May 14, two adults, one room, $1,800", "en-US",
     ("2027-05-10", "2027-05-14"), (date(2027, 5, 10), date(2027, 5, 14)), None),
    ("SFO to SEA, depart 05/10/2027, return May 14, two adults, one room, $1,800", "en-GB",
     ("2027-05-10", "2027-05-14"), (None, date(2027, 5, 14)), "May 10 or October 5"),
    ("SFO to SEA, depart 05/10/2027, return May 14, two adults, one room, $1,800", None,
     ("2027-05-10", "2027-05-14"), (None, date(2027, 5, 14)), "May 10 or October 5"),
])
def test_numeric_dates_use_message_evidence_then_us_browser_locale(
        message, locale, extracted, expected_dates, question):
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"],
                                                  outbound_date=extracted[0], return_date=extracted[1],
                                                  adults=2, rooms=1, budgets=["1800"]))
    api._intake = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    body = {"message": message}
    if locale:
        body["locale"] = locale
    state = client.post("/conversations", json=body).json()
    assert (state["draft"]["outbound_date"], state["draft"]["return_date"]) == tuple(
        value.isoformat() if value else None for value in expected_dates)
    if question:
        assert state["status"] == "clarification_needed"
        assert sum(question in item for item in state["questions"]) == 1
        assert not any("What departure date should I use" in item for item in state["questions"])
        assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
        assert api._runner.drafts == api._runner.confirmed == []
    else:
        assert state["status"] == "awaiting_confirmation"
        assert state["questions"] == []


def test_conflicting_numeric_orders_ask_once_and_block_provider():
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"],
                                                  outbound_date="2027-05-14", return_date="2027-05-18",
                                                  adults=2, rooms=1, budgets=["1800"]))
    api._intake = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message": "SFO to SEA, May 14? 14/05/2027 to 05/18/2027",
                                                     "locale": "en-US"}).json()
    assert state["status"] == "clarification_needed"
    assert len([item for item in state["questions"] if "numeric dates" in item]) == 1
    assert api._runner.drafts == api._runner.confirmed == []


def test_us_browser_locale_applies_on_followup_without_checkpointing_it():
    extractor = ScriptedExtractor(TRIP, ExtractionResult(outbound_date="2027-10-05",
                                                        return_date="2027-05-14"))
    service = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))

    async def scenario():
        first = await service.start("A synthetic trip")
        revised = await service.reply(first.request_id, "Change to 05/10/2027 through May 14, 2027",
                                      locale="en-US")
        snapshot = await service.graph.aget_state({"configurable": {"thread_id": first.request_id}})
        return revised, snapshot

    revised, snapshot = asyncio.run(scenario())
    assert revised.status == "awaiting_confirmation"
    assert revised.draft.outbound_date == date(2027, 5, 10)
    assert revised.draft.return_date == date(2027, 5, 14)
    assert "locale" not in snapshot.values


def test_timezone_contract_rejects_unknown_names():
    with pytest.raises(ValueError):
        ConversationMessage(message="A synthetic trip", timezone="Mars/Olympus")
    with pytest.raises(ValueError):
        TripRevision(timezone="../etc/passwd")


def test_api_forwards_timezone_and_rejects_invalid_names():
    extractor = ScriptedExtractor(TRIP)
    api._intake = IntakeService(extractor, clock=lambda: datetime(2027, 7, 1, 0, 30, tzinfo=timezone.utc))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    assert client.post("/conversations", json={"message": "A synthetic trip", "timezone": "Mars/Olympus"}).status_code == 422
    state = client.post("/conversations", json={"message": "A synthetic trip",
                                                "timezone": "Pacific/Auckland"}).json()
    assert state["status"] == "awaiting_confirmation"
    assert extractor.today == [date(2027, 7, 1)]


def test_confirmation_rechecks_local_today_before_any_provider_handoff():
    clock = [datetime(2027, 7, 1, 6, 30, tzinfo=timezone.utc)]
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"],
                                                  outbound_date="2027-06-30", return_date="2027-07-05",
                                                  adults=2, rooms=1, budgets=["1800"]))
    api._intake = IntakeService(extractor, clock=lambda: clock[0])
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={"message": "A synthetic trip",
                                                "timezone": "America/Los_Angeles"}).json()
    assert first["status"] == "awaiting_confirmation"
    clock[0] = datetime(2027, 7, 1, 7, 0, tzinfo=timezone.utc)
    checked = client.post(f"/conversations/{first['request_id']}/confirm",
                          json={"draft_version": first["draft_version"]}).json()
    assert checked["status"] == "clarification_needed"
    assert any("in the past" in item for item in checked["questions"])
    assert api._runner.drafts == api._runner.confirmed == []


def test_revision_uses_traveler_timezone_or_pacific_default(monkeypatch):
    from types import SimpleNamespace

    async def reopen(_):
        return SimpleNamespace(request=request().model_copy(update={
            "outbound_date": date(2027, 1, 1), "return_date": date(2027, 1, 5)}))

    class RevisionRunner:
        async def create_revision_draft(self, _source, draft):
            return draft

    monkeypatch.setattr(api, "reopen_plan", reopen)
    monkeypatch.setattr(api, "traveler_today", lambda name: traveler_today(
        name, datetime(2027, 1, 2, 0, 30, tzinfo=timezone.utc)))
    api._runner = RevisionRunner()

    async def scenario():
        default = await api.revise_plan("synthetic-plan", TripRevision(budgets=["2500"]))
        assert default.budgets == ["2500"]
        with pytest.raises(api.HTTPException) as exc:
            await api.revise_plan("synthetic-plan", TripRevision(budgets=["2500"], timezone="Pacific/Auckland"))
        assert exc.value.status_code == 422
        assert any("in the past" in item for item in exc.value.detail)

    asyncio.run(scenario())


def test_checkpoint_history_never_contains_traveler_text_after_a_followup():
    private = "synthetic private itinerary marker"
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO"), ExtractionResult(destinations=["SEA"]))
    service = IntakeService(extractor, clock=lambda: datetime(2026, 10, 20, tzinfo=timezone.utc))

    async def scenario():
        first = await service.start(private)
        await service.reply(first.request_id, private + " followup")
        history = [snapshot async for snapshot in service.graph.aget_state_history(
            {"configurable": {"thread_id": first.request_id}})]
        return history

    history = asyncio.run(scenario())
    assert len(history) > 2
    assert all(private not in repr(snapshot) for snapshot in history)
    assert all("pending_message" not in snapshot.values for snapshot in history)

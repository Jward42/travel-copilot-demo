import asyncio
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from services.planner.app import api
from services.planner.app.clarify import friendly_reply, reply_violations
from services.common.contracts import ConfirmedTripRequest, TripDraft, TripRevision
from services.planner.app.intake import ExtractionResult, to_trip_draft
from services.planner.app.intake_graph import IntakeService
from tests.test_conversation_api import RecordingRunner
from tests.test_intake_graph import ScriptedExtractor
from tests.test_domain import request

TODAY = date(2026, 10, 1)


def trip(**changes):
    fields = dict(origin="SFO", destinations=["SEA"], outbound_date="2027-05-10",
                  return_date="2027-05-14", adults=2, rooms=1, budgets=["800"])
    fields.update(changes)
    return ExtractionResult(**fields)


def test_person_budget_recomputes_from_original_on_party_changes_and_repeated_edits():
    extractor = ScriptedExtractor(trip(budget_basis="per_person"),
                                  ExtractionResult(adults=3, budgets=["1600"]),
                                  ExtractionResult(adults=3, budgets=["2400"]),
                                  ExtractionResult(budgets=["900"], budget_basis="per_person"))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to Seattle May 10-14, two adults, one room, $800 each", today=TODAY)
        assert first.status == "awaiting_confirmation"
        assert first.draft.budget_basis == "per_person"
        assert first.draft.budget_per_person == ["800"]
        assert first.draft.budgets == ["1600.00"]
        assert any("$800 per person × 2 travelers = $1,600 total" in note for note in first.notes)
        assert to_trip_draft(first.draft).budgets == ["1600.00"]
        second = await service.reply(first.request_id, "Make that three adults", today=TODAY)
        third = await service.reply(first.request_id, "Still three adults", today=TODAY)
        assert second.draft.budgets == third.draft.budgets == ["2400.00"]
        assert third.draft.budget_per_person == ["800"]
        assert to_trip_draft(third.draft).budgets == ["2400.00"]
        changed = await service.reply(first.request_id, "Change the budget to $900 each", today=TODAY)
        assert changed.draft.budget_per_person == ["900"]
        assert changed.draft.budgets == ["2700.00"]

    asyncio.run(scenario())


def test_children_are_included_in_per_person_total():
    service = IntakeService(ScriptedExtractor(trip(children=2, budget_basis="per_person")))
    state = asyncio.run(service.start("SFO to Seattle May 10-14, two adults and two children, $800 each",
                                      today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budgets == ["3200.00"]
    assert to_trip_draft(state.draft).adults == 4


def test_a_model_premultiplied_person_budget_uses_the_written_source_amount():
    service = IntakeService(ScriptedExtractor(trip(budgets=["1600"], budget_basis="per_person")))
    state = asyncio.run(service.start("SFO to SEA May 10-14, two adults, one room, $800 per person", today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budget_per_person == ["800"]
    assert state.draft.budgets == ["1600.00"]


@pytest.mark.parametrize("wording", [
    "$800 for each of us",
    "about $800 a person",
    "we each have $800 to spend",
    "$800pp",
    "$800 a head",
    "$800 per head",
])
def test_common_person_phrasings_keep_the_written_source_amount(wording):
    service = IntakeService(ScriptedExtractor(trip(budgets=["1600"], budget_basis="per_person")))
    state = asyncio.run(service.start(f"SFO to SEA May 10-14, two adults, one room, {wording}", today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budget_basis == "per_person"
    assert state.draft.budget_per_person == ["800"]
    assert state.draft.budgets == ["1600.00"]


@pytest.mark.parametrize(("wording", "basis"), [
    ("budget $800", "per_person"),
    ("budget $800; we each plan to spend that amount", "total"),
])
def test_unverified_person_basis_asks_and_blocks_provider_calls(wording, basis):
    api._intake = IntakeService(ScriptedExtractor(trip(budgets=["800"], budget_basis=basis)))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={
        "message": f"SFO to SEA May 10-14, two adults, one room, {wording}"}).json()
    assert first["status"] == "clarification_needed"
    assert first["draft"]["budget_issue"] == "basis_unclear"
    assert first["draft"]["budgets"] == []
    assert any("$800 per person or for the whole trip" in question for question in first["questions"])
    assert client.post(f"/conversations/{first['request_id']}/confirm").status_code == 409
    assert api._runner.drafts == api._runner.confirmed == []


def test_person_basis_question_resolves_from_a_followup():
    extractor = ScriptedExtractor(trip(budgets=["800"], budget_basis="per_person"),
                                  ExtractionResult(budgets=["800"], budget_basis="per_person"))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to SEA May 10-14, two adults, one room, budget $800", today=TODAY)
        second = await service.reply(first.request_id, "The $800 is per person", today=TODAY)
        assert first.status == "clarification_needed"
        assert second.status == "awaiting_confirmation"
        assert second.draft.budget_issue is None
        assert second.draft.budget_per_person == ["800"]
        assert second.draft.budgets == ["1600.00"]

    asyncio.run(scenario())


@pytest.mark.parametrize(("reply", "basis", "expected"), [
    ("Per person", "per_person", "1600.00"),
    ("Total for the trip", "total", "800"),
])
def test_person_basis_question_accepts_a_short_answer_using_the_stored_stated_amount(reply, basis, expected):
    extractor = ScriptedExtractor(trip(budgets=["800"], budget_basis="per_person"),
                                  ExtractionResult(budget_basis=basis))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to SEA May 10-14, two adults, one room, budget $800", today=TODAY)
        second = await service.reply(first.request_id, reply, today=TODAY)
        assert first.status == "clarification_needed"
        assert second.status == "awaiting_confirmation"
        assert second.draft.budget_basis == basis
        assert second.draft.budget_per_person == (["800"] if basis == "per_person" else [])
        assert second.draft.budgets == [expected]

    asyncio.run(scenario())


def test_an_unverified_model_person_amount_asks_without_a_provider_call():
    api._intake = IntakeService(ScriptedExtractor(trip(budgets=["1800"], budget_basis="per_person")))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={
        "message": "SFO to SEA May 10-14, two adults, one room, $800 per person"}).json()
    assert state["status"] == "clarification_needed"
    assert state["draft"]["budget_issue"] == "amount_mismatch"
    assert any("per-person amount" in question for question in state["questions"])
    assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
    assert api._runner.drafts == api._runner.confirmed == []


def test_each_way_fare_does_not_turn_the_total_budget_into_a_person_budget():
    service = IntakeService(ScriptedExtractor(trip(budgets=["400", "2000"], budget_basis="per_person",
                                                  budget_issue="separate_caps")))
    state = asyncio.run(service.start(
        "SFO to SEA May 10-14, two adults, one room, flights about $400 each way, budget $2,000",
        today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budget_basis == "total"
    assert state.draft.budgets == ["2000"]


def test_natural_split_caps_block_before_a_provider_call():
    api._intake = IntakeService(ScriptedExtractor(trip(budgets=["600", "800"])))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={
        "message": "SFO to SEA May 10-14, two adults, one room, $600 for flights and $800 for the hotel"}).json()
    assert state["status"] == "clarification_needed"
    assert state["draft"]["budget_issue"] == "separate_caps"
    assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
    assert api._runner.drafts == api._runner.confirmed == []


def test_hotel_distance_is_not_miles_payment_even_when_the_model_flags_points():
    service = IntakeService(ScriptedExtractor(trip(budgets=["2000"], budget_issue="points")))
    state = asyncio.run(service.start(
        "SFO to SEA May 10-14, two adults, one room, hotel within 10 miles of downtown, budget $2,000",
        today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budget_issue is None
    assert state.draft.budgets == ["2000"]


@pytest.mark.parametrize(("message", "extraction", "kind", "phrase"), [
    ("SFO to SEA May 10-14, two adults, hotel under $180 a night", trip(budgets=["180"]),
     "hotel_per_night", "$180 a night"),
    ("SFO to SEA May 10-14, two adults, $500 for flights and $700 for hotel",
     trip(budgets=["500", "700"]), "separate_caps", "flights and hotel together"),
    ("SFO to SEA May 10-14, two adults, budget $1–2k", trip(budgets=["1000", "2000"]),
     "range", "exact total trip budgets"),
    ("SFO to SEA May 10-14, two adults, use 40,000 points", trip(budgets=[]),
     "points", "points or miles"),
    ("SFO to SEA May 10-24, two adults, budget $800", trip(return_date="2027-05-24", budget_issue="implausible"),
     "implausible", "per person or for the whole trip"),
])
def test_other_budget_meanings_ask_and_make_zero_provider_calls(message, extraction, kind, phrase):
    api._intake = IntakeService(ScriptedExtractor(extraction))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message": message}).json()
    assert state["status"] == "clarification_needed"
    assert state["draft"]["budget_issue"] == kind
    assert any(phrase in question for question in state["questions"])
    assert sum("budget" in question.lower() or "points" in question.lower() for question in state["questions"]) == 1
    assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
    assert api._runner.drafts == api._runner.confirmed == []


def test_two_whole_trip_budgets_are_not_mistaken_for_separate_caps():
    extractor = ScriptedExtractor(trip(budgets=["1200", "1800"], budget_issue="separate_caps"))
    service = IntakeService(extractor)
    state = asyncio.run(service.start(
        "Compare flight and hotel trips with total budgets of $1,200 and $1,800", today=TODAY))
    assert state.status == "awaiting_confirmation"
    assert state.draft.budgets == ["1200", "1800"]
    assert state.draft.budget_issue is None


def test_answering_a_nightly_cap_with_a_total_clears_the_question():
    extractor = ScriptedExtractor(trip(budgets=["180"], budget_issue="hotel_per_night"),
                                  ExtractionResult(budgets=["2000"], budget_basis="total"))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to SEA May 10-14, two adults, hotel under $180 a night", today=TODAY)
        second = await service.reply(first.request_id, "Use $2,000 total for the trip", today=TODAY)
        assert first.status == "clarification_needed"
        assert second.status == "awaiting_confirmation"
        assert second.draft.budget_issue is None
        assert second.draft.budgets == ["2000"]

    asyncio.run(scenario())


def test_a_sanity_flag_can_be_answered_without_multiplying_a_derived_total():
    extractor = ScriptedExtractor(trip(return_date="2027-05-24", budget_issue="implausible"),
                                  ExtractionResult(budget_basis="per_person"))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to SEA May 10-24, two adults, budget $800", today=TODAY)
        second = await service.reply(first.request_id, "That is per person", today=TODAY)
        assert first.status == "clarification_needed"
        assert second.status == "awaiting_confirmation"
        assert second.draft.budget_per_person == ["800"]
        assert second.draft.budgets == ["1600.00"]

    asyncio.run(scenario())


def test_a_repeated_amount_does_not_reopen_the_sanity_question_after_person_confirmation():
    extractor = ScriptedExtractor(trip(return_date="2027-05-24", budget_issue="implausible"),
                                  ExtractionResult(budgets=["800"], budget_basis="per_person",
                                                   budget_issue="implausible"))
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to SEA May 10-24, two adults, budget $800", today=TODAY)
        second = await service.reply(first.request_id, "That $800 is per person", today=TODAY)
        assert second.status == "awaiting_confirmation"
        assert second.draft.budget_per_person == ["800"]
        assert second.draft.budgets == ["1600.00"]
        assert second.draft.budget_issue is None

    asyncio.run(scenario())


def test_reply_check_accepts_code_derived_total_but_rejects_an_invented_amount():
    service = IntakeService(ScriptedExtractor(trip(budget_basis="per_person")))
    draft = asyncio.run(service.start("SFO to SEA May 10-14, two adults, $800 each", today=TODAY)).draft
    assert reply_violations("$800 per person gives a $1,600 total budget.", draft, []) == []
    assert any("amount" in item for item in reply_violations("The total budget is $1,700.", draft, []))


def test_clarifier_receives_the_code_written_derivation():
    service = IntakeService(ScriptedExtractor(trip(budget_basis="per_person")))
    draft = asyncio.run(service.start("SFO to SEA May 10-14, two adults, $800 each", today=TODAY)).draft
    seen = {}

    async def clarify(**inputs):
        seen.update(inputs)
        return SimpleNamespace(text="Which date should I use for departure? The budget is $1,600 total.")

    from services.planner.app.intake import Issue
    issues = [Issue("dates_missing", "dates", "Which departure date should I use?")]
    reply, outcome = asyncio.run(friendly_reply(clarify, "A synthetic follow-up", draft, issues))
    assert outcome == "ok" and "$1,600" in reply
    assert seen["amount_facts"] == ["$800 per person × 2 travelers = $1,600 total"]


def test_confirmed_per_person_basis_survives_a_party_revision(monkeypatch):
    service = IntakeService(ScriptedExtractor(trip(budget_basis="per_person")))
    state = asyncio.run(service.start("SFO to SEA May 10-14, two adults, $800 each", today=TODAY))
    saved_request = ConfirmedTripRequest(**to_trip_draft(state.draft).model_dump(),
                                         request_id="synthetic", confirmed_at=datetime.now(timezone.utc))
    assert saved_request.budget_per_person == ["800"]
    assert saved_request.budgets == ["1600.00"]
    monkeypatch.setattr(api, "reopen_plan", lambda _: asyncio.sleep(0, result=SimpleNamespace(request=saved_request)))

    class RevisionRunner:
        async def create_revision_draft(self, _source, draft):
            return draft

    api._runner = RevisionRunner()
    changed = asyncio.run(api.revise_plan("synthetic", TripRevision(adults=3)))
    assert changed.budget_basis == "per_person"
    assert changed.budget_per_person == ["800"]
    assert changed.budgets == ["2400.00"]
    repeated = asyncio.run(api.revise_plan("synthetic", TripRevision(adults=3)))
    assert repeated.budgets == ["2400.00"]
    switched = asyncio.run(api.revise_plan("synthetic", TripRevision(budgets=["3000"])))
    assert switched.budget_basis == "total" and switched.budget_per_person == []


def test_typed_per_person_contract_derives_total_and_old_plans_load():
    source = request().model_dump(mode="json", exclude={"request_id", "confirmed_at"})
    per_person = TripDraft.model_validate({**source, "schema_version": 2, "adults": 2,
                                           "budgets": [], "budget_basis": "per_person",
                                           "budget_per_person": ["800"]})
    assert per_person.budgets == ["1600.00"]
    with pytest.raises(ValueError):
        TripDraft.model_validate({**source, "schema_version": 2, "adults": 2,
                                  "budgets": ["2400"], "budget_basis": "per_person",
                                  "budget_per_person": ["800"]})
    old = request().model_dump(mode="json", exclude={"budget_basis", "budget_per_person"})
    loaded = ConfirmedTripRequest.model_validate(old)
    assert loaded.budget_basis == "total" and loaded.budget_per_person == []

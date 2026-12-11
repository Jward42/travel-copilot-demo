"""Unmet requests are recorded once per conversation as fixed fields, and the nightly report counts them."""
import asyncio
import json
from datetime import date

from services.planner.app import observability
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from services.planner.app.unsupported import ExtractedUnsupportedItem
from scripts.unmet_report import summarize
from tests.test_intake_graph import ScriptedExtractor

TODAY = date(2026, 10, 22)
TRIP = dict(origin="SFO", destinations=["SEA"], outbound_date="2027-05-12", return_date="2027-05-16",
            adults=2, rooms=1, budgets=["1800"])
# Synthetic sensitive text: none of it may reach a record.
FIRST = ("SFO to Seattle May 12-16 2027, 2 adults, one room, $1,800. We need business class. "
         "A rental car would be nice. My passport is X1234567, email traveler@example.com.")


def item(kind, strength, phrase):
    return ExtractedUnsupportedItem(kind=kind, strength=strength, phrase=phrase)


def test_items_are_recorded_once_with_fixed_fields_and_acceptance_once(monkeypatch):
    records: list[dict] = []

    async def capture(_config, items):
        records.extend(items)

    monkeypatch.setattr(observability, "record_unmet_requests", capture)
    extractor = ScriptedExtractor(
        ExtractionResult(**TRIP, unsupported_items=[item("premium_cabin", "required", "We need business class"),
                                                    item("rental_car", "preferred", "A rental car would be nice")]),
        # The traveler repeats the requirement: the same kind is not recorded again.
        ExtractionResult(unsupported_items=[item("premium_cabin", "required", "business class please")]),
        ExtractionResult(accepts_alternative=True),
    )

    async def scenario():
        service = IntakeService(extractor)
        first = await service.start(FIRST, today=TODAY)
        await service.reply(first.request_id, "business class please", today=TODAY)
        return await service.reply(first.request_id, "Yes, economy is fine", today=TODAY)

    final = asyncio.run(scenario())
    assert final.status == "awaiting_confirmation"
    assert records == [
        {"kind": "premium_cabin", "strength": "required", "stage": "first_message", "blocked": True, "accepted": False},
        {"kind": "rental_car", "strength": "preferred", "stage": "first_message", "blocked": False, "accepted": False},
        {"kind": "premium_cabin", "strength": "required", "stage": "accepted", "blocked": True, "accepted": True},
    ]
    text = json.dumps(records)
    for secret in ("X1234567", "traveler@example.com", "business class", "rental car", "Seattle"):
        assert secret not in text


def test_recorded_observations_carry_only_the_fixed_fields(monkeypatch):
    seen: list[dict] = []

    class Recorder:
        def __init__(self, _function):
            pass

        async def ainvoke(self, _value, config):
            seen.append(config["metadata"])

    monkeypatch.setattr(observability, "RunnableLambda", Recorder)
    config = {"metadata": {"langfuse_session_id": "s"}}
    asyncio.run(observability.record_unmet_requests(config, [
        {"kind": "specific_hotel", "strength": "required", "stage": "first_message", "blocked": False,
         "accepted": False, "name": "Conrad", "phrase": "only at the Conrad"}]))
    asyncio.run(observability.record_clarify_outcome(config, "rejected: states an amount the traveler did not give: $450"))
    assert set(seen[0]) - {"langfuse_session_id"} == set(observability.UNMET_FIELDS)
    assert seen[1]["outcome"] == "rejected" and "$450" not in json.dumps(seen)


def test_report_counts_reconcile_with_events_and_ignore_extra_fields():
    unmet = [
        {"metadata": {"kind": "premium_cabin", "strength": "required", "stage": "first_message", "blocked": True,
                      "accepted": False, "phrase": "leaked text"}},
        {"metadata": {"kind": "premium_cabin", "strength": "required", "stage": "accepted", "blocked": True,
                      "accepted": True}},
        {"metadata": {"kind": "premium_cabin", "strength": "preferred", "stage": "follow_up", "blocked": False,
                      "accepted": False}},
        {"metadata": {"kind": "rental_car", "strength": "unclear", "stage": "first_message", "blocked": False,
                      "accepted": False}},
        {"metadata": {}},
    ]
    clarify = [{"metadata": {"outcome": outcome}} for outcome in ("ok", "ok", "rejected", "timeout", "code_disclosure")]
    report = summarize(unmet, clarify)
    assert report["unmet_raised"] == 3
    assert report["unmet_by_kind"]["premium_cabin"] == {
        "raised": 2, "blocked": 1, "required": 1, "preferred": 1, "unclear": 0, "accepted": 1}
    assert report["unmet_by_kind"]["rental_car"]["unclear"] == 1
    assert report["clarify_replies"] == {
        "outcomes": {"ok": 2, "rejected": 1, "timeout": 1, "code_disclosure": 1},
        "model_attempts": 4, "fell_back_to_code_text": 2, "fallback_rate": 0.5}
    assert "leaked text" not in json.dumps(report)


def test_an_empty_day_reports_zero_without_failing():
    assert summarize([], []) == {"unmet_by_kind": {}, "unmet_raised": 0, "clarify_replies": {
        "outcomes": {}, "model_attempts": 0, "fell_back_to_code_text": 0, "fallback_rate": None},
        "repeated_questions": {"conversations_with_a_repeat": 0, "repeated_turns": 0, "conversations_asked": 0}}


def test_repeated_questions_count_conversations_asked_the_same_thing_again():
    def turn(session, issues, at):
        return {"metadata": {"conversation": session, "outcome": "ok", "issues": issues}, "startTime": at}
    clarify = [turn("a", "destination_ambiguous", "2026-11-01T20:07:00Z"),
               turn("a", "destination_ambiguous", "2026-11-01T20:08:00Z"),
               turn("a", "destination_ambiguous", "2026-11-01T20:09:00Z"),
               turn("b", "rooms_missing,budget_missing", "2026-11-01T20:10:00Z"),
               turn("b", "budget_missing", "2026-11-01T20:11:00Z"),
               turn("c", "", "2026-11-01T20:12:00Z")]
    report = summarize([], clarify)["repeated_questions"]
    assert report == {"conversations_with_a_repeat": 1, "repeated_turns": 2, "conversations_asked": 2}

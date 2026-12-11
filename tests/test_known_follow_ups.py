"""Regression tests for the follow-ups found in the October 2026 reviews."""
import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from services.common.contracts import DraftFields
from services.planner.app import model_port
from services.planner.app.clarify import reply_violations
from services.planner.app.intake import (
    ExtractionResult, find_issues, post_extraction, stated_budget_currency,
)
from services.planner.app.intake_graph import IntakeService
from services.planner.app.unsupported import ExtractedUnsupportedItem
from tests.test_intake_graph import ScriptedExtractor

TODAY = date(2026, 10, 24)
TRIP = dict(origin="SFO", destinations=["SEA"], outbound_date="2027-05-10", return_date="2027-05-14",
            adults=2, rooms=1)


@pytest.mark.parametrize("message,budgets,expected", [
    ("We won 500 in a raffle; budget $2,000 total.", ["2000"], ("USD", False)),
    ("Our bags are 50 pounds each, budget $2,000.", ["2000"], ("USD", False)),
    ("It's 2000 for both of us, in dollars: $2000.", ["2000"], ("USD", False)),
    ("Budget 2,000 pounds for the trip.", ["2000"], ("GBP", False)),
    ("Budget of 1,500,000 won.", ["1500000"], ("KRW", False)),
    ("Budget S$2,000.", ["2000"], ("SGD", False)),
    ("Budget 2,000 euros.", ["2000"], ("EUR", False)),
])
def test_everyday_currency_words_name_a_currency_only_beside_the_budget(message, budgets, expected):
    assert stated_budget_currency(message, None, budgets) == expected


def test_we_each_without_an_amount_does_not_ask_the_budget_basis():
    message = "Two adults from SFO to Seattle May 10-14 2027, one room, we each want a window seat, budget $2,000."
    draft = post_extraction(DraftFields(), ExtractionResult(**TRIP, budgets=["2000"]), message, TODAY)
    assert draft.budgets == ["2000"] and draft.budget_issue is None and not find_issues(draft, TODAY)
    each = post_extraction(DraftFields(), ExtractionResult(**TRIP, budgets=["800"]),
                           "SFO to Seattle May 10-14 2027, 2 adults, one room, we each have $800.", TODAY)
    assert each.budget_basis == "per_person" and each.budgets == ["1600.00"]


def test_a_basis_answer_without_an_amount_still_settles_the_question():
    current = DraftFields(**{**TRIP, "outbound_date": date(2027, 5, 10), "return_date": date(2027, 5, 14)},
                          budget_issue="basis_unclear", budget_issue_amount="800")
    draft = post_extraction(current, ExtractionResult(), "per person", TODAY)
    assert draft.budget_basis == "per_person" and draft.budget_per_person == ["800"]


def test_a_points_reply_that_asks_for_a_cash_total_passes():
    draft = DraftFields(**{**TRIP, "outbound_date": date(2027, 5, 10), "return_date": date(2027, 5, 14)},
                        budget_issue="points", budget_issue_amount="40000")
    issues = find_issues(draft, TODAY)
    reply = ("I understood your Seattle round trip for two adults from SFO, May 10 to 14, with one room. "
             "I can't price trips with points or miles yet. What cash total in US dollars should I use?")
    assert [issue.code for issue in issues] == ["budget_meaning_unclear"]
    assert reply_violations(reply, draft, issues) == []


@pytest.mark.parametrize("phrase,strength,asks", [
    ("My mom might need wheelchair access", "preferred", True),
    ("Wheelchair access would be nice", "preferred", False),
    ("Wheelchair access is required", "required", True),
])
def test_a_possible_accessibility_need_is_asked_not_just_noted(phrase, strength, asks):
    message = f"SFO to Seattle May 10-14 2027, 2 adults, one room, $2,000. {phrase}."
    draft = post_extraction(DraftFields(), ExtractionResult(**TRIP, budgets=["2000"], unsupported_items=[
        ExtractedUnsupportedItem(kind="pets_accessibility", strength=strength, phrase=phrase)]), message, TODAY)
    assert any(issue.code == "unsupported_pets_accessibility" for issue in find_issues(draft, TODAY)) is asks


def test_a_list_of_one_countrys_airports_becomes_the_country_question():
    message = "Two of us from Chicago to Japan, April 3-17 2027, budget $8,000, one room"
    draft = post_extraction(DraftFields(), ExtractionResult(
        origin="ORD", destinations=["KIX", "ITM", "NGO"], destinations_ambiguous=["Tokyo"],
        outbound_date="2027-04-03", return_date="2027-04-17", adults=2, rooms=1, budgets=["8000"]), message, TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Japan"]
    named = post_extraction(DraftFields(), ExtractionResult(
        origin="ORD", destinations=["KIX", "HND"], outbound_date="2027-04-03", return_date="2027-04-17",
        adults=2, rooms=1, budgets=["8000"]), "Chicago to Osaka or Tokyo Haneda, Japan, April 3-17 2027", TODAY)
    assert "Japan" not in named.destinations_ambiguous and "HND" in named.destinations


def test_a_destination_added_with_the_city_answer_is_kept():
    current = DraftFields(origin="BOS", destinations_ambiguous=["Japan"])
    draft = post_extraction(current, ExtractionResult(destinations=["SEA", "ITM"]), "Osaka, and add Seattle", TODAY)
    assert draft.destinations == ["SEA"] and draft.destinations_ambiguous == ["Osaka"]


def test_the_model_reply_is_shown_for_the_turn_but_never_checkpointed():
    reply_text = "Two of you to Seattle sounds lovely! How many hotel rooms do you need, and what budget?"

    async def clarify(**_):
        return SimpleNamespace(text=reply_text)

    async def scenario():
        service = IntakeService(ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"],
                                                                   outbound_date="2027-05-10",
                                                                   return_date="2027-05-14", adults=2)),
                                clarify=clarify)
        state = await service.start("SFO to Seattle May 10-14 2027 for two", today=TODAY)
        assert state.message == reply_text and state.questions_in_message
        snapshot = await service.graph_for(state.request_id).aget_state({"configurable": {"thread_id": state.request_id}})
        assert reply_text not in str(snapshot.values)
        later = await service.state(state.request_id)
        assert later.message != reply_text and not later.questions_in_message and later.questions
    asyncio.run(scenario())


def test_an_output_length_failure_falls_back_to_the_next_model(monkeypatch):
    class LengthFinishReasonError(Exception):
        pass

    result = ExtractionResult(**TRIP)

    def primary(_input):
        raise LengthFinishReasonError("output hit the token limit")

    def fallback(_input):
        raw = AIMessage(content="", response_metadata={"model_name": "claude-haiku-5-5"},
                        usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
        return {"raw": raw, "parsed": result, "parsing_error": None}

    port = model_port.ModelPort("openai:gpt-5.4-mini", fallback_model="anthropic:claude-haiku-5-5")
    monkeypatch.setattr(port, "_structured", lambda model, schema=None: RunnableLambda(
        primary if model.startswith("openai:") else fallback))

    async def prompt(*_):
        return model_port.EXTRACTION_PROMPT, None, "test", 0
    monkeypatch.setattr(port, "_prompt", prompt)
    call = asyncio.run(port.extract(message="SFO to Seattle", today=TODAY, draft=DraftFields()))
    assert call.result == result and call.model == "anthropic:claude-haiku-5-5"


def test_any_hotel_accepts_instead_of_requiring_an_unnamed_hotel():
    current = DraftFields(**{**TRIP, "destinations": ["LAS"], "outbound_date": date(2027, 5, 10),
                             "return_date": date(2027, 5, 14)}, unsupported_items=[
        {"kind": "specific_hotel", "strength": "required", "name": "Hilton"}])
    draft = post_extraction(current, ExtractionResult(unsupported_items=[ExtractedUnsupportedItem(
        kind="specific_hotel", strength="required", phrase="Any hotel is fine")]), "Any hotel is fine", TODAY)
    [item] = draft.unsupported_items
    assert item.accepted and item.name == "Hilton"
    assert not any(issue.group == "unsupported" for issue in find_issues(draft, TODAY))


@pytest.mark.parametrize("phrase,nights", [("a weekend", 2), ("a long weekend", 3)])
def test_a_weekend_in_a_month_has_a_trip_length(phrase, nights):
    message = f"Austin for {phrase} in March, flying from SEA, 2 adults, 1 room, $1,200 total."
    draft = post_extraction(DraftFields(), ExtractionResult(
        origin="SEA", destinations=["AUS"], window_start="2027-03-01", window_end="2027-03-31", weekend_only=True,
        adults=2, rooms=1, budgets=["1200"]), message, TODAY)
    assert draft.flexible_dates and draft.nights == nights and draft.weekend_only


def test_a_fixed_start_with_stated_nights_gets_its_return_date():
    message = "SFO to Seattle on April 12 for 4 nights, 2 adults, 1 room, $1,800."
    draft = post_extraction(DraftFields(), ExtractionResult(
        origin="SFO", destinations=["SEA"], outbound_date="2027-04-12", nights=4, adults=2, rooms=1,
        budgets=["1800"]), message, TODAY)
    assert draft.return_date == date(2027, 4, 16) and not draft.flexible_dates


@pytest.mark.parametrize("model_date", ["2027-02-28", "2027-03-01"])
def test_a_model_substitute_for_an_impossible_date_is_not_kept(model_date):
    message = ("From SFO to Seattle, depart February 29, 2027 and return March 5, 2027, two adults, "
               "one room, budget $1,800.")
    draft = post_extraction(DraftFields(), ExtractionResult(
        origin="SFO", destinations=["SEA"], outbound_date=model_date, return_date="2027-03-05", adults=2,
        rooms=1, budgets=["1800"]), message, TODAY)
    assert draft.outbound_date is None and draft.return_date == date(2027, 3, 5)
    assert draft.date_question.startswith("2027 has no February 29")

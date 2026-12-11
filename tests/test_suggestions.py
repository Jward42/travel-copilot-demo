"""Unpriced ideas enter planning only after an explicit selection and confirmation."""
import asyncio
from datetime import date

import pytest

from fastapi.testclient import TestClient

from services.planner.app import api
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import ExtractionResult, SuggestionProposal, SuggestionResult, resolve_suggestions
from services.planner.app.intake import fixture_destinations
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall, SuggestionCall, SUGGESTION_PROMPT
from services.common.contracts import DraftFields
from scripts.run_suggestion_eval import load_cases, score
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import envelope, flight, request, stay


def suggestion_call(*proposals):
    return SuggestionCall(result=SuggestionResult(suggestions=list(proposals)), model="stub", prompt_version="test",
                          input_tokens=1, output_tokens=1, latency_ms=0)


def test_code_caps_and_filters_invalid_or_priced_model_ideas():
    raw = SuggestionResult(suggestions=[
        SuggestionProposal(place="Atlantis", airport_code="XXX", reason="Imaginary place"),
        SuggestionProposal(place="Seattle", airport_code="SEA", reason="Only $500 for this trip"),
        SuggestionProposal(place="Seattle", airport_code="SEA", reason="Coastal city"),
        SuggestionProposal(place="Portland", airport_code="PDX", reason="Good food scene"),
        SuggestionProposal(place="Denver", airport_code="DEN", reason="Mountain access"),
        SuggestionProposal(place="Austin", airport_code="AUS", reason="Music scene"),
    ])
    ideas = resolve_suggestions(raw, "SFO")
    assert [item.airport_code for item in ideas] == ["SEA", "PDX", "DEN"]
    assert all(item.price_status == "unpriced" and "$" not in item.reason for item in ideas)


def test_suggestion_prompt_has_a_user_turn_for_gemini_compatibility():
    from langchain_core.messages import HumanMessage
    from langchain_core.prompts import ChatPromptTemplate

    messages = ChatPromptTemplate.from_messages(
        [(item["role"], item["content"].replace("{{draft}}", "{draft}")) for item in SUGGESTION_PROMPT]
    ).format_messages(draft='{"origin":"SFO"}')
    assert isinstance(messages[-1], HumanMessage)
    assert "SFO" in messages[-1].content


def test_recorded_price_badge_uses_the_exact_trip_key():
    captured = DraftFields(origin="SFO", outbound_date=date(2027, 5, 14), return_date=date(2027, 5, 17),
                           adults=2, rooms=1)
    coverage = fixture_destinations(captured)
    assert coverage == {"SEA", "PDX"}
    assert fixture_destinations(captured.model_copy(update={"adults": 3})) == set()
    synthetic = captured.model_copy(update={"outbound_date": date(2027, 4, 12),
                                            "return_date": date(2027, 4, 16)})
    assert fixture_destinations(synthetic) == {"SEA"}
    ideas = resolve_suggestions(SuggestionResult(suggestions=[
        SuggestionProposal(place="Seattle", airport_code="SEA", reason="Waterfront"),
        SuggestionProposal(place="Boston", airport_code="BOS", reason="Museums"),
    ]), "SFO", coverage)
    assert [item.fixture_price_available for item in ideas] == [True, False]


def test_frozen_eval_scores_raw_output_before_filtering():
    assert len(load_cases()) == 6
    result = score(SuggestionResult(suggestions=[
        SuggestionProposal(place="Seattle", airport_code="SEA", reason="Waterfront"),
        SuggestionProposal(place="Atlantis", airport_code="XXX", reason="Invented place"),
        SuggestionProposal(place="Portland", airport_code="PDX", reason="$250 trip"),
        SuggestionProposal(place="Denver", airport_code="DEN", reason="Mountains"),
    ]), "SFO")
    assert result["raw_count"] == 4 and not result["count_valid"]
    assert result["raw_valid_places"] == 3 and result["raw_amount_free"] == 3
    assert [item["key"] for item in result["delivered"]] == ["SEA", "DEN"]


def test_ambiguous_place_stays_unpriced_and_requires_airport_clarification():
    ideas = resolve_suggestions(SuggestionResult(suggestions=[
        SuggestionProposal(place="New York", airport_code="JFK", reason="Museums and neighborhoods"),
    ]), "SFO")
    assert len(ideas) == 1 and ideas[0].airport_code is None and ideas[0].key == "metro:New York"


def test_failed_suggestion_call_can_be_replaced_by_a_named_destination():
    extracts = 0

    async def extract(**_):
        nonlocal extracts
        extracts += 1
        result = (ExtractionResult(origin="SFO") if extracts == 1 else
                  ExtractionResult(outbound_date="2027-04-12", return_date="2027-04-16",
                                   adults=2, rooms=1, cost_discovery=True, suggestions_requested=True)
                  if extracts == 2 else ExtractionResult(destinations=["SEA"]))
        return ExtractionCall(result=result, model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)

    async def unavailable(**_):
        raise ConnectionError("model unavailable")

    async def scenario():
        service = IntakeService(extract, suggest=unavailable)
        first = await service.start("SFO", today=date(2026, 10, 1))
        assert first.status == "clarification_needed"
        with pytest.raises(ConnectionError):
            await service.reply(first.request_id, "April 12-16, two adults, one room. Where should we go?")
        recovered = await service.reply(first.request_id, "Seattle")
        assert recovered.status == "awaiting_confirmation" and recovered.draft.destinations == ["SEA"]
        assert extracts == 3

    asyncio.run(scenario())


def test_choosing_an_ambiguous_city_keeps_the_other_chosen_destination():
    calls = 0

    async def extract(**_):
        nonlocal calls
        calls += 1
        result = (ExtractionResult(origin="SFO", outbound_date="2027-04-12", return_date="2027-04-16",
                                   adults=2, rooms=1, cost_discovery=True, suggestions_requested=True)
                  if calls == 1 else ExtractionResult(destinations=["ORD"]))
        return ExtractionCall(result=result, model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)

    async def suggest(**_):
        return suggestion_call(
            SuggestionProposal(place="Seattle", airport_code="SEA", reason="Waterfront"),
            SuggestionProposal(place="Chicago", airport_code=None, reason="Architecture"),
        )

    async def scenario():
        service = IntakeService(extract, suggest=suggest)
        offered = await service.start("Where should we go?", today=date(2026, 10, 1))
        selected = await service.select(offered.request_id, ["SEA", "metro:Chicago"])
        assert selected.status == "clarification_needed" and selected.draft.destinations == ["SEA"]
        assert selected.draft.destinations_ambiguous == ["Chicago"]
        resolved = await service.reply(offered.request_id, "ORD")
        assert resolved.status == "awaiting_confirmation"
        assert resolved.draft.destinations == ["SEA", "ORD"]
        assert resolved.draft.destinations_ambiguous == []

    asyncio.run(scenario())


def test_choosing_a_curated_metro_searches_its_airports_without_a_question():
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(origin="SFO", outbound_date="2027-04-12", return_date="2027-04-16",
                                                      adults=2, rooms=1, cost_discovery=True, suggestions_requested=True),
                              model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    async def suggest(**_):
        return suggestion_call(SuggestionProposal(place="New York", airport_code=None, reason="Museums"))

    async def scenario():
        service = IntakeService(extract, suggest=suggest)
        offered = await service.start("Leaving from SFO, where should we go?", today=date(2026, 10, 1))
        selected = await service.select(offered.request_id, ["metro:New York"])
        assert selected.status == "awaiting_confirmation" and selected.draft.destinations == ["JFK"]
        assert selected.draft.airport_groups == {"JFK": ["JFK", "EWR", "LGA"]}
        assert selected.draft.stay_areas == {"JFK": "New York, NY"}

    asyncio.run(scenario())


def test_choose_two_then_confirm_uses_two_separate_pools():
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(origin="SFO", outbound_date="2027-04-12",
                                                      return_date="2027-04-16", adults=2, rooms=1,
                                                      cost_discovery=True, suggestions_requested=True),
                              model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    async def suggest(**_):
        return suggestion_call(
            SuggestionProposal(place="Seattle", airport_code="SEA", reason="Waterfront and museums"),
            SuggestionProposal(place="Portland", airport_code="PDX", reason="Food and parks"),
            SuggestionProposal(place="Denver", airport_code="DEN", reason="Mountain access"),
        )

    api._intake = IntakeService(extract, suggest=suggest)
    api._runner = RecordingRunner()
    client = TestClient(api.app)
    first = client.post("/conversations", json={"message": "From SFO, where should we go?"}).json()
    assert first["status"] == "suggestions_offered"
    assert len(first["suggestions"]) == 3
    assert [item["fixture_price_available"] for item in first["suggestions"]] == [True, False, False]
    assert api._runner.drafts == api._runner.confirmed == []
    assert client.post(f"/conversations/{first['request_id']}/confirm").status_code == 409
    assert client.post(f"/conversations/{first['request_id']}/suggestions", json={"keys": ["XXX"]}).status_code == 422

    selected = client.post(f"/conversations/{first['request_id']}/suggestions",
                           json={"keys": ["SEA", "PDX"]}).json()
    assert selected["status"] == "awaiting_confirmation"
    assert selected["draft"]["destinations"] == ["SEA", "PDX"]
    assert api._runner.drafts == api._runner.confirmed == []
    confirmed = client.post(f"/conversations/{first['request_id']}/confirm",
                            json={"draft_version": selected["draft_version"]}).json()
    assert confirmed["status"] == "planning"
    assert api._runner.confirmed == [first["request_id"]]

    calls = []

    async def tool(query):
        calls.append(query.destination)
        code = query.destination
        return envelope([flight(f"F-{code}", "800.00", destination=code)],
                        [stay(f"H-{code}", "700.00")], pool=f"pool-{code}")

    planned = asyncio.run(build_planning_graph(tool=tool).ainvoke({
        "request": request(tuple(selected["draft"]["destinations"]), budgets=()),
        "trace_id": "test", "execution_mode": "fixture", "warnings": [],
    }))["result"]
    assert calls == ["SEA", "PDX"]
    assert [item.candidate_pool_id for item in planned.alternatives] == ["pool-SEA", "pool-PDX"]
    assert planned.comparison.status == "ranked"

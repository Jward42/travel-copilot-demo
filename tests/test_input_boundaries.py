"""PR 1 request boundaries, exercised through the production intake service."""
import asyncio
from datetime import date

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.common.contracts import DraftFields, ToolTripQuery, TripDraft
from services.planner.app import api
from services.planner.app.intake import ExtractionResult, SuggestionProposal, SuggestionResult, post_extraction, resolve_suggestions
from services.planner.app.intake_graph import IntakeService
from services.tools.app import serpapi, server
from services.tools.app.retrieval import LiveRetriever
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import request
from tests.test_intake_graph import ScriptedExtractor
from tests.test_serpapi import FLIGHTS, HOTELS, QUERY

TODAY = date(2026, 10, 1)


def intake_state(message: str, result: ExtractionResult):
    return asyncio.run(IntakeService(ScriptedExtractor(result)).start(message, today=TODAY))


def test_qualified_portland_never_confirms_the_wrong_airport():
    result = ExtractionResult(origin="SFO", destinations=["PDX"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"])
    service = IntakeService(ScriptedExtractor(result, ExtractionResult(destinations=["PWM"])))

    async def scenario():
        first = await service.start("SFO to Portland, Maine, April 12 to 16, 2027, two adults, one room, $1800", TODAY)
        assert first.status == "clarification_needed" and first.draft.destinations == []
        assert first.draft.destinations_ambiguous == ["Portland, Maine"]
        assert any("Portland, Maine" in question for question in first.questions)
        second = await service.reply(first.request_id, "Use PWM")
        assert second.status == "awaiting_confirmation" and second.draft.destinations == ["PWM"]

    asyncio.run(scenario())


def test_catalog_fallback_resolves_a_known_state_and_rejects_a_wrong_suggestion():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["ZZZ"]),
                            "SFO to Portland, Maine", TODAY)
    assert draft.destinations == ["PWM"] and draft.destinations_ambiguous == []
    ideas = resolve_suggestions(SuggestionResult(suggestions=[
        SuggestionProposal(place="Portland, Maine", airport_code="PDX", reason="Synthetic idea")]), "SFO")
    assert ideas == []


@pytest.mark.parametrize("place,code", [
    ("Austin, TX", "AUS"), ("Austin, Texas", "AUS"), ("Atlanta, Georgia", "ATL"),
    ("Seattle, WA", "SEA"), ("Portland, Oregon", "PDX"), ("Portland, Maine", "PWM"),
    ("Columbus, OH", "CMH"), ("Columbus, GA", "CSG"),
    ("Charleston, SC", "CHS"), ("Charleston, WV", "CRW"),
    ("Springfield, IL", "SPI"), ("Springfield, MO", "SGF"),
    ("Rochester, NY", "ROC"), ("Rochester, MN", "RST"),
    ("Albany, NY", "ALB"), ("Albany, GA", "ABY"),
    ("Columbia, SC", "CAE"), ("Columbia, MO", "COU"),
    ("Jacksonville, FL", "JAX"), ("Jacksonville, NC", "OAJ"),
    ("Wilmington, NC", "ILM"), ("Kansas City, KS", "MCI"),
])
def test_qualified_us_city_uses_the_matching_airport_without_an_extra_question(place, code):
    result = ExtractionResult(origin="SFO", destinations=[code], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"])
    state = intake_state(f"SFO to {place}, 2027-04-12 to 2027-04-16, 2 adults, 1 room, $1800", result)
    assert state.status == "awaiting_confirmation"
    assert state.draft.destinations == [code] and not state.draft.destinations_ambiguous


def test_qualified_origin_and_unknown_ambiguous_state():
    ready = intake_state("Seattle, WA to SFO, 2027-04-12 to 2027-04-16, 2 adults, 1 room, $1800",
                         ExtractionResult(origin="SEA", destinations=["SFO"], outbound_date="2027-04-12",
                                          return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]))
    assert ready.status == "awaiting_confirmation" and ready.draft.origin == "SEA"
    unclear = intake_state("SFO to Portland, Washington, 2027-04-12 to 2027-04-16, 2 adults, 1 room, $1800",
                           ExtractionResult(origin="SFO", destinations=["PDX"], outbound_date="2027-04-12",
                                            return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]))
    assert unclear.status == "clarification_needed" and unclear.draft.destinations == []


def test_qualified_alias_path_resolves_a_single_state_airport():
    state = intake_state("SFO to Austin, TX, 2027-04-12 to 2027-04-16, 2 adults, 1 room, $1800",
                         ExtractionResult(origin="SFO", destinations_ambiguous=["Austin, TX"],
                                          outbound_date="2027-04-12", return_date="2027-04-16",
                                          adults=2, rooms=1, budgets=["1800"]))
    assert state.status == "awaiting_confirmation" and state.draft.destinations == ["AUS"]


def test_bundled_country_can_establish_a_qualified_city():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["YVR"]),
                            "SFO to Vancouver, Canada", TODAY)
    assert draft.destinations == ["YVR"] and draft.destinations_ambiguous == []


@pytest.mark.parametrize("phrase", ["$1,800 Canadian", "C$1,800", "CA$1,800", "1,800 CAD"])
def test_explicit_canadian_currency_beats_bare_dollar(phrase):
    result = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"], budget_currency="CAD")
    state = intake_state(f"SFO to SEA, April 12-16 2027, two adults, one room, {phrase}", result)
    assert state.status == "clarification_needed" and state.draft.budget_currency == "CAD"
    assert any("US dollars" in question for question in state.questions)


def test_conflicting_explicit_currencies_ask_and_a_later_us_budget_replaces_cad():
    initial = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                               return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"], budget_currency="CAD")
    service = IntakeService(ScriptedExtractor(initial, ExtractionResult(budgets=["1800"], budget_currency="CAD")))

    async def scenario():
        first = await service.start("SFO to SEA, 2027-04-12 to 2027-04-16, 2 adults, 1 room, C$1,800", TODAY)
        assert first.status == "clarification_needed"
        second = await service.reply(first.request_id, "Use US$1,800 instead")
        assert second.status == "awaiting_confirmation" and second.draft.budget_currency is None

    asyncio.run(scenario())
    conflict = intake_state("SFO to SEA, 2027-04-12 to 2027-04-16, 2 adults, 1 room, CAD 1800 or USD 1800?",
                            initial)
    assert conflict.status == "clarification_needed" and conflict.draft.budget_currency is None
    assert conflict.draft.budget_currency_conflict is True
    assert "CONFLICT" not in conflict.model_dump_json()
    assert any("two currencies" in question for question in conflict.questions)


@pytest.mark.parametrize("phrase,code", [
    ("$2,000 AUD", "AUD"), ("A$2,000", "AUD"), ("$2,000 Australian dollars", "AUD"),
    ("$2,000 NZD", "NZD"), ("NZ$2,000", "NZD"),
    ("$2,000 MXN", "MXN"), ("MX$2,000", "MXN"),
    ("$2,000 HKD", "HKD"), ("HK$2,000", "HKD"),
    ("$2,000 SGD", "SGD"), ("S$2,000", "SGD"),
    ("EUR 2000", "EUR"), ("GBP 2000", "GBP"),
])
def test_explicit_foreign_currency_blocks_confirmation(phrase, code):
    result = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["2000"],
                              budget_currency=code)
    state = intake_state(f"SFO to SEA, 2027-04-12 to 2027-04-16, 2 adults, 1 room, {phrase}", result)
    assert state.status == "clarification_needed" and state.draft.budget_currency == code
    assert any(code in question for question in state.questions)


def test_unstated_model_currency_does_not_override_a_dollar_budget():
    result = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["2000"],
                              budget_currency="EUR")
    state = intake_state("SFO to SEA, 2027-04-12 to 2027-04-16, 2 adults, 1 room, about $2,000", result)
    assert state.status == "awaiting_confirmation" and state.draft.budget_currency is None


def test_traveler_nationality_is_not_a_currency():
    result = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["2000"])
    state = intake_state("2 Canadian adults from SFO to SEA, 2027-04-12 to 2027-04-16, "
                         "one room, budget $2,000", result)
    assert state.status == "awaiting_confirmation" and state.draft.budget_currency is None


def test_foreign_currency_and_wrong_qualified_airport_make_no_provider_calls():
    result = ExtractionResult(origin="SFO", destinations=["PDX"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=2, rooms=1, budgets=["2000"],
                              budget_currency="AUD")
    api._intake = IntakeService(ScriptedExtractor(result))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    response = client.post("/conversations", json={"message": "SFO to Portland, Maine, 2027-04-12 to "
                                                          "2027-04-16, 2 adults, 1 room, $2,000 AUD"})
    assert response.status_code == 200 and response.json()["status"] == "clarification_needed"
    assert client.post(f"/conversations/{response.json()['request_id']}/confirm").status_code == 409
    assert runner.confirmed == [] and runner.drafts == []


@pytest.mark.parametrize("adults,children,ready", [(6, 0, True), (4, 2, True), (6, 1, False),
                                                   (5, 2, False), (7, 0, False)])
def test_party_limit_uses_total_travelers_and_blocks_search(adults, children, ready):
    result = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                              return_date="2027-04-16", adults=adults, children=children, rooms=1,
                              budgets=["1800"])
    api._intake = IntakeService(ScriptedExtractor(result))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    response = client.post("/conversations", json={"message": "Synthetic SFO to SEA trip"})
    assert response.status_code == 200
    state = response.json()
    assert state["status"] == ("awaiting_confirmation" if ready else "clarification_needed")
    if ready:
        assert client.post(f"/conversations/{state['request_id']}/confirm",
                           json={"draft_version": state["draft_version"]}).json()["status"] == "planning"
    else:
        assert "up to 6 travelers" in " ".join(state["questions"])
        assert "group-travel service" in " ".join(state["questions"])
        assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
        assert runner.confirmed == []


def test_typed_api_and_tool_query_reject_seven_before_search(monkeypatch):
    fields = request().model_dump(mode="json", exclude={"request_id", "confirmed_at"})
    fields["adults"] = 7
    with pytest.raises(ValidationError):
        TripDraft.model_validate(fields)
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    response = client.post("/requests", json=fields)
    assert response.status_code == 422 and "group-travel service" in response.json()["detail"]
    assert runner.drafts == [] and runner.confirmed == []
    revision = client.post("/plans/synthetic/revisions", json={"adults": 7})
    assert revision.status_code == 422 and "group-travel service" in revision.json()["detail"]
    tool_fields = QUERY.model_dump(mode="json") | {"adults": 7}
    with pytest.raises(ValidationError):
        ToolTripQuery.model_validate(tool_fields)
    monkeypatch.setattr(server, "live", lambda: pytest.fail("provider must not be called"))
    blocked = asyncio.run(server.search_trip_candidates(tool_fields))
    assert blocked["status"] == "error" and blocked["error_code"] == "PARTY_UNSUPPORTED"
    assert "group-travel service" in blocked["warnings"][0] and blocked["usage"]["provider_calls"] == 0


def test_negative_airport_name_narrows_an_existing_group():
    service = IntakeService(ScriptedExtractor(
        ExtractionResult(origin_ambiguous="Bay Area", destinations=["SEA"], outbound_date="2027-04-12",
                         return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]), ExtractionResult()))

    async def scenario():
        first = await service.start("Bay Area to Seattle, April 12 to 16 2027, two adults, one room, $1800", TODAY)
        assert first.status == "awaiting_confirmation" and first.draft.airport_groups["SFO"] == ["SFO", "SJC"]
        second = await service.reply(first.request_id, "Only SFO, not SJC")
        assert second.status == "awaiting_confirmation" and second.draft.origin == "SFO"
        assert second.draft.airport_groups == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("mapper,payload", [(serpapi.map_flights, FLIGHTS), (serpapi.map_hotels, HOTELS)])
def test_provider_echoed_currency_must_match_before_money(mapper, payload):
    response = {**payload, "search_parameters": {**payload["search_parameters"], "currency": "CAD"}}
    with pytest.raises(serpapi.CurrencyMismatch):
        mapper(response, QUERY, "2026-10-07T00:00:00+00:00")


def test_mismatched_provider_currency_returns_no_candidate_pool(monkeypatch):
    retriever = LiveRetriever(redis=None, guard=None, api_key="stub")

    async def cached(params, *_):
        payload = FLIGHTS if params["engine"] == "google_flights" else HOTELS
        return {"response": {**payload, "search_parameters": {**payload["search_parameters"], "currency": "CAD"}},
                "captured_at": "2026-10-07T00:00:00+00:00"}

    monkeypatch.setattr(retriever, "_search", cached)
    envelope = asyncio.run(retriever.retrieve(QUERY))
    assert envelope.status == "error" and envelope.payload is None
    assert envelope.error_code == "PROVIDER_CURRENCY_MISMATCH"
    assert envelope.usage.provider_calls == 0 and "different currency" in envelope.warnings[0]

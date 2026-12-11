"""Workflow checks for requirements the comparison cannot verify."""
import asyncio
from datetime import date

import pytest
from fastapi.testclient import TestClient

from services.common.contracts import ConfirmedTripRequest, TripDraft, UnsupportedItem, UnsupportedKind, blocks_search
from services.planner.app import api
from services.planner.app.explain import check_explanation
from services.planner.app.intake import ExtractionResult, confirmation_notes, post_extraction
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall
from services.planner.app.unsupported import ExtractedUnsupportedItem, LIMITS, limit_note
from services.planner.app.domain import build_plan
from tests.test_conversation_api import RecordingRunner
from tests.test_explain import plan
from tests.test_domain import request


TRIP = "Synthetic trip from SFO to SEA, May 12 to 16 2027, two adults, one room, $1,800."
BASE = dict(origin="SFO", destinations=["SEA"], outbound_date="2027-05-12",
            return_date="2027-05-16", adults=2, rooms=1, budgets=["1800"])


def scripted(kind: UnsupportedKind, strength: str):
    phrase = ("business class synthetic requirement" if kind == "premium_cabin" else
              "hotel only synthetic requirement" if kind == "flights_only_hotel_only" else
              "two origins synthetic requirement" if kind == "several_origins" else "synthetic requirement")
    async def extract(*, message, **_):
        items = [ExtractedUnsupportedItem(kind=kind, strength=strength, phrase=phrase)] if phrase in message else []
        return ExtractionCall(result=ExtractionResult(**(BASE if TRIP in message else {}), unsupported_items=items),
                              model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
    return extract


def request_with(kind: str) -> str:
    return TRIP + (" business class synthetic requirement" if kind == "premium_cabin" else
                   " hotel only synthetic requirement" if kind == "flights_only_hotel_only" else
                   " two origins synthetic requirement" if kind == "several_origins" else " synthetic requirement")


@pytest.mark.parametrize("kind", list(LIMITS))
def test_required_requirement_follows_material_boundary_without_provider_search(kind):
    api._intake = IntakeService(scripted(kind, "required"))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message": request_with(kind)}).json()
    item = state["draft"]["unsupported_items"][0]
    assert item["kind"] == kind and item["strength"] == "required" and not item["accepted"]
    material = blocks_search(UnsupportedItem.model_validate(item))
    assert state["status"] == ("clarification_needed" if material else "awaiting_confirmation")
    if material:
        assert LIMITS[kind][0] in " ".join(state["questions"])
        assert client.post(f"/conversations/{state['request_id']}/confirm").status_code == 409
    else:
        assert LIMITS[kind][0] in state["notes"]
    assert runner.drafts == runner.confirmed == []


@pytest.mark.parametrize("kind", list(LIMITS))
def test_preference_is_disclosed_on_confirmation_card(kind):
    api._intake = IntakeService(scripted(kind, "preferred"))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message": request_with(kind)}).json()
    assert state["status"] == "awaiting_confirmation"
    assert limit_note(UnsupportedItem(kind=kind, strength="preferred")) in state["notes"]
    assert runner.drafts == runner.confirmed == []


def test_acceptance_is_explicit_and_yes_but_keeps_the_requirement_open():
    async def scenario():
        service = IntakeService(scripted("specific_hotel", "required"))
        first = await service.start(TRIP + " synthetic requirement", today=date(2026, 10, 21))
        second = await service.reply(first.request_id, "Yes, but synthetic requirement", today=date(2026, 10, 21))
        assert second.status == "clarification_needed"
        assert not second.draft.unsupported_items[0].accepted
        third = await service.reply(first.request_id, "Yes", today=date(2026, 10, 21))
        assert third.status == "awaiting_confirmation"
        assert third.draft.unsupported_items[0].accepted
        assert limit_note(third.draft.unsupported_items[0]) in third.notes
        snapshot = await service.graph_for(first.request_id).aget_state({"configurable": {"thread_id": first.request_id}})
        assert "synthetic requirement" not in str(snapshot.values)
    asyncio.run(scenario())


@pytest.mark.parametrize("answer", ["Yes, economy is fine", "yes please", "Sure, go ahead",
                                    "Yeah that works", "not required"])
def test_natural_acceptance_resolves_only_a_pending_material_requirement(answer):
    kind = "premium_cabin"
    phrase = "Business class is required"
    async def extract(*, message, **_):
        items = [ExtractedUnsupportedItem(kind=kind, strength="required", phrase=phrase)] if phrase in message else []
        return ExtractionCall(result=ExtractionResult(**(BASE if TRIP in message else {}),
                                                      unsupported_items=items,
                                                      accepts_alternative=message == answer),
                              model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
    async def scenario():
        service = IntakeService(extract)
        first = await service.start(TRIP + " " + phrase, today=date(2026, 10, 21))
        assert first.status == "clarification_needed"
        second = await service.reply(first.request_id, answer, today=date(2026, 10, 21))
        assert second.status == "awaiting_confirmation"
        assert second.draft.unsupported_items[0].accepted
        assert LIMITS[kind][0] in second.notes
    asyncio.run(scenario())


def test_no_car_is_fine_does_not_turn_a_car_note_into_a_question():
    from services.common.contracts import DraftFields
    prior = DraftFields(unsupported_items=[UnsupportedItem(kind="rental_car", strength="required")])
    update = ExtractionResult(accepts_alternative=True, unsupported_items=[ExtractedUnsupportedItem(
        kind="rental_car", strength="unclear", phrase="No car is fine")])
    merged = post_extraction(prior, update, "No car is fine", date(2026, 10, 21))
    assert not blocks_search(merged.unsupported_items[0])
    assert LIMITS["rental_car"][0] in confirmation_notes(merged)


def test_model_acceptance_cannot_waive_new_required_item_or_absent_requirement():
    from services.common.contracts import DraftFields
    prior = DraftFields(unsupported_items=[UnsupportedItem(kind="premium_cabin", strength="required")])
    new = ExtractedUnsupportedItem(kind="premium_cabin", strength="required", phrase="business class required")
    blocked = post_extraction(prior, ExtractionResult(accepts_alternative=True, unsupported_items=[new]),
                              "yes, but business class required", date(2026, 10, 21))
    assert not blocked.unsupported_items[0].accepted
    empty = post_extraction(DraftFields(), ExtractionResult(accepts_alternative=True),
                            "yes please", date(2026, 10, 21))
    assert empty.unsupported_items == []


def test_round_limit_names_the_unsupported_boundary():
    from services.planner.app.intake import clarification_limit_message
    text = clarification_limit_message(["unsupported_premium_cabin"])
    assert "economy seats" in text and "trip details" not in text


def test_named_hotel_keeps_only_a_verified_property_name():
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(**BASE, unsupported_items=[ExtractedUnsupportedItem(
            kind="specific_hotel", strength="required", phrase="only the Conrad", name="Conrad")]),
            model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
    async def scenario():
        service = IntakeService(extract)
        state = await service.start(TRIP + " only the Conrad", today=date(2026, 10, 21))
        async for snapshot in service.graph_for(state.request_id).aget_state_history(
            {"configurable": {"thread_id": state.request_id}}
        ):
            assert "only the Conrad" not in str(snapshot.values)
        return state
    state = asyncio.run(scenario())
    assert state.draft.unsupported_items[0].name == "Conrad"
    assert "only the Conrad" not in str(state.draft.model_dump())
    from services.common.contracts import DraftFields
    invented = post_extraction(DraftFields(), ExtractionResult(**BASE, unsupported_items=[ExtractedUnsupportedItem(
        kind="specific_hotel", strength="required", phrase="only the Conrad", name="Wynn")]),
        TRIP + " only the Conrad", date(2026, 10, 21))
    assert invented.unsupported_items[0].name is None


def test_capability_question_preserves_draft_and_does_not_search():
    api._intake = IntakeService(scripted("specific_hotel", "preferred"))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={"message": TRIP}).json()
    second = client.post(f"/conversations/{first['request_id']}/messages",
                         json={"message": "Can you book it?"}).json()
    assert second["status"] == "awaiting_confirmation"
    assert second["draft_version"] == first["draft_version"]
    assert "can't book" in second["message"]
    assert runner.confirmed == []
    taxes = client.post(f"/conversations/{first['request_id']}/messages",
                        json={"message": "Are taxes included?"}).json()
    assert taxes["draft_version"] == first["draft_version"]
    assert "taxes and fees" in taxes["message"]


def test_app_questions_answer_before_open_questions_without_using_clarification_rounds():
    api._intake = IntakeService(scripted("specific_hotel", "preferred"))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={"message": "I would like a trip."}).json()
    for question in ("Can you book it?", "Are taxes included?", "Can you book it?"):
        state = client.post(f"/conversations/{first['request_id']}/messages", json={"message": question}).json()
        assert state["status"] == "clarification_needed"
        assert state["draft_version"] == first["draft_version"]
        assert state["message"].startswith("I ")
        assert state["questions"]
    assert runner.drafts == runner.confirmed == []


def test_booking_question_in_full_trip_still_extracts_the_trip():
    async def extract(*, message, **_):
        return ExtractionCall(result=ExtractionResult(**BASE), model="stub", prompt_version="test",
                              input_tokens=0, output_tokens=0, latency_ms=0)
    api._intake = IntakeService(extract)
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message":
        "Can you book a round trip from SFO to Seattle May 12-16 2027, 2 adults, one room, $1,800 total?"}).json()
    assert state["status"] == "awaiting_confirmation"
    assert state["draft"]["origin"] == "SFO" and state["draft"]["destinations"] == ["SEA"]
    assert state["message"].startswith("I can compare flight and hotel prices")
    assert runner.confirmed == []


def test_party_change_with_fee_question_changes_draft_and_answers_first():
    async def extract(*, message, **_):
        fields = BASE if TRIP in message else {"adults": 3} if "We're 3" in message else {}
        return ExtractionCall(result=ExtractionResult(**fields), model="stub", prompt_version="test",
                              input_tokens=0, output_tokens=0, latency_ms=0)
    service = IntakeService(extract)
    async def scenario():
        first = await service.start(TRIP, today=date(2026, 10, 21))
        question = await service.reply(first.request_id, "Are resort fees included?", today=date(2026, 10, 21))
        assert question.draft_version == first.draft_version
        snapshot = await service.graph_for(first.request_id).aget_state({"configurable": {"thread_id": first.request_id}})
        assert snapshot.values["rounds"] == 0
        changed = await service.reply(first.request_id, "We're 3 now, not 2. Are resort fees included?",
                                      today=date(2026, 10, 21))
        assert changed.draft.adults == 3 and changed.draft_version != first.draft_version
        assert changed.message.startswith("I show whether quoted taxes and fees")
    asyncio.run(scenario())


def test_flexible_window_echo_on_city_answer_keeps_nights():
    from services.common.contracts import DraftFields
    current = DraftFields(origin="ORD", destinations_ambiguous=["Japan"],
                          outbound_date=date(2027, 4, 1), return_date=date(2027, 4, 30),
                          flexible_dates=True, nights=14, adults=2, rooms=1, budgets=["8000"])
    update = ExtractionResult(destinations=["HND"], outbound_date="2027-04-01", return_date="2027-04-30")
    merged = post_extraction(current, update, "Tokyo Haneda", date(2026, 10, 21))
    assert merged.flexible_dates and merged.nights == 14
    assert merged.outbound_date == date(2027, 4, 1) and merged.return_date == date(2027, 4, 30)
    question = post_extraction(current, ExtractionResult(outbound_date="2027-04-01", return_date="2027-04-30"),
                               "May I book it?", date(2026, 10, 21))
    assert question.flexible_dates and question.nights == 14


def test_country_then_airport_uses_stated_two_week_length_when_model_omits_it():
    from services.common.contracts import DraftFields
    first = post_extraction(DraftFields(), ExtractionResult(origin="ORD", destinations=["JPN"],
        window_start="2027-04-01", window_end="2027-04-30", adults=2, rooms=1, budgets=["8000"]),
        "Two of us from Chicago to Japan in April 2027 for two weeks, budget $8,000, one room",
        date(2026, 10, 1))
    assert first.flexible_dates and first.nights == 14
    second = post_extraction(first, ExtractionResult(destinations_ambiguous=["Tokyo"]),
                             "Tokyo Haneda", date(2026, 10, 1))
    assert second.destinations == ["HND"] and second.destinations_ambiguous == []
    assert second.flexible_dates and second.nights == 14


@pytest.mark.parametrize("country,answer,airport", [
    ("Japan", "Tokyo", None),
    ("Japan", "Tokyo Haneda", "HND"),
    ("Japan", "Kansai", "KIX"),
    ("Japan", "Sapporo", "CTS"),
    ("Italy", "Milan", None),
])
def test_ambiguous_place_answer_names_an_airport_only_when_it_is_specific(country, answer, airport):
    async def extract(*, message, **_):
        fields = (dict(origin="SFO", destinations_ambiguous=[country], outbound_date="2027-05-12",
                       return_date="2027-05-16", adults=2, rooms=1, budgets=["1800"])
                  if country in message else {"destinations_ambiguous": [answer]})
        return ExtractionCall(result=ExtractionResult(**fields), model="stub", prompt_version="test",
                              input_tokens=0, output_tokens=0, latency_ms=0)
    async def scenario():
        service = IntakeService(extract)
        first = await service.start(f"Synthetic trip from SFO to {country}, May 12-16 2027, "
                                    "two adults, one room, $1,800", today=date(2026, 10, 21))
        assert first.status == "clarification_needed"
        second = await service.reply(first.request_id, answer, today=date(2026, 10, 21))
        if airport:
            assert second.status == "awaiting_confirmation"
            assert second.draft.destinations == [airport]
        else:
            assert second.status == "clarification_needed"
            assert second.draft.destinations == []
            assert second.draft.destinations_ambiguous
    asyncio.run(scenario())


def test_hotel_only_acceptance_is_not_reopened_by_a_model_echo_of_including_flights():
    phrase = "I only need a hotel, no flight"
    async def extract(*, message, **_):
        item_phrase = phrase if phrase in message else message
        return ExtractionCall(result=ExtractionResult(**(BASE if TRIP in message else {}),
            unsupported_items=[ExtractedUnsupportedItem(kind="flights_only_hotel_only", strength="required",
                                                       phrase=item_phrase)],
            accepts_alternative=message != TRIP + " " + phrase),
            model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
    async def scenario():
        service = IntakeService(extract)
        first = await service.start(TRIP + " " + phrase, today=date(2026, 10, 21))
        assert first.status == "clarification_needed"
        second = await service.reply(first.request_id, "Ok, include flights from SFO then",
                                     today=date(2026, 10, 21))
        assert second.status == "awaiting_confirmation"
        assert second.draft.unsupported_items[0].accepted
    asyncio.run(scenario())


def test_safety_question_gets_official_source_answer_without_an_assurance():
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(**BASE, unsupported_items=[ExtractedUnsupportedItem(
            kind="safety_visa_advisory", strength="required", phrase="Is it safe to travel there?")]),
            model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
    api._intake = IntakeService(extract)
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    state = client.post("/conversations", json={"message": TRIP + " Is it safe to travel there?"}).json()
    assert state["status"] == "awaiting_confirmation"
    assert state["message"].startswith("I can't verify safety")
    assert "official government sources" in state["notes"][0]
    assert runner.drafts == runner.confirmed == []
    confirmed = client.post(f"/conversations/{state['request_id']}/confirm",
                            json={"draft_version": state["draft_version"]})
    assert confirmed.json()["status"] == "planning"
    assert runner.confirmed == [state["request_id"]]


def test_stale_confirmation_is_refused_without_search():
    api._intake = IntakeService(scripted("specific_hotel", "preferred"))
    api._runner = runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    first = client.post("/conversations", json={"message": TRIP}).json()
    changed = client.post(f"/conversations/{first['request_id']}/messages",
                          json={"message": "synthetic requirement"}).json()
    assert changed["draft_version"] != first["draft_version"]
    response = client.post(f"/conversations/{first['request_id']}/confirm",
                           json={"draft_version": first["draft_version"]})
    assert response.status_code == 409
    assert "trip changed" in response.json()["detail"].lower()
    refreshed = client.get(f"/conversations/{first['request_id']}")
    assert refreshed.status_code == 200
    assert refreshed.json()["draft_version"] == changed["draft_version"]
    assert client.get("/conversations/missing").status_code == 404
    assert runner.drafts == runner.confirmed == []
    assert client.post(f"/conversations/{first['request_id']}/confirm",
                       json={"draft_version": changed["draft_version"]}).json()["status"] == "planning"


@pytest.mark.parametrize("text", ["This is a safe destination.", "No visa is required.",
                                   "The fare is refundable.", "Checked bags are included."])
def test_explanation_rejects_unverified_assurances(text):
    assert "unsupported safety" in " ".join(check_explanation(text, plan()))


def test_far_ahead_date_is_a_caveat_and_not_a_cutoff():
    from services.common.contracts import DraftFields
    from services.planner.app.intake import find_issues
    draft = DraftFields.model_validate({**BASE, "outbound_date": "2028-05-12", "return_date": "2028-05-16"})
    assert not find_issues(draft, date(2026, 10, 21))
    assert any("11 months" in note for note in confirmation_notes(draft, date(2026, 10, 21)))


def test_typed_request_rejects_unaccepted_requirement_and_result_repeats_disclosure():
    base = request()
    item = {"kind": "specific_hotel", "strength": "required"}
    draft = base.model_dump(mode="json", exclude={"request_id", "confirmed_at"})
    with pytest.raises(ValueError, match="unsupported requirements"):
        TripDraft.model_validate({**draft, "unsupported_items": [item]})
    accepted = ConfirmedTripRequest.model_validate({**base.model_dump(mode="json"),
                                                    "unsupported_items": [{**item, "accepted": True}]})
    old = plan()
    result = build_plan(accepted, "trace", "plan", old.alternatives, [])
    assert limit_note(accepted.unsupported_items[0]) in result.warnings


def test_nonstop_both_ways_also_keeps_the_nonstop_ranking_preference():
    from services.common.contracts import DraftFields
    draft = post_extraction(DraftFields(), ExtractionResult(**BASE, unsupported_items=[ExtractedUnsupportedItem(
        kind="nonstop_both_ways", strength="required", phrase="Nonstop both ways is required")]),
        TRIP + " Nonstop both ways is required", date(2026, 10, 21))
    assert draft.top_priority == "nonstop_flights"


@pytest.mark.parametrize("phrase,kind", [
    ("prefer nonstop", "premium_cabin"),
    ("highly rated hotel", "hotel_area_amenities"),
    ("no connections please", "other"),
    ("Which is better?", "other"),
    ("compare Honolulu, Maui, and Kona", "other"),
    ("$600 for flights and $800 for the hotel", "other"),
    ("hotel under $180 a night", "hotel_area_amenities"),
    ("hotel under $180 a night", "other"),
    ("from SFO to Seattle", "several_origins"),
    ("a highly rated hotel", "other"),
    ("flights about $400 each way", "other"),
    ("Manhattan", "other"),
    ("Tokyo Haneda", "other"),
    # "Flights and hotel together" is the supported comparison, not a flights-only request.
    ("hotel & flights combination", "flights_only_hotel_only"),
    ("SFO or SJC", "several_origins"),
])
def test_supported_or_already_handled_phrases_do_not_create_a_second_limit(phrase, kind):
    from services.common.contracts import DraftFields
    item = ExtractedUnsupportedItem(kind=kind, strength="required", phrase=phrase)
    message = TRIP + (" to Manhattan" if phrase == "Manhattan" else " " + phrase)
    draft = post_extraction(DraftFields(), ExtractionResult(**BASE, unsupported_items=[item]),
                            message, date(2026, 10, 21))
    assert draft.unsupported_items == []

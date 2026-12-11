import asyncio
from datetime import date

import pytest

from services.planner.app import intake_graph
from services.planner.app.intake import MAX_CLARIFICATION_ROUNDS, MAX_INTAKE_TURNS, ExtractionResult
from services.planner.app.intake_graph import ConversationClosed, IntakeService, UnknownConversation
from services.planner.app.model_port import ExtractionCall

TODAY = date(2026, 10, 1)


class ScriptedExtractor:
    """Returns prepared extractions in order and records the messages it saw."""

    def __init__(self, *results: ExtractionResult):
        self.results = list(results)
        self.messages: list[str] = []

    async def __call__(self, *, message, today, draft, config=None) -> ExtractionCall:
        self.messages.append(message)
        return ExtractionCall(result=self.results.pop(0), model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)


def run(coroutine):
    return asyncio.run(coroutine)


def test_clarifies_then_confirms_without_changing_settled_fields():
    extractor = ScriptedExtractor(
        ExtractionResult(origin="SFO", destinations=["SEA"], adults=2, rooms=1, budgets=["1800"]),
        ExtractionResult(outbound_date="2027-04-12", return_date="2027-04-16"),
    )
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("SFO to Seattle for two, one room, $1800", today=TODAY)
        assert first.status == "clarification_needed"
        assert first.questions == ["What departure and return date should I use?"]
        second = await service.reply(first.request_id, "April 12 to 16")
        assert second.status == "awaiting_confirmation" and second.notes
        assert second.draft.origin == "SFO" and second.draft.budgets == ["1800"]
        confirmed = await service.confirm(first.request_id)
        assert confirmed.status == "planning"
        with pytest.raises(ConversationClosed):
            await service.reply(first.request_id, "one more thing")

    run(scenario())
    assert extractor.messages == ["SFO to Seattle for two, one room, $1800", "April 12 to 16"]


def test_editing_at_confirmation_re_extracts_and_asks_again():
    extractor = ScriptedExtractor(
        ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                         return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"]),
        ExtractionResult(budgets=["2600"]),
    )
    service = IntakeService(extractor)

    async def scenario():
        first = await service.start("complete request", today=TODAY)
        assert first.status == "awaiting_confirmation"
        edited = await service.reply(first.request_id, "make the budget 2600")
        assert edited.status == "awaiting_confirmation" and edited.draft.budgets == ["2600"]

    run(scenario())


def test_failed_edit_extraction_retries_without_consuming_another_round():
    calls = 0

    async def extract(**_):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("temporary model failure")
        result = (ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12",
                                   return_date="2027-04-16", adults=2, rooms=1, budgets=["1800"])
                  if calls == 1 else ExtractionResult(budgets=["2600"]))
        return ExtractionCall(result=result, model="stub", prompt_version="test", input_tokens=1,
                              output_tokens=1, latency_ms=0)

    service = IntakeService(extract)

    async def scenario():
        first = await service.start("complete trip", today=TODAY)
        with pytest.raises(RuntimeError):
            await service.reply(first.request_id, "raise budget")
        history = [snapshot async for snapshot in service.graph.aget_state_history(
            {"configurable": {"thread_id": first.request_id}})]
        assert all("raise budget" not in repr(snapshot) for snapshot in history)
        retried = await service.reply(first.request_id, "raise budget to 2600")
        snapshot = await service.graph.aget_state({"configurable": {"thread_id": first.request_id}})
        assert retried.status == "awaiting_confirmation" and retried.draft.budgets == ["2600"]
        assert snapshot.values["turns"] == 1  # the retry did not count as another turn

    run(scenario())


def test_three_non_answers_stall_with_the_draft_kept_and_the_conversation_open():
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO"), *[ExtractionResult() for _ in range(MAX_CLARIFICATION_ROUNDS)])
    service = IntakeService(extractor)

    async def scenario():
        state = await service.start("from SFO", today=TODAY)
        for _ in range(MAX_CLARIFICATION_ROUNDS - 1):
            state = await service.reply(state.request_id, "not sure")
            assert state.status == "clarification_needed" and "gone back and forth" not in state.message
        state = await service.reply(state.request_id, "not sure")
        assert state.status == "clarification_needed" and state.draft.origin == "SFO"
        assert "gone back and forth" in state.message and "destination" in state.message
        assert "departure and return dates" in state.message and "number of adults and rooms" in state.message
        assert "quickest way" in state.message and "start a new request" not in state.message
        assert "_" not in state.message
        # Still open: an answer is taken, and progress resets the stall.
        extractor.results.append(ExtractionResult(destinations=["SEA"]))
        state = await service.reply(state.request_id, "Seattle")
        assert state.draft.destinations == ["SEA"] and "gone back and forth" not in state.message

    run(scenario())


def test_five_turns_that_each_settle_one_thing_reach_confirmation():
    extractor = ScriptedExtractor(
        ExtractionResult(origin="SFO"), ExtractionResult(destinations=["SEA"]),
        ExtractionResult(outbound_date="2027-04-12", return_date="2027-04-16"), ExtractionResult(adults=2),
        ExtractionResult(rooms=1), ExtractionResult(budgets=["1800"]))
    service = IntakeService(extractor)

    async def scenario():
        state = await service.start("from SFO", today=TODAY)
        for message in ("Seattle", "April 12 to 16", "two adults", "one room", "$1,800"):
            assert state.status == "clarification_needed" and "gone back and forth" not in state.message
            state = await service.reply(state.request_id, message)
        assert state.status == "awaiting_confirmation"

    run(scenario())


def test_the_hard_turn_cap_ends_kindly_and_keeps_the_draft():
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO"), *[ExtractionResult() for _ in range(MAX_INTAKE_TURNS)])
    service = IntakeService(extractor)

    async def scenario():
        state = await service.start("from SFO", today=TODAY)
        for _ in range(MAX_INTAKE_TURNS):
            state = await service.reply(state.request_id, "not sure")
        assert state.status == "failed" and state.draft.origin == "SFO"
        assert "limit of replies" in state.message and "destination" in state.message
        assert "kept" in state.message and "_" not in state.message
        with pytest.raises(ConversationClosed):
            await service.reply(state.request_id, "Seattle")

    run(scenario())


def test_the_model_call_cap_still_ends_the_request_kindly(monkeypatch):
    monkeypatch.setattr(intake_graph, "MAX_INTAKE_TURNS", 100)
    monkeypatch.setattr(intake_graph, "MAX_MODEL_CALLS_PER_REQUEST", 3)
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO"), *[ExtractionResult() for _ in range(4)])
    service = IntakeService(extractor)

    async def scenario():
        state = await service.start("from SFO", today=TODAY)
        state = await service.reply(state.request_id, "not sure")
        state = await service.reply(state.request_id, "not sure")
        assert state.status == "clarification_needed"
        state = await service.reply(state.request_id, "not sure")
        assert state.status == "failed" and state.draft.origin == "SFO"
        assert "limit of replies" in state.message and "destination" in state.message and "_" not in state.message

    run(scenario())
    assert len(extractor.messages) == 3


def test_confirm_requires_a_pending_confirmation_and_a_known_request():
    service = IntakeService(ScriptedExtractor(ExtractionResult()))

    async def scenario():
        state = await service.start("hello", today=TODAY)
        with pytest.raises(ConversationClosed):
            await service.confirm(state.request_id)
        with pytest.raises(UnknownConversation):
            await service.reply("missing", "hi")

    run(scenario())


def test_fallback_models_are_an_ordered_list_without_the_primary():
    from services.planner.app.model_port import ModelPort

    port = ModelPort("google_genai:a", fallback_model="google_genai:b, google_genai:a,google_genai:c")
    assert port.fallback_models == ["google_genai:b", "google_genai:c"]
    assert ModelPort("google_genai:a", fallback_model=None).fallback_models == []


def test_siliconflow_models_use_the_openai_compatible_endpoint(monkeypatch):
    from services.planner.app import model_port

    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    port = model_port.ModelPort("siliconflow:deepseek-ai/DeepSeek-V3", fallback_model=None)
    chat = port._chat_model(port.model)
    assert type(chat).__name__ == "ChatOpenAI" and chat.model_name == "deepseek-ai/DeepSeek-V3"
    assert str(chat.openai_api_base).startswith("https://api.siliconflow")
    assert port._answered_by(type("Raw", (), {"response_metadata": {"model_name": "deepseek-ai/DeepSeek-V3"}})()) \
        == "siliconflow:deepseek-ai/DeepSeek-V3"


def test_a_chain_skips_models_whose_provider_key_is_missing(monkeypatch):
    from services.planner.app import model_port
    from services.planner.app.model_port import ModelPort

    monkeypatch.setattr(model_port, "load_env", lambda: None)  # keep the developer's .env out of the test
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    port = ModelPort("openai:gpt-5.4-mini",
                     fallback_model="siliconflow:deepseek-ai/DeepSeek-V4-Flash,google_genai:gemini-3.5-flash-lite")
    assert port.model == "siliconflow:deepseek-ai/DeepSeek-V4-Flash"
    assert port.fallback_models == ["google_genai:gemini-3.5-flash-lite"]


def test_a_dated_snapshot_name_maps_to_the_configured_model_for_pricing():
    from services.planner.app.model_port import ModelPort

    port = ModelPort("openai:gpt-5.4-mini", fallback_model=None)
    raw = type("Raw", (), {"response_metadata": {"model_name": "gpt-5.4-mini-2026-03-17"}})()
    assert port._answered_by(raw) == "openai:gpt-5.4-mini"


def test_conversations_spread_across_checkpointer_shards_and_each_stays_on_its_own():
    """One LangGraph Postgres saver serializes every call; shards let conversations run in parallel."""
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver

    from services.planner.app.intake import ExtractionResult
    from services.planner.app.intake_graph import IntakeService
    from services.planner.app.model_port import ExtractionCall

    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(origin="SFO"), model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)

    savers = [InMemorySaver() for _ in range(4)]
    service = IntakeService(extract, checkpointers=savers)

    async def scenario():
        started = [await service.start("SFO") for _ in range(12)]
        for state in started:  # each conversation reopens from the shard that holds it
            assert (await service.state(state.request_id)).draft.origin == "SFO"
            assert service.graph_for(state.request_id) is service.graph_for(state.request_id)
        return {id(service.graph_for(state.request_id)) for state in started}

    assert len(asyncio.run(scenario())) > 1  # twelve conversations do not all queue on one saver
    assert sum(bool(saver.storage) for saver in savers) > 1

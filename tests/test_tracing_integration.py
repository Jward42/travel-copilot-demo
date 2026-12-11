"""Langfuse and eval-tool wiring: prompt labels, a non-blocking prompt fetch, eval tracing, and the judge."""
import asyncio
import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from services.planner.app import model_port, observability


def test_the_prompt_label_comes_from_the_environment(monkeypatch):
    asked = []

    class Client:
        def get_prompt(self, name, **kwargs):
            asked.append(kwargs["label"])
            return SimpleNamespace(is_fallback=False, version=4, get_langchain_prompt=lambda: [("system", "x")])

    monkeypatch.setattr(observability, "langfuse_client", lambda: Client())
    assert observability.managed_prompt("plan-explanation", [], "local")[2] == "plan-explanation@langfuse-v4"
    monkeypatch.setenv("LANGFUSE_PROMPT_LABEL", "candidate")
    observability.managed_prompt("plan-explanation", [], "local")
    assert asked == ["production", "candidate"]


def test_a_slow_prompt_fetch_does_not_block_other_requests(monkeypatch):
    def slow_fetch(name, fallback, local_version):
        time.sleep(0.3)  # A Langfuse fetch waiting on its timeout.
        return [("system", "x")], None, f"{name}@{local_version}"

    monkeypatch.setattr(model_port, "managed_prompt", slow_fetch)

    async def scenario():
        ticks = 0

        async def other_request():
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.02)
                ticks += 1

        fetched, _ = await asyncio.gather(model_port.ModelPort._prompt("trip-extraction", [], "local-1"),
                                          other_request())
        return fetched, ticks

    fetched, ticks = asyncio.run(scenario())
    assert ticks == 5 and fetched[2] == "trip-extraction@local-1" and fetched[3] >= 300


def test_eval_tracing_is_off_without_langfuse(monkeypatch):
    monkeypatch.setattr(observability, "langfuse_client", lambda: None)
    assert observability.eval_config("trip-extraction-seed") is None


def test_any_configured_chat_model_can_judge(monkeypatch):
    pytest.importorskip("deepeval")  # The judge is optional (`uv sync --group eval`); CI installs without it.
    from scripts import run_explanation_eval

    class Verdict(BaseModel):
        score: int

    class Chat:
        def invoke(self, prompt):
            return SimpleNamespace(content=f"echo {prompt}")

        def with_structured_output(self, schema):
            return SimpleNamespace(invoke=lambda prompt: schema(score=7))

    monkeypatch.setattr(model_port.ModelPort, "_chat_model", lambda self, model: Chat())
    judge = run_explanation_eval.judge_llm("openai:gpt-5.4-mini")
    assert judge.get_model_name() == "openai:gpt-5.4-mini"
    assert judge.generate("hello") == "echo hello"
    assert judge.generate("hello", schema=Verdict) == Verdict(score=7)


def test_anonymous_langgraph_steps_are_named_after_their_node(monkeypatch):
    from langfuse.langchain import CallbackHandler

    seen = []
    monkeypatch.setattr(CallbackHandler, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(CallbackHandler, "on_chain_start",
                        lambda self, serialized, inputs, **kwargs: seen.append(kwargs.get("name")))
    handler = observability.callback_handler()
    handler.on_chain_start(None, {}, run_id="r", metadata={"langgraph_node": "confirm"}, tags=["seq:step:3"])
    handler.on_chain_start(None, {}, run_id="s", name="extract", metadata={"langgraph_node": "extract"})
    assert seen == ["confirm · internal step", "extract"]


def test_eval_runs_use_exactly_one_item_per_case():
    def item(case_id, created, status="ACTIVE"):
        return SimpleNamespace(id=f"seed-{case_id}", input={"id": case_id}, status=status, created_at=created)

    newer_a = item("a", 2)
    dataset = SimpleNamespace(items=[item("a", 1), newer_a, item("b", 1), item("c", 1, "ARCHIVED")])
    client = SimpleNamespace(get_dataset=lambda name: dataset)
    chosen = observability.eval_items(client, "seed", ["a", "b"])
    assert [i.id for i in chosen] == ["seed-a", "seed-b"] and chosen[0] is newer_a  # one version per case
    try:
        observability.eval_items(client, "seed", ["a", "c"])  # an archived case is not silently skipped
    except RuntimeError as exc:
        assert "expected 2" in str(exc)
    else:
        raise AssertionError("a missing case item must stop the run")


def test_startup_builds_every_chain_model_client(monkeypatch):
    built = []
    monkeypatch.setattr(model_port.ModelPort, "_structured",
                        lambda self, model, schema=None: built.append((model, getattr(schema, "__name__", None))))
    port = model_port.ModelPort("openai:a", fallback_model="openai:b")
    assert port.warm_models() == ["openai:a", "openai:b"]
    assert built == [("openai:a", None), ("openai:a", "SuggestionResult"), ("openai:b", None), ("openai:b", "SuggestionResult")]


def test_exporting_traces_never_blocks_other_requests(monkeypatch):
    """The load test found inline flushes serializing the instance; two turns must overlap their exports."""
    from services.planner.app.intake import ExtractionResult
    from services.planner.app.intake_graph import IntakeService
    from services.planner.app.model_port import ExtractionCall

    monkeypatch.setattr(observability, "flush", lambda: time.sleep(0.5))  # a slow, blocking export

    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(origin="SFO"), model="stub", prompt_version="test",
                              input_tokens=1, output_tokens=1, latency_ms=0)

    async def scenario():
        service = IntakeService(extract)
        started = time.monotonic()
        await asyncio.gather(service.start("SFO"), service.start("SFO"), service.start("SFO"))
        return time.monotonic() - started

    # Overlapping exports finish in about 0.5 s; serialized ones need at least 1.5 s. The wide gap
    # keeps the test steady on a slow CI runner.
    assert asyncio.run(scenario()) < 1.2


def test_claude_models_send_no_temperature_and_use_json_schema(monkeypatch):
    import langchain.chat_models as chat_models

    built = {}

    class Fake:
        def with_structured_output(self, schema, include_raw=False, **options):
            built["structured"] = options
            return self

    def init_chat_model(model, **options):
        built["options"] = options
        return Fake()

    monkeypatch.setattr(chat_models, "init_chat_model", init_chat_model)
    port = model_port.ModelPort("anthropic:claude-haiku-5-5", fallback_model=None)
    port._structured("anthropic:claude-haiku-5-5")
    assert "temperature" not in built["options"]  # Claude 5.5 rejects it with HTTP 400
    assert built["structured"] == {"method": "function_calling"}  # JSON schema timed out on Haiku
    model_port.ModelPort("anthropic:claude-sonnet-5-5", fallback_model=None)._structured("anthropic:claude-sonnet-5-5")
    assert built["structured"] == {"method": "json_schema"}  # Sonnet 5.5 has no forced tool calling

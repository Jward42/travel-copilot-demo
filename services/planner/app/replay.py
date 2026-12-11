"""Replay mode: recorded model answers, replayed through the real LangChain and LangGraph path.

The public demo must cost nothing and must not depend on a model provider being up. In Replay only
the model's network call is replaced: `ReplayChatModel` is a LangChain chat model that returns a
recorded answer after the recorded latency. Prompt templates, structured-output parsing, both
graphs, checkpoints, validation, totals, ranking, and the explanation check all run for real.

A recording (`replay/<scenario>.json`, written by `scripts/record_replay.py`) holds the model answers
for one scripted conversation. Two scenarios carry a deliberate fault, labeled in the UI: a first
explanation with a wrong amount, and a first provider call that fails.
"""
import asyncio
import json
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from services.common.contracts import DraftFields
from services.planner.app.model_port import ModelPort, ModelUnavailable
from services.planner.app.trace import tracer

REPLAY_DIR = Path("replay")
REPLAY_MODEL = "replay:recorded"
# Sample trips are in May 2027; a fixed "today" keeps them in the future however long the demo stays up.
REPLAY_NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
MAX_REPLAYED_LATENCY_MS = 4000
NOT_RECORDED = ("Replay mode runs the recorded examples only. Pick one of the examples, or enter the "
                "access code to use live models and live prices.")


class NotRecorded(ModelUnavailable):
    """Replay has no recorded answer for this input."""


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


class ReplayLibrary:
    """Every recording, and which recording a conversation follows."""

    def __init__(self, directory: Path = REPLAY_DIR, redis=None):
        self.scenarios = {raw["id"]: raw for raw in
                          (json.loads(path.read_text()) for path in sorted(directory.glob("*.json")))}
        self.redis = redis
        self.bound: dict[str, str] = {}
        self.tool_calls: dict[str, int] = {}

    def catalog(self) -> list[dict[str, Any]]:
        return [{key: raw.get(key) for key in ("id", "category", "label", "description", "turns", "scripted_failure")}
                for raw in sorted(self.scenarios.values(), key=lambda raw: raw.get("order", 0))]

    async def bind(self, request_id: str, message: str) -> None:
        """A conversation follows the recording whose first turn it opens with."""
        if await self.scenario_of(request_id) is not None:
            return
        for raw in self.scenarios.values():
            if normalize(raw["turns"][0]) == normalize(message):
                self.bound[request_id] = raw["id"]
                if self.redis is not None:  # another instance may serve the next turn
                    try:
                        await self.redis.set(f"replay:{request_id}", raw["id"], ex=24 * 3600)
                    except Exception:
                        pass
                return

    async def scenario_of(self, request_id: str) -> dict[str, Any] | None:
        name = self.bound.get(request_id)
        if name is None and self.redis is not None:
            try:
                stored = await self.redis.get(f"replay:{request_id}")
                name = stored.decode() if stored else None
            except Exception:
                name = None
        return self.scenarios.get(name) if name else None

    async def answer(self, request_id: str, purpose: str, key: str) -> dict[str, Any]:
        scenario = await self.scenario_of(request_id)
        entry = ((scenario or {}).get("calls", {}).get(purpose) or {}).get(normalize(key))
        if entry is None:
            raise NotRecorded(NOT_RECORDED)
        return entry

    async def tool_fault(self, request_id: str) -> bool:
        """True while this conversation's recording still has a scripted provider failure to play."""
        scenario = await self.scenario_of(request_id)
        planned = (scenario or {}).get("tool_faults", 0)
        seen = self.tool_calls.get(request_id, 0)
        self.tool_calls[request_id] = seen + 1
        return seen < planned


_answer: ContextVar[tuple[dict[str, Any], str | None] | None] = ContextVar("replay_answer", default=None)


class ReplayChatModel(BaseChatModel):
    """A chat model whose answer is the recorded one set for the current call."""

    speed: float = 1.0

    @property
    def _llm_type(self) -> str:
        return "replay"

    def bind_tools(self, tools, **kwargs):
        return self  # the recorded answer already is the structured tool call

    def _message(self) -> tuple[AIMessage, float]:
        current = _answer.get()
        if current is None:
            raise NotRecorded(NOT_RECORDED)
        entry, schema = current
        usage = {"input_tokens": entry.get("input_tokens") or 0, "output_tokens": entry.get("output_tokens") or 0}
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        message = AIMessage(
            content=entry.get("text", ""),
            tool_calls=[{"name": schema, "args": entry["output"], "id": "replay-1"}] if schema else [],
            usage_metadata=usage, response_metadata={"model_name": f"recorded {entry.get('model', 'model')}"})
        return message, min(entry.get("latency_ms", 0), MAX_REPLAYED_LATENCY_MS) * self.speed / 1000

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._message()[0])])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message, delay = self._message()
        await asyncio.sleep(delay)
        return ChatResult(generations=[ChatGeneration(message=message)])


class ReplayModelPort(ModelPort):
    """ModelPort with the recorded chat model: same prompts, same chains, same parsing."""

    def __init__(self, library: ReplayLibrary, speed: float | None = None):
        super().__init__(model=REPLAY_MODEL, fallback_model=None, max_retries=0)
        self.library = library
        self.chat = ReplayChatModel(speed=float(os.environ.get("REPLAY_SPEED", "0.7")) if speed is None else speed)

    def _chat_model(self, model: str):
        return self.chat

    def _structured(self, model: str, schema=None):
        from services.planner.app.intake import ExtractionResult

        return self.chat.with_structured_output(schema or ExtractionResult, include_raw=True)

    @staticmethod
    async def _prompt(name: str, fallback: list[dict[str, str]], local_version: str):
        return fallback, None, f"{name}@{local_version}", 0  # bundled prompts: no prompt service in Replay

    async def _with(self, purpose: str, key: str, schema: str | None, call):
        entry = await self.library.answer(tracer().request_id, purpose, key)
        token = _answer.set((entry, schema))
        try:
            return await call()
        finally:
            _answer.reset(token)

    async def extract(self, *, message: str, today, draft: DraftFields, config: dict[str, Any] | None = None):
        await self.library.bind(tracer().request_id, message)
        return await self._with("extract", message, "ExtractionResult",
                                lambda: ModelPort.extract(self, message=message, today=today, draft=draft, config=config))

    async def suggest(self, *, draft: DraftFields, config: dict[str, Any] | None = None):
        return await self._with("suggest", "ideas", "SuggestionResult",
                                lambda: ModelPort.suggest(self, draft=draft, config=config))

    async def clarify(self, *, message: str, config: dict[str, Any] | None = None, **fields):
        return await self._with("clarify", message, None,
                                lambda: ModelPort.clarify(self, message=message, config=config, **fields))

    async def explain(self, *, facts: dict, violations: list[str], config: dict[str, Any] | None = None):
        return await self._with("explain", "rewrite" if violations else "first", None,
                                lambda: ModelPort.explain(self, facts=facts, violations=violations, config=config))


class ModeRouter:
    """Sends each model call to the recorded port or the live port, by the mode of the request being handled."""

    def __init__(self, replay: ReplayModelPort, live: ModelPort | None):
        self.replay, self.live = replay, live

    def _port(self) -> ModelPort:
        return self.live if tracer().mode == "live" and self.live is not None else self.replay

    async def extract(self, **fields):
        return await self._port().extract(**fields)

    async def suggest(self, **fields):
        return await self._port().suggest(**fields)

    async def clarify(self, **fields):
        return await self._port().clarify(**fields)

    async def explain(self, **fields):
        return await self._port().explain(**fields)


def replay_clock(real=lambda: datetime.now(timezone.utc)):
    """Recorded conversations run on a fixed date; live ones on today's."""
    return lambda: REPLAY_NOW if tracer().mode == "replay" else real()


def replay_tool(library: ReplayLibrary, tool):
    """The tool call, with a recording's scripted provider failure played first."""
    async def call(query):
        if tracer().mode == "replay" and await library.tool_fault(query.request_id):
            raise ConnectionError("scripted provider failure (replay scenario)")
        return await tool(query)
    return call

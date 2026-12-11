"""Intake workflow: extract → merge/validate → clarify or confirm, with human interrupts.

The model runs only inside `extract`. Every routing decision, the round limit, and
the per-request model-call limit are code. A confirmed draft is handed to the
existing planning graph by the API layer.
"""
import hashlib
import time
import zlib
from contextvars import ContextVar
from dataclasses import asdict
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable, TypedDict
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from services.common.contracts import ConversationState, DestinationSuggestion, DraftFields, blocks_search
from services.common.traveler_time import DEFAULT_TIMEZONE, traveler_today
from services.common.logging import event
from services.planner.app.intake import (
    MAX_CLARIFICATION_ROUNDS, MAX_INTAKE_TURNS, asks_for_ideas, clarification_limit_message, confirmation_notes,
    find_issues, apply_airport_groups, fixture_destinations, post_extraction, resolve_suggestions, stalled_message,
)
from services.planner.app.clarify import Clarifier, friendly_reply
from services.planner.app.model_port import ExtractionCall, SuggestionCall
from services.planner.app import observability
from services.planner.app.observability import flush_async, tracing_config
from services.planner.app.trace import issue_checks, tokens_of, tracer
from services.planner.app.unsupported import LIMITS, capability_answer

# The spend guard for one request: above the hard turn cap, so a conversation that makes progress on every
# turn is ended by neither; a model-call failure retried by the traveler also counts here.
MAX_MODEL_CALLS_PER_REQUEST = 10
# The model-phrased reply for this turn. It can paraphrase the traveler's words, so it lives only in
# the turn that wrote it and is never checkpointed; a later read shows the code-written questions.
TURN_REPLY: ContextVar[dict | None] = ContextVar("turn_reply", default=None)
Extractor = Callable[..., Awaitable[ExtractionCall]]
Suggester = Callable[..., Awaitable[SuggestionCall]]


class IntakeState(TypedDict, total=False):
    request_id: str
    today: str
    timezone_name: str
    draft: dict[str, Any]
    questions: list[str]
    unresolved: list[str]
    rounds: int  # consecutive clarification turns that settled nothing; reset by progress
    turns: int  # clarification turns in all, against runaway loops
    model_calls: int
    status: str
    wants_suggestions: bool
    suggestions: list[dict[str, Any]]
    reply_for: list[str]  # the issue codes that reply covers
    app_answer: str | None
    draft_revision: int


def unmet_records(before: DraftFields, after: DraftFields, stage: str) -> list[dict[str, Any]]:
    """Structured records for items this turn added or accepted; a repeated item is not recorded again."""
    seen = {item.kind: item for item in before.unsupported_items}
    records = []
    for item in after.unsupported_items:
        earlier = seen.get(item.kind)
        if earlier is None or (item.accepted and not earlier.accepted):
            records.append({"kind": item.kind, "strength": item.strength,
                            "stage": "accepted" if earlier is not None else stage,
                            "blocked": blocks_search(item) if earlier is None else blocks_search(earlier),
                            "accepted": item.accepted})
    return records


class TurnContext(TypedDict):
    message: str | None
    today: str
    timezone_name: str
    locale: str | None


def build_intake_graph(extract: Extractor, suggest: Suggester | None = None, checkpointer=None,
                       clarify: Clarifier | None = None):
    async def extract_node(state: IntakeState, config: RunnableConfig, runtime: Runtime[TurnContext]) -> IntakeState:
        calls = state.get("model_calls", 0)
        if calls >= MAX_MODEL_CALLS_PER_REQUEST:
            return {"status": "failed"}  # the open questions stay named in the closing message
        message = runtime.context["message"]
        if message is None:
            raise ValueError("A message is needed to update the trip.")
        today = date.fromisoformat(runtime.context["today"])
        draft = DraftFields.model_validate(state.get("draft") or {})
        trace = tracer()
        async with trace.step("extract", "extract_request", "llm", "Turn the request into typed fields",
                              {"message": message}) as step:
            call = await extract(message=message, today=today,
                                 draft=draft, config=config)
            step.tokens = tokens_of(call)
            step.output = {"model": call.model, "prompt_version": call.prompt_version,
                           "proposed_fields": call.result.model_dump(mode="json", exclude_defaults=True)}
        event("planner", "model_call", state["request_id"], config.get("metadata", {}).get("trace_id", ""),
              purpose="extract", model=call.model, prompt_version=call.prompt_version,
              input_tokens=call.input_tokens, output_tokens=call.output_tokens,
              latency_ms=call.latency_ms, reserve_ms=getattr(call, "reserve_ms", 0),
              prompt_ms=getattr(call, "prompt_ms", 0), outcome="ok")
        async with trace.step("validate", "validate_fields", "code",
                              "Resolve airports, dates, party, and budget in code") as step:
            merged = post_extraction(draft, call.result, message, today, runtime.context["locale"])
            wants = (asks_for_ideas(message, call.result) or state.get("wants_suggestions", False)) \
                and not merged.destinations and not merged.destinations_ambiguous
            issues = [] if wants else find_issues(apply_airport_groups(merged), today)
            issue_checks(step, issues)
            step.output = {"draft": merged.model_dump(mode="json", exclude_defaults=True),
                           "open_questions": [issue.code for issue in issues]}
        if issues and clarify is not None and not any(issue.group == "unsupported" for issue in issues):
            async with trace.step("clarify", "write_question", "llm", "Phrase the open questions for the agent") as step:
                reply, outcome = await friendly_reply(clarify, message, merged, issues, config)
                step.check("reply_asks_every_question_and_adds_no_facts", outcome == "ok", outcome)
                step.output = {"used": "model reply" if reply else "code-written questions"}
        else:
            reply, outcome = await friendly_reply(clarify, message, merged, issues, config)
        sink = TURN_REPLY.get()
        if sink is not None:
            sink.update(reply=reply, reply_for=[issue.code for issue in issues])
        codes = [issue.code for issue in issues]
        if issues and clarify is not None:
            event("planner", "clarify_reply", state["request_id"], config.get("metadata", {}).get("trace_id", ""),
                  outcome=outcome, issues=codes)
            await observability.record_clarify_outcome(config, outcome, codes)
        records = unmet_records(draft, merged, "first_message" if state.get("status") is None else "follow_up")
        if records:
            await observability.record_unmet_requests(config, records)
        # A turn makes progress when it changes the draft and the open questions. Only turns without
        # progress count toward the stalled message; a capability question that changed nothing is free.
        counted = state.get("status") in ("clarifying", "editing") and (merged != draft or not capability_answer(message))
        progress = not codes or (merged != draft and codes != state.get("unresolved", []))
        return {"draft": merged.model_dump(mode="json"), "wants_suggestions": wants,
                "draft_revision": state.get("draft_revision", 0) + (merged != draft),
                "rounds": 0 if progress else state.get("rounds", 0) + counted,
                "turns": state.get("turns", 0) + counted,
                "suggestions": [], "model_calls": calls + 1, "today": today.isoformat(),
                "timezone_name": runtime.context["timezone_name"],
                "reply_for": [issue.code for issue in issues] if reply else [],
                "app_answer": capability_answer(message)}

    def validate_node(state: IntakeState) -> IntakeState:
        # A chosen suggestion can be a curated multi-airport place; it becomes a group here.
        draft = apply_airport_groups(DraftFields.model_validate(state["draft"]))
        issues = find_issues(draft, date.fromisoformat(state["today"]))
        codes = [issue.code for issue in issues]
        return {"draft": draft.model_dump(mode="json"), "questions": [issue.question for issue in issues],
                "unresolved": [asdict(issue)["code"] for issue in issues]}

    def route_after_validate(state: IntakeState) -> str:
        if state.get("status") == "failed":
            return END
        if state.get("wants_suggestions") and suggest is not None and not any(
                code not in ("destination_missing", "budget_missing") for code in state["unresolved"]):
            return "suggest"
        if not state["questions"]:
            return "confirm"
        return "clarify" if state.get("turns", 0) < MAX_INTAKE_TURNS else "round_limit"

    async def suggest_node(state: IntakeState, config: RunnableConfig) -> IntakeState:
        calls = state.get("model_calls", 0)
        if calls >= MAX_MODEL_CALLS_PER_REQUEST:
            return {"status": "failed"}
        draft = DraftFields.model_validate(state["draft"])
        call = await suggest(draft=draft, config=config)
        event("planner", "model_call", state["request_id"], config.get("metadata", {}).get("trace_id", ""),
              purpose="suggest", model=call.model, prompt_version=call.prompt_version,
              input_tokens=call.input_tokens, output_tokens=call.output_tokens,
              latency_ms=call.latency_ms, reserve_ms=getattr(call, "reserve_ms", 0),
              prompt_ms=getattr(call, "prompt_ms", 0), outcome="ok")
        suggestions = resolve_suggestions(call.result, draft.origin, fixture_destinations(draft))
        return {"suggestions": [item.model_dump() for item in suggestions], "model_calls": calls + 1}

    def route_after_suggest(state: IntakeState) -> str:
        if state.get("status") == "failed":
            return END
        if state["suggestions"]:
            return "select"
        return "clarify" if state.get("turns", 0) < MAX_INTAKE_TURNS else "round_limit"

    def select_node(state: IntakeState) -> IntakeState:
        decision = interrupt({"kind": "suggestion"})
        if decision.get("action") == "edit":
            return {"turns": state.get("turns", 0) + 1,
                    "status": "editing", "wants_suggestions": False, "suggestions": []}
        offered = {item["key"]: DestinationSuggestion.model_validate(item) for item in state["suggestions"]}
        keys = decision["keys"]
        # The API validates against the same checkpoint before resuming; this also
        # protects direct graph callers from selecting an unseen destination.
        if len(keys) not in (1, 2) or len(set(keys)) != len(keys) or any(key not in offered for key in keys):
            raise InvalidSelection("Choose one or two different destinations from the suggestions.")
        draft = DraftFields.model_validate(state["draft"])
        selected = [offered[key] for key in keys]
        draft = draft.model_copy(update={
            "destinations": [item.airport_code for item in selected if item.airport_code],
            "destinations_ambiguous": [item.place for item in selected if item.airport_code is None],
        })
        return {"draft": draft.model_dump(mode="json"), "wants_suggestions": False,
                "draft_revision": state.get("draft_revision", 0) + 1,
                "suggestions": [], "status": "selected"}

    def clarify_node(state: IntakeState, runtime: Runtime[TurnContext]) -> IntakeState:
        interrupt({"kind": "clarification"})
        return {"status": "clarifying"}

    def confirm_node(state: IntakeState, runtime: Runtime[TurnContext]) -> IntakeState:
        decision = interrupt({"kind": "confirmation"})
        if decision.get("action") == "confirm":
            today = date.fromisoformat(runtime.context["today"])
            if find_issues(DraftFields.model_validate(state["draft"]), today):
                return {"today": today.isoformat(), "status": "reviewing", "reply_for": []}
            return {"status": "confirmed"}
        return {"status": "editing"}

    def round_limit_node(state: IntakeState) -> IntakeState:
        return {"status": "failed"}

    builder = StateGraph(IntakeState, context_schema=TurnContext)
    builder.add_node("extract", extract_node)
    builder.add_node("validate", validate_node)
    builder.add_node("suggest", suggest_node)
    builder.add_node("select", select_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("confirm", confirm_node)
    builder.add_node("round_limit", round_limit_node)
    builder.add_edge(START, "extract")
    builder.add_edge("extract", "validate")
    builder.add_conditional_edges("validate", route_after_validate, ["suggest", "clarify", "confirm", "round_limit", END])
    builder.add_conditional_edges("suggest", route_after_suggest, ["select", "clarify", "round_limit", END])
    builder.add_conditional_edges("select", lambda state: "extract" if state["status"] == "editing" else "validate",
                                  ["extract", "validate"])
    builder.add_edge("clarify", "extract")
    builder.add_conditional_edges("confirm", lambda state: END if state["status"] == "confirmed" else
                                  "validate" if state["status"] == "reviewing" else "extract",
                                  ["extract", "validate", END])
    builder.add_edge("round_limit", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


class UnknownConversation(LookupError):
    pass


class ConversationClosed(RuntimeError):
    pass


class InvalidSelection(ValueError):
    pass


class IntakeService:
    def __init__(self, extract: Extractor | None = None, checkpointer=None, suggest: Suggester | None = None,
                 checkpointers: list | None = None, clarify: Clarifier | None = None,
                 clock: Callable[[], datetime] | None = None):
        """`checkpointers` shards conversations across several checkpointers that share one pool.

        LangGraph's AsyncPostgresSaver serializes every database call behind one asyncio lock, so a
        single saver made each instance handle one checkpoint operation at a time (load test,
        docs/validation/load-test.md). Each conversation always maps to the same shard.
        """
        if extract is None:
            from services.planner.app.model_port import ModelPort

            model = ModelPort()
            extract, suggest, clarify = model.extract, model.suggest, model.clarify
        self.graphs = [build_intake_graph(extract, suggest, item, clarify) for item in (checkpointers or [checkpointer])]
        self.graph = self.graphs[0]
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def graph_for(self, request_id: str):
        return self.graphs[zlib.crc32(request_id.encode()) % len(self.graphs)]

    async def _run(self, request_id: str, graph_input: Any, tag: str, message: str | None = None,
                   timezone_name: str | None = None, today: date | None = None,
                   locale: str | None = None) -> ConversationState:
        trace_id = str(uuid4())
        config = {**tracing_config(request_id, trace_id, tag), "configurable": {"thread_id": request_id}}
        started = time.perf_counter()
        graph_done = flush_done = started
        sink: dict = {}
        token = TURN_REPLY.set(sink)
        trace = tracer()
        if tag in ("reply", "retry", "replace_suggestion", "select"):
            await trace.emit("clarify", "answer_received", "human", "ok", "The agent answered",
                             output={"message": message} if message else {})
        elif tag == "confirm":
            await trace.emit("confirm", "trip_confirmed", "human", "ok", "The agent confirmed the trip")
        try:
            await self.graph_for(request_id).ainvoke(graph_input, config=config, context={
                "message": message, "today": (today or traveler_today(timezone_name, self.clock())).isoformat(),
                "timezone_name": timezone_name or DEFAULT_TIMEZONE,
                "locale": locale,
            })
            graph_done = time.perf_counter()
        finally:
            TURN_REPLY.reset(token)
            await flush_async()
            flush_done = time.perf_counter()
        state = await self.state(request_id, sink)
        if state.status == "clarification_needed":
            await trace.emit("clarify", "wait_for_answer", "human", "waiting", "Waiting for the agent's answer",
                             output={"questions": state.questions})
        elif state.status == "suggestions_offered":
            await trace.emit("clarify", "wait_for_choice", "human", "waiting", "Waiting for a destination choice",
                             output={"ideas": [item.key for item in state.suggestions]})
        elif state.status == "awaiting_confirmation":
            await trace.emit("confirm", "wait_for_confirmation", "human", "waiting",
                             "Waiting for the agent to confirm; nothing is searched before this",
                             output={"draft": state.draft.model_dump(mode="json", exclude_defaults=True)})
        # Where a turn's time goes, for load diagnosis: graph (model and checkpoints), trace export, state read.
        event("planner", "intake_timing", request_id, trace_id, step=tag,
              graph_ms=round((graph_done - started) * 1000), export_ms=round((flush_done - graph_done) * 1000),
              state_ms=round((time.perf_counter() - flush_done) * 1000))
        return state

    async def start(self, message: str, today: date | None = None,
                    timezone_name: str | None = None, locale: str | None = None,
                    request_id: str | None = None) -> ConversationState:
        request_id = request_id or str(uuid4())
        today = today or traveler_today(timezone_name, self.clock())
        return await self._run(request_id, {"request_id": request_id, "today": today.isoformat(),
                                            "rounds": 0, "model_calls": 0},
                               "start", message, timezone_name, today, locale)

    async def reply(self, request_id: str, message: str, timezone_name: str | None = None,
                    today: date | None = None, locale: str | None = None) -> ConversationState:
        pending = await self._pending_kind(request_id)
        if pending == "retry_suggest":
            config = {"configurable": {"thread_id": request_id}}
            snapshot = await self.graph_for(request_id).aget_state(config)
            await self.graph_for(request_id).aupdate_state(config, {"wants_suggestions": False,
                                                   "status": "editing", "suggestions": [],
                                                   "turns": snapshot.values.get("turns", 0) + 1}, as_node="select")
            return await self._run(request_id, None, "replace_suggestion", message, timezone_name, today, locale)
        if pending == "retry_extract":
            return await self._run(request_id, None, "retry", message, timezone_name, today, locale)
        resume = {"action": "reply"} if pending == "clarification" else {"action": "edit"}
        return await self._run(request_id, Command(resume=resume), "reply", message, timezone_name, today, locale)

    async def select(self, request_id: str, keys: list[str]) -> ConversationState:
        if await self._pending_kind(request_id) != "suggestion":
            raise ConversationClosed("this request is not awaiting a destination choice")
        snapshot = await self.graph_for(request_id).aget_state({"configurable": {"thread_id": request_id}})
        offered = {item["key"] for item in snapshot.values.get("suggestions", [])}
        if len(keys) not in (1, 2) or len(set(keys)) != len(keys) or any(key not in offered for key in keys):
            raise InvalidSelection("Choose one or two different destinations from the suggestions.")
        return await self._run(request_id, Command(resume={"action": "select", "keys": keys}), "select")

    async def confirm(self, request_id: str) -> ConversationState:
        if await self._pending_kind(request_id) != "confirmation":
            raise ConversationClosed("this request is not awaiting confirmation")
        snapshot = await self.graph_for(request_id).aget_state({"configurable": {"thread_id": request_id}})
        return await self._run(request_id, Command(resume={"action": "confirm"}), "confirm",
                               timezone_name=snapshot.values.get("timezone_name"))

    async def _pending_kind(self, request_id: str) -> str:
        snapshot = await self.graph_for(request_id).aget_state({"configurable": {"thread_id": request_id}})
        if not snapshot.values:
            raise UnknownConversation(request_id)
        interrupts = [item for task in snapshot.tasks for item in task.interrupts]
        if not interrupts:
            if (snapshot.next == ("suggest",) and any(task.name == "suggest" and task.error for task in snapshot.tasks)):
                return "retry_suggest"
            if (snapshot.next == ("extract",) and snapshot.values.get("status") in ("clarifying", "editing")
                    and any(task.name == "extract" and task.error for task in snapshot.tasks)):
                return "retry_extract"
            raise ConversationClosed("this request is no longer accepting messages")
        return interrupts[0].value["kind"]

    async def state(self, request_id: str, turn: dict | None = None) -> ConversationState:
        """The conversation as stored; `turn` carries this turn's model reply, which is never stored."""
        snapshot = await self.graph_for(request_id).aget_state({"configurable": {"thread_id": request_id}})
        if not snapshot.values:
            raise UnknownConversation(request_id)
        values = snapshot.values
        draft = DraftFields.model_validate(values.get("draft") or {})
        interrupts = [item for task in snapshot.tasks for item in task.interrupts]
        kind = interrupts[0].value["kind"] if interrupts else None
        # A reply written for other questions (after a suggestion was chosen, say) is not shown.
        reply = (turn or {}).get("reply") if (turn or {}).get("reply_for") == values.get("unresolved") else None
        if kind == "clarification" and values.get("rounds", 0) >= MAX_CLARIFICATION_ROUNDS:
            # Stalled: the draft stays and the conversation stays open, with the simplest way forward.
            status, message, reply = "clarification_needed", stalled_message(values.get("unresolved") or []), None
        elif kind == "clarification":
            status, message = "clarification_needed", reply or \
                "A few details are needed before I can confirm the trip."
        elif kind == "suggestion":
            status, message = "suggestions_offered", "These are unpriced ideas. Choose one or two, or name another place. No travel provider has been searched."
        elif kind == "confirmation":
            status, message = "awaiting_confirmation", "Check the trip below. Nothing is searched until you confirm."
        elif values.get("status") == "confirmed":
            status, message = "planning", "Trip confirmed."
        else:
            status = "failed"
            message = clarification_limit_message(values.get("unresolved") or [])
        if values.get("app_answer") and status in ("clarification_needed", "awaiting_confirmation"):
            message = values["app_answer"] + " " + message
        elif status in ("clarification_needed", "awaiting_confirmation") and any(
            item.kind == "safety_visa_advisory" and item.strength == "unclear" for item in draft.unsupported_items
        ):
            message = LIMITS["safety_visa_advisory"][0] + " " + message
        digest = hashlib.sha256(draft.model_dump_json(exclude_defaults=False).encode()).hexdigest()[:12]
        version = f"{values.get('draft_revision', 0)}-{digest}"
        return ConversationState(
            schema_version=2, request_id=request_id, status=status, draft=draft, draft_version=version,
            questions=values.get("questions", []) if status == "clarification_needed" else [],
            questions_in_message=status == "clarification_needed" and bool(reply)
            and not any(code.startswith("unsupported_") for code in values.get("unresolved", [])),
            notes=confirmation_notes(draft, date.fromisoformat(values["today"]))
            if status == "awaiting_confirmation" else [],
            suggestions=[DestinationSuggestion.model_validate(item) for item in values.get("suggestions", [])]
            if status == "suggestions_offered" else [], message=message,
        )

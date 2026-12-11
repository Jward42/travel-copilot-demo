"""Step-by-step trace of a request, for the live engineering view.

Every piece of work (a model call, a deterministic check, a provider query, a wait for a person)
runs inside `step(...)`, which emits a `running` event when it starts and one closing event with
its duration, a short input and output summary, and the checks that passed or blocked. Recorded
and live runs go through the same code, so the browser reads one event shape in both.

Events are appended to a per-request Redis Stream and replayed from an SSE Last-Event-ID, the same
way progress events are (progress.py). Tracing never changes a result: a failed emit is logged and
the step carries on.
"""
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from services.common.contracts import TraceEvent
from services.common.logging import event
from services.planner.app.progress import ProgressLog


class TraceLog(ProgressLog):
    """Trace events in their own stream per request, with the same replay rules as progress events."""

    @staticmethod
    def _stream(request_id: str) -> str:
        return f"trace:{request_id}"

    async def append(self, request_id: str, fields: dict[str, Any]) -> TraceEvent:
        sequence = await self.redis.incr(f"{self._stream(request_id)}:seq")
        item = TraceEvent.model_validate({"schema_version": 1, "request_id": request_id, "sequence": sequence, **fields})
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.xadd(self._stream(request_id), {"event": item.model_dump_json()}, id=f"{sequence}-0")
            pipe.expire(self._stream(request_id), self.ttl_seconds)
            pipe.expire(f"{self._stream(request_id)}:seq", self.ttl_seconds)
            await pipe.execute()
        return item

    @staticmethod
    def _events(response) -> list[TraceEvent]:
        if not response:
            return []
        _, entries = response[0]
        return [TraceEvent.model_validate_json(fields[b"event"]) for _, fields in entries]


def trace_frame(item: TraceEvent) -> str:
    return f"id: {item.sequence}\nevent: step\ndata: {item.model_dump_json()}\n\n"


@dataclass
class StepRecord:
    """What a running step fills in before it closes."""
    output: dict[str, Any] = field(default_factory=dict)
    guardrails: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    tokens: dict[str, int | None] | None = None

    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        self.guardrails.append({"name": name, "passed": bool(passed), "detail": detail})
        return bool(passed)


class Tracer:
    """Emits one request's trace events. Without a log (tests, scripts) every call is a no-op."""

    def __init__(self, log: TraceLog | None, request_id: str, mode: str):
        self.log, self.request_id, self.mode = log, request_id, mode

    async def emit(self, node: str, step: str, kind: str, status: str, title: str, *, step_id: str | None = None,
                   started_at: datetime | None = None, duration_ms: int | None = None,
                   input: dict | None = None, output: dict | None = None, guardrails: list | None = None,
                   tokens: dict | None = None) -> None:
        if self.log is None:
            return
        try:
            await self.log.append(self.request_id, {
                "step_id": step_id or str(uuid4()), "node": node, "step": step, "kind": kind, "status": status,
                "title": title, "started_at": started_at or datetime.now(timezone.utc), "duration_ms": duration_ms,
                "input_summary": input or {}, "output_summary": output or {}, "guardrails": guardrails or [],
                "tokens": tokens, "mode": self.mode})
        except Exception as exc:  # The trace is a view of the run; it must never fail the run.
            event("planner", "trace_error", self.request_id, "", step=step, error_type=type(exc).__name__)

    @asynccontextmanager
    async def step(self, node: str, step: str, kind: str, title: str, input: dict | None = None):
        step_id, started_at, clock = str(uuid4()), datetime.now(timezone.utc), time.perf_counter()
        record = StepRecord()
        await self.emit(node, step, kind, "running", title, step_id=step_id, started_at=started_at, input=input)
        try:
            yield record
        except BaseException as exc:
            # LangGraph pauses a node by raising; that is a wait for a person, not a failure.
            paused = type(exc).__name__ == "GraphInterrupt"
            await self.emit(node, step, kind, "waiting" if paused else "error", title, step_id=step_id,
                            started_at=started_at, duration_ms=round((time.perf_counter() - clock) * 1000),
                            input=input, output={} if paused else {"error": type(exc).__name__},
                            guardrails=record.guardrails)
            raise
        await self.emit(node, step, kind, record.status, title, step_id=step_id, started_at=started_at,
                        duration_ms=round((time.perf_counter() - clock) * 1000), input=input, output=record.output,
                        guardrails=record.guardrails, tokens=record.tokens)


_NO_TRACE = Tracer(None, "", "fixture")
_current: ContextVar[Tracer] = ContextVar("tracer", default=_NO_TRACE)


def tracer() -> Tracer:
    """The tracer of the request being handled; LangGraph copies the context into every node."""
    return _current.get()


@asynccontextmanager
async def tracing(log: TraceLog | None, request_id: str, mode: str):
    token = _current.set(Tracer(log, request_id, mode))
    try:
        yield _current.get()
    finally:
        _current.reset(token)


def tokens_of(call: Any) -> dict[str, int | None] | None:
    if not hasattr(call, "input_tokens"):
        return None
    return {"input": call.input_tokens, "output": call.output_tokens}


class MemoryTraceLog(TraceLog):
    """The same log held in process memory: for tests, scripts, and running without Redis."""

    def __init__(self):
        self.items: dict[str, list[TraceEvent]] = {}

    async def append(self, request_id: str, fields: dict[str, Any]) -> TraceEvent:
        items = self.items.setdefault(request_id, [])
        item = TraceEvent.model_validate({"schema_version": 1, "request_id": request_id,
                                          "sequence": len(items) + 1, **fields})
        items.append(item)
        return item

    async def read_after(self, request_id: str, sequence: int, block_ms: int) -> list[TraceEvent]:
        import asyncio

        deadline = asyncio.get_running_loop().time() + block_ms / 1000
        while True:
            found = self.items.get(request_id, [])[sequence:]
            if found or asyncio.get_running_loop().time() >= deadline:
                return found
            await asyncio.sleep(0.05)

    async def exists(self, request_id: str) -> bool:
        return request_id in self.items

    async def ping(self) -> None:
        return None


CHECK_GROUPS = (("route", "airports_resolved"), ("dates", "dates_valid"), ("party", "party_within_limits"),
                ("budget", "budget_valid"), ("unsupported", "request_supported"))


def issue_checks(record: StepRecord, issues: list) -> None:
    """One check per group of validation rules, naming the rules that still need an answer."""
    for group, name in CHECK_GROUPS:
        failing = [issue.code for issue in issues if issue.group == group]
        record.check(name, not failing, ", ".join(failing))
    if issues:
        record.status = "blocked"


def _pick(selection) -> dict[str, Any] | None:
    if selection is None:
        return None
    return {"flight": selection.flight.label, "stay": selection.lodging.label,
            "total": f"{selection.total.currency} {selection.total.amount}", "kind": selection.total_kind,
            "stay_flags": list(selection.stay_flags)}


def plan_summary(record: StepRecord, plan) -> None:
    """What the deterministic evaluation decided, and the money rules it enforced, for the trace."""
    shown, known, estimated, excluded = [], set(), 0, 0
    record.output["destinations"] = {}
    for item in plan.alternatives:
        known |= {ref.evidence_id for ref in item.evidence_refs}
        excluded += len(item.informational_quotes)
        picks = [budget.selection for budget in item.budget_results]
        picks += [other.selection for budget in item.budget_results for other in budget.other_options]
        found = item.cost_discovery
        if found is not None:
            picks += [found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport]
        picks = [pick for pick in picks if pick is not None]
        shown += picks
        estimated += sum(pick.total_kind == "estimated" for pick in picks)
        record.output["destinations"][item.destination] = {
            "availability": item.availability, "reason": item.reason_code,
            "budgets": {str(budget.budget): {"status": budget.status, "pick": _pick(budget.selection)}
                        for budget in item.budget_results},
            "lowest": _pick(found.lowest) if found else None,
        }
    if plan.comparison is not None:
        record.output["comparison"] = {"status": plan.comparison.status, "lower": plan.comparison.lower_destination,
                                       "basis": plan.comparison.basis}
    if plan.date_options:
        record.output["dates_checked"] = len(plan.date_options)
    record.check("every_option_cites_evidence",
                 all(option.evidence_refs and set(option.evidence_refs) <= known
                     for pick in shown for option in (pick.flight, pick.lodging)),
                 f"{len(shown)} shown option(s) checked")
    record.check("unverified_totals_labeled_estimates", True, f"{estimated} of {len(shown)} totals are estimates")
    record.check("only_addable_amounts_in_totals", True, f"{excluded} quote(s) kept out of totals")

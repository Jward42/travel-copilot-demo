"""Confirmed planning runs: PostgreSQL holds request status and plan versions, Redis carries progress.

A run executes as a task in the Planner process that confirmed it. If the process
stops, the run is not resumed: shutdown or the next startup gives it an explicit
PLANNING_INTERRUPTED terminal event instead of leaving the stream open.

Execution mode is chosen per run from configuration and spending state, never
from a checkpoint: live retrieval needs a valid operator token and a spend state
that allows it; otherwise the run uses recorded fixture data and says so.
"""
import asyncio
import os
import time
from uuid import uuid4

from redis.asyncio import Redis

from services.common.contracts import (
    ConfirmationResponse, ConfirmedTripRequest, DraftResponse, PlanResult, TripDraft,
)
from services.common.logging import event
from services.planner.app.graph import PlanningStopped, search_windows
from services.planner.app.messages import FAILED, INTERRUPTED
from services.planner.app.observability import flush_async, record_run_usage, tracing_config
from services.planner.app.progress import ProgressLog
from services.planner.app.store import PlanStore
from services.planner.app.trace import TraceLog, tracer, tracing

INTERRUPTED_MESSAGE = INTERRUPTED


class InstanceLiveness:
    """A Redis heartbeat per Planner instance, so others can tell a running instance from a stopped one."""

    TTL_SECONDS = 60
    BEAT_SECONDS = 20

    def __init__(self, redis: Redis, instance_id: str):
        self.redis = redis
        self.instance_id = instance_id

    @staticmethod
    def key(instance_id: str) -> str:
        return f"planner:instance:{instance_id}"

    async def beat(self) -> None:
        await self.redis.set(self.key(self.instance_id), "1", ex=self.TTL_SECONDS)

    async def alive(self, instance_id: str) -> bool:
        return bool(await self.redis.exists(self.key(instance_id)))

    async def stop(self) -> None:
        await self.redis.delete(self.key(self.instance_id))


class LiveRefused(RuntimeError):
    """The daily spending ceiling is reached: new live runs are refused."""


class PlanRunner:
    def __init__(self, store: PlanStore, progress: ProgressLog, planning_graph=None, guard=None,
                 liveness: InstanceLiveness | None = None, trace_log: TraceLog | None = None,
                 fixture_trace_mode: str = "fixture"):
        if planning_graph is None:
            from services.planner.app.graph import build_planning_graph

            planning_graph = build_planning_graph()
        self.store = store
        self.progress = progress
        self.graph = planning_graph
        self.guard = guard
        self.trace_log = trace_log
        self.fixture_trace_mode = fixture_trace_mode
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.liveness = liveness
        self.instance_id = liveness.instance_id if liveness else str(uuid4())

    async def create_draft(self, draft: TripDraft, request_id: str | None = None) -> DraftResponse:
        request_id = request_id or str(uuid4())
        await self.store.create_request(request_id, draft)
        await self.progress.emit(request_id, "stage", "awaiting_confirmation", "pending",
                                 "Review the typed trip before retrieval.")
        return DraftResponse(schema_version=2, request_id=request_id, draft=draft,
                             status="awaiting_confirmation")

    async def create_revision_draft(self, source_plan_version_id: str, draft: TripDraft) -> DraftResponse:
        request_id = await self.store.create_revision_request(source_plan_version_id, draft)
        return DraftResponse(schema_version=2, request_id=request_id, draft=draft,
                             status="awaiting_confirmation")

    async def choose_mode(self, live_requested: bool) -> tuple[str, list[str]]:
        if not live_requested:
            return "fixture", []
        if self.guard is None:
            return "fixture", ["Live prices are not configured; recorded fixture prices are used."]
        state, reason = await self.guard.state()
        if state == "refusing":
            raise LiveRefused(reason)
        if state == "degraded":
            return "fixture", [f"Live prices are paused ({reason}); recorded fixture prices are used."]
        return "live", []

    async def confirm(self, request_id: str, live_requested: bool = False,
                      chosen: tuple[str, list[str]] | None = None) -> ConfirmationResponse:
        mode, warnings = chosen or await self.choose_mode(live_requested)
        request = await self.store.confirm_request(request_id, owner=self.instance_id)
        task = asyncio.create_task(self._run(request, mode, warnings))
        self.tasks[request_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(request_id, None))
        return ConfirmationResponse(schema_version=1, request_id=request_id, confirmed_at=request.confirmed_at,
                                    execution_mode=mode, status="planning")

    def trace_mode(self, execution_mode: str) -> str:
        """Sample-data runs are labeled "replay" when their model answers are recorded too."""
        return "live" if execution_mode == "live" else self.fixture_trace_mode

    async def _run(self, request: ConfirmedTripRequest, mode: str, warnings: list[str]) -> None:
        async with tracing(self.trace_log, request.request_id, self.trace_mode(mode)):
            await self._run_traced(request, mode, warnings)

    async def _run_traced(self, request: ConfirmedTripRequest, mode: str, warnings: list[str]) -> None:
        request_id = request.request_id
        trace_id = str(uuid4())
        current_stage = "retrieving"
        emit = self.progress.emit
        source = "live provider" if mode == "live" else "recorded fixture"

        def place(code: str) -> str:
            """"Irvine (SNA, LGB, LAX, BUR)" for a nearby-airport group, else the code."""
            area = request.stay_areas.get(code, "").split(",")[0]
            airports = request.airport_groups.get(code)
            return f"{area or code} ({', '.join(airports)})" if airports else code
        saved = False
        started, outcome, retrieval, config = time.perf_counter(), "PLANNING_FAILED", {}, None

        async def plan_was_saved() -> bool:
            if saved:
                return True
            try:
                outcome = await self.store.request_outcome(request_id)
            except Exception:
                return False
            return outcome is not None and outcome[0] == "completed" and outcome[1] is not None

        try:
            await emit(request_id, "stage", "awaiting_confirmation", "completed", "Trip confirmed before retrieval.")
            dates = f" on {len(search_windows(request))} start dates" if request.flexible_dates else ""
            await emit(request_id, "stage", current_stage, "running",
                       f"Retrieving {source} flights and lodging for {', '.join(map(place, request.destinations))}{dates}.")
            result: PlanResult | None = None
            config = tracing_config(request_id, trace_id, "plan", mode, run_name="plan")
            async for update in self.graph.astream(
                    {"request": request, "trace_id": trace_id, "execution_mode": mode, "warnings": warnings},
                    config=config, stream_mode="updates"):
                if "retrieve" in update:
                    retrieval = update["retrieve"].get("provider_usage") or {}
                    await emit(request_id, "stage", "retrieving", "completed", "Candidate evidence received.")
                    current_stage = "evaluating"
                    await emit(request_id, "stage", current_stage, "running",
                               "Checking price coverage, totals, and budgets.")
                if "calculate" in update:
                    await emit(request_id, "stage", "evaluating", "completed", "Money and evidence checks finished.")
                    current_stage = "composing"
                    await emit(request_id, "stage", current_stage, "running",
                               "Explaining the result and checking every amount.")
                if "compose" in update:
                    result = PlanResult.model_validate(update["compose"]["result"])
            if result is None:
                raise RuntimeError("planner graph returned no result")
            async with tracer().step("save", "save_plan_version", "code", "Save an immutable plan version") as step:
                version = await self.store.save_plan_version(result)
                step.output = {"plan_version_id": result.plan_version_id, "version": version,
                               "explanation_source": result.explanation.source if result.explanation else None}
            saved, outcome = True, result.outcome
            event("planner", "plan_saved", request_id, trace_id, execution_mode=mode,
                  plan_version_id=result.plan_version_id, version_number=version)
            await emit(request_id, "stage", "composing", "completed", f"Plan version {version} saved.")
            await emit(request_id, "result", None, "completed",
                       "Plan ready, with unavailable destinations noted." if result.outcome == "partially_delivered"
                       else "Plan result ready.", result=result)
        except asyncio.CancelledError:
            outcome = "PLANNING_INTERRUPTED"
            event("planner", "run_interrupted", request_id, trace_id, stage=current_stage)
            if await plan_was_saved():
                # Shutdown may cancel delivery after the PostgreSQL commit. The next SSE
                # connection recovers that plan rather than reporting an interrupted run.
                raise
            await self.store.finish_request(request_id, "interrupted", "PLANNING_INTERRUPTED", INTERRUPTED_MESSAGE)
            await emit(request_id, "stage", current_stage, "failed", "This stage was interrupted.")
            await emit(request_id, "error", None, "failed", INTERRUPTED_MESSAGE, error_code="PLANNING_INTERRUPTED")
            raise
        except PlanningStopped as exc:
            outcome = exc.error_code
            event("planner", "run_stopped", request_id, trace_id, stage=current_stage, error_code=exc.error_code)
            await self.store.finish_request(request_id, "failed", exc.error_code, exc.message)
            await emit(request_id, "stage", current_stage, "failed", "This stage could not finish.")
            await emit(request_id, "error", None, "failed", exc.message, error_code=exc.error_code)
        except Exception as exc:
            event("planner", "stream_error", request_id, trace_id,
                  stage=current_stage, error_type=type(exc).__name__)
            if await plan_was_saved():
                # The database already has the completed plan. The SSE reader can recover it
                # there when Redis is available again; a failed delivery is not a failed plan.
                return
            await self.store.finish_request(request_id, "failed", "PLANNING_FAILED", FAILED)
            await emit(request_id, "stage", current_stage, "failed", "This stage could not finish.")
            await emit(request_id, "error", None, "failed", FAILED, error_code="PLANNING_FAILED")
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000)
            if outcome == "PLANNING_INTERRUPTED":
                # A cancelled task must not wait on Redis or Langfuse; the log line still records it.
                event("planner", "run_usage", request_id, trace_id, execution_mode=mode, outcome=outcome,
                      duration_ms=duration_ms)
            else:
                await self._record_usage(request_id, trace_id, mode, outcome, duration_ms, retrieval, config)
                await flush_async()

    async def _record_usage(self, request_id: str, trace_id: str, mode: str, outcome: str, duration_ms: int,
                            retrieval: dict, config: dict | None) -> None:
        """One record per run: duration, outcome, and the request's provider and model usage.

        Usage counters cover the whole request, intake turns included. Costs are labeled estimated
        until reconciled with provider billing; a counter or trace failure never changes the plan.
        """
        usage = {"execution_mode": mode, "outcome": outcome, "duration_ms": duration_ms,
                 "provider_cache_hits": retrieval.get("cache_hits", 0)}
        if self.guard is not None:
            usage.update(await self.guard.run_usage(request_id))
        else:
            usage["cost_status"] = "not_tracked"
        event("planner", "run_usage", request_id, trace_id, **usage)
        if config is not None:
            await record_run_usage(config, usage)

    async def recover(self, detected: str = "startup") -> list[str]:
        """Close runs left in `planning` by an instance that stopped without a clean shutdown.

        A run whose instance still has a heartbeat is left alone, so several instances can start and
        stop independently. Without a heartbeat store (tests, one process), every other run is closed.
        """
        # Instances that do not share a heartbeat store (a Redis sidecar per instance) cannot tell that
        # another one is alive. A grace period then keeps one from closing a run another has just started.
        grace = int(os.environ.get("RUN_RECOVERY_GRACE_SECONDS", "0"))
        stale = []
        for request_id, owner in await (self.store.unfinished_runs(grace) if grace else self.store.unfinished_runs()):
            if owner == self.instance_id:
                continue
            if owner is not None and self.liveness is not None and await self.liveness.alive(owner):
                continue
            stale.append(request_id)
        interrupted = await self.store.interrupt(stale)
        for request_id in interrupted:
            event("planner", "run_interrupted", request_id, "", stage="unknown", detected=detected)
            await self.progress.emit(request_id, "error", None, "failed", INTERRUPTED_MESSAGE,
                                     error_code="PLANNING_INTERRUPTED")
        return interrupted

    async def shutdown(self) -> None:
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

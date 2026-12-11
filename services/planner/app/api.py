import asyncio
import hmac
import os
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import InvalidOperation
from uuid import uuid4
from weakref import WeakValueDictionary

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import ValidationError
from redis.asyncio import Redis

from services.common.contracts import (
    GROUP_TRAVEL_MESSAGE, MAX_TRAVELERS, ConfirmedTripRequest, ConfirmationIntent, ConfirmationResponse,
    ConversationMessage,
    ConversationState, DestinationSelection, DraftFields,
    DraftResponse, FeedbackReceipt, LiveAccess, PlanFeedback, PlanResult, ProgressEvent, RequestError, SavedPlan, TraceEvent,
    TripDraft, TripRevision, decimal_string,
)
from services.common.env import load_env
from services.common.logging import configure_logging, event
from services.common.spend import SpendGuard
from services.common.traveler_time import traveler_today
from services.planner.app.graph import build_planning_graph, call_tool, call_weather
from services.planner.app.intake import find_issues, to_trip_draft
from services.planner.app.intake_graph import ConversationClosed, IntakeService, InvalidSelection, UnknownConversation
from services.planner.app.model_port import ModelLimitReached, ModelPort, ModelUnavailable
from services.planner.app.replay import (
    ModeRouter, NotRecorded, ReplayLibrary, ReplayModelPort, replay_clock, replay_tool,
)
from services.planner.app.rate_limit import RateLimit, client_address, retry_after
from services.planner.app.observability import CLIENT_CHANNEL, KNOWN_CLIENTS, queue_for_review, record_plan_rating
from services.planner.app.progress import ProgressLog, parse_last_event_id, sse_frame
from services.planner.app.runs import InstanceLiveness, LiveRefused, PlanRunner
from services.planner.app.store import AlreadyConfirmed, PlanStore, open_pool
from services.planner.app.trace import TraceLog, trace_frame, tracing

KEEPALIVE_MS = 15_000

configure_logging()
_intake: IntakeService | None = None
_runner: PlanRunner | None = None
_replay: ReplayLibrary | None = None
_request_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def intake() -> IntakeService:
    if _intake is None:
        raise RuntimeError("Planner state is not initialized")
    return _intake


def runner() -> PlanRunner:
    if _runner is None:
        raise RuntimeError("Planner state is not initialized")
    return _runner


REQUEST_LOCK_MS = 30_000
RELEASE_LOCK = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""


@asynccontextmanager
async def request_lock(request_id: str):
    """Serialize edits and confirmation of one conversation across every Planner instance.

    A Redis lock (set if absent, with expiry, released only by its holder) works when requests for the
    same conversation reach different instances; without Redis (tests), an in-process lock does.
    """
    lock = _request_locks.get(request_id)
    if lock is None:
        lock = asyncio.Lock()
        _request_locks[request_id] = lock
    async with lock:  # one waiter per instance; the Redis lock settles it between instances
        if _rate_redis is None:
            yield
            return
        key, holder = f"planner:lock:{request_id}", str(uuid4())
        deadline = asyncio.get_running_loop().time() + REQUEST_LOCK_MS / 1000
        while not await _rate_redis.set(key, holder, nx=True, px=REQUEST_LOCK_MS):
            if asyncio.get_running_loop().time() > deadline:
                raise HTTPException(status_code=409, detail="This trip is being updated; try again in a moment.")
            await asyncio.sleep(0.05)
        try:
            yield
        finally:
            await _rate_redis.eval(RELEASE_LOCK, 1, key, holder)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Open PostgreSQL and Redis, apply migrations, and close runs a previous process left open."""
    global _intake, _runner, _rate_redis, _replay
    load_env()
    database_url, redis_url = os.environ.get("DATABASE_URL"), os.environ.get("REDIS_URL")
    if not database_url or not redis_url:
        raise RuntimeError("DATABASE_URL and REDIS_URL must be set; see README")
    pool = open_pool(database_url)
    await pool.open(wait=True, timeout=30)
    redis = Redis.from_url(redis_url)
    _rate_redis = redis
    store = PlanStore(pool)
    applied = await store.migrate()
    # Several savers over one pool: each serializes its own calls, so shards let conversations proceed in parallel.
    checkpointers = [AsyncPostgresSaver(pool) for _ in range(int(os.environ.get("INTAKE_CHECKPOINT_SHARDS", 8)))]
    await checkpointers[0].setup()
    guard = SpendGuard(redis)
    # Two retries with backoff on the last model in the chain ride out brief provider 503 bursts.
    model = ModelPort(max_retries=2, guard=guard)
    try:  # Warm the prompt cache before traffic; a Langfuse outage only means bundled prompts are used.
        prompts = await asyncio.wait_for(asyncio.to_thread(ModelPort.warm_prompts), timeout=10)
    except Exception as exc:
        prompts = [f"unavailable: {type(exc).__name__}"]
    try:  # Import provider SDKs and build model clients before the first traveler waits for them.
        models = await asyncio.wait_for(asyncio.to_thread(model.warm_models), timeout=30)
    except Exception as exc:
        models = [f"unavailable: {type(exc).__name__}"]
    # Replay is the default: requests without a valid access code get recorded model answers and sample prices.
    library = ReplayLibrary(redis=redis)
    _replay = library if os.environ.get("REPLAY_MODE", "on") != "off" and library.scenarios else None
    tool = call_tool
    if _replay is not None:
        model = ModeRouter(ReplayModelPort(library), model)
        tool = replay_tool(library, call_tool)
    _intake = IntakeService(model.extract, suggest=model.suggest, checkpointers=checkpointers, clarify=model.clarify,
                            clock=replay_clock() if _replay is not None else None)
    liveness = InstanceLiveness(redis, str(uuid4()))
    _runner = PlanRunner(store, ProgressLog(redis), build_planning_graph(model.explain, tool=tool, weather=call_weather),
                         guard, liveness=liveness, trace_log=TraceLog(redis),
                         fixture_trace_mode="replay" if _replay is not None else "fixture")
    await liveness.beat()
    interrupted = await _runner.recover()

    async def heartbeat():
        """Keep this instance visibly alive; every few minutes, close runs of instances that stopped."""
        beats = 0
        while True:
            await asyncio.sleep(InstanceLiveness.BEAT_SECONDS)
            beats += 1
            try:
                await liveness.beat()
                if beats % 15 == 0:
                    await _runner.recover(detected="heartbeat")
            except Exception as exc:  # A missed beat is retried; it never stops serving.
                event("planner", "heartbeat_error", "heartbeat", "", error_type=type(exc).__name__)
    retention_days = int(os.environ.get("RETENTION_DAYS", "7"))
    if retention_days <= 0:
        raise RuntimeError("RETENTION_DAYS must be positive")

    async def sweep_retention():
        """Retention runs at startup and then periodically while the instance is up."""
        while True:
            try:
                counts = await store.purge_expired(retention_days)
                event("planner", "retention", "retention", "", days=retention_days, **counts)
            except Exception as exc:  # A failed sweep is retried on the next cycle; it never stops serving.
                event("planner", "retention_error", "retention", "", error_type=type(exc).__name__)
            await asyncio.sleep(RETENTION_SWEEP_SECONDS)

    sweeper = asyncio.create_task(sweep_retention())
    beater = asyncio.create_task(heartbeat())
    event("planner", "ready", "startup", "", migrations_applied=applied, interrupted_runs=len(interrupted),
          prompts=prompts, models=models)
    try:
        yield
    finally:
        # Graceful shutdown: active runs end with an explicit interrupted event before connections close.
        sweeper.cancel()
        beater.cancel()
        await _runner.shutdown()
        try:
            await liveness.stop()
        except Exception:
            pass
        await redis.aclose()
        await pool.close()


# FastAPI's native request tracing is off: once Langfuse configures a tracer provider it would
# parent every span on the incoming W3C traceparent, and Cloud Run marks most of those "not
# sampled", which silently dropped the Planner's LangChain traces on hosted requests.
app = FastAPI(title="Travel Planner", version="0.2.0", lifespan=lifespan, telemetry={"tracing": False},
              responses={422: {"model": RequestError, "description": "Trip details need correction"}})


@app.exception_handler(RequestValidationError)
async def friendly_request_validation(request: Request, exc: RequestValidationError):
    if any(error.get("loc", ())[-1:] == ("adults",) and isinstance(error.get("input"), int)
           and error["input"] > MAX_TRAVELERS for error in exc.errors()):
        return JSONResponse(status_code=422, content={"detail": GROUP_TRAVEL_MESSAGE})
    fields = {error.get("loc", ())[-1:] for error in exc.errors()}
    if ("message",) in fields:
        detail = "Please enter a trip request between 1 and 2,000 characters."
    elif ("timezone",) in fields:
        detail = "Your time zone wasn't recognized. Please check it and try again."
    elif ("draft_version",) in fields:
        detail = "Please check the latest trip details before confirming."
    else:
        detail = "Some trip details are missing or invalid. Please check them and try again."
    return JSONResponse(status_code=422, content={"detail": detail})


@app.exception_handler(Exception)
async def unexpected_request_error(request: Request, exc: Exception):
    event("planner", "request_error", "n/a", "", error_type=type(exc).__name__)
    return JSONResponse(status_code=500, content={
        "detail": "The planner couldn't finish this step. Please try again in a moment."})


_rate_redis: Redis | None = None
RETENTION_SWEEP_SECONDS = 6 * 3600
RATE_LIMIT = RateLimit.from_env()


@app.middleware("http")
async def limit_per_address(request: Request, call_next):
    """Every POST can lead to a model or provider call, so each is counted before it runs.

    Registered before CORS so the browser can read the 429 message.
    """
    if request.method == "POST" and _rate_redis is not None:
        address = client_address(request, RATE_LIMIT.trusted_proxy_hops)
        wait = await retry_after(_rate_redis, address, RATE_LIMIT)
        if wait is not None:
            event("planner", "rate_limited", "n/a", "", path=request.url.path, retry_after=wait)
            minutes = max(1, round(wait / 60))
            return JSONResponse(status_code=429, headers={"Retry-After": str(wait)}, content={
                "detail": f"Too many requests from this address. Please try again in about {minutes} "
                          f"minute{'s' if minutes > 1 else ''}."})
    return await call_next(request)

@app.middleware("http")
async def tag_client(request: Request, call_next):
    """Tag traces by client: the MCP server sends X-Planner-Client: mcp; unknown values are ignored."""
    channel = request.headers.get("x-planner-client", "").strip().lower()
    token = CLIENT_CHANNEL.set(channel if channel in KNOWN_CLIENTS else None)
    try:
        return await call_next(request)
    finally:
        CLIENT_CHANNEL.reset(token)

app.add_middleware(
    CORSMiddleware,
    # The hosted web origin (for example the Vercel URL) is added through ALLOWED_ORIGINS, comma-separated.
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000",
                   *filter(None, (item.strip() for item in os.environ.get("ALLOWED_ORIGINS", "").split(",")))],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Last-Event-ID", "X-Live-Mode-Token"],
)


def live_requested(token: str | None) -> bool:
    """Live provider data needs the operator token; without a header the run uses fixtures."""
    if token is None:
        return False
    expected = os.environ.get("LIVE_MODE_TOKEN", "")
    if not expected or not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="The live-mode token is not valid.")
    return True


async def choose_mode(live: bool) -> tuple[str, list[str]]:
    try:
        return await runner().choose_mode(live)
    except LiveRefused as exc:
        raise HTTPException(status_code=429, detail="Today's live search budget is used up. "
                                                    f"Try fixture mode or come back tomorrow ({exc}).") from exc


# Cloud Run's front end reserves some paths ending in "z" and answers them with its own 404
# (/healthz did on the hosted Planner), so /health and /ready are the hosted probes.
LIVE_ACCESS_MESSAGES = {
    "ready": "Live access ready. Live prices are used when you confirm a trip.",
    "paused": "Live prices are paused right now; recorded prices will be used.",
    "refused": "Today's live search budget is used up. Try recorded prices, or come back tomorrow.",
}


@app.post("/live-access", response_model=LiveAccess)
async def live_access(x_live_mode_token: str | None = Header(default=None)) -> LiveAccess:
    """Check an access code as soon as it is entered, instead of only at confirmation.

    A POST, so the per-address rate limit also bounds guessing; an invalid code is a 403.
    """
    if not live_requested(x_live_mode_token):
        raise HTTPException(status_code=400, detail="Enter the live-mode access code.")
    guard = runner().guard
    state, reason = await guard.state() if guard is not None else ("degraded", "NOT_CONFIGURED")
    status = {"normal": "ready", "degraded": "paused", "refusing": "refused"}[state]
    return LiveAccess(status=status, reason=reason, message=LIVE_ACCESS_MESSAGES[status])


@app.get("/health")
@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
@app.get("/readyz")
async def readyz() -> JSONResponse:
    checks = {}
    for name, ping in (("postgres", lambda: runner().store.ping()), ("redis", lambda: runner().progress.ping())):
        try:
            await ping()
            checks[name] = "ok"
        except Exception as exc:
            checks[name] = type(exc).__name__
    ready = all(value == "ok" for value in checks.values())
    body = {"status": "ready" if ready else "not_ready", **checks}
    if ready:
        body["migrations"] = await runner().store.applied_migrations()  # lets a smoke check confirm the schema
    return JSONResponse(body, status_code=200 if ready else 503)


def run_mode(token: str | None) -> str:
    """What the trace labels this request: live with a valid access code, otherwise sample data."""
    return "live" if live_requested(token) else "replay" if _replay is not None else "fixture"


@app.get("/demo/scenarios")
async def demo_scenarios() -> dict:
    """The recorded examples the UI offers, and whether Replay is the default mode."""
    return {"replay": _replay is not None, "scenarios": _replay.catalog() if _replay is not None else []}


async def _conversation_step(request_id: str | None, step, mode: str | None = None) -> ConversationState:
    try:
        if mode is None or request_id is None:
            return await step()
        async with tracing(getattr(_runner, "trace_log", None), request_id, mode):
            return await step()
    except UnknownConversation as exc:
        raise HTTPException(status_code=404, detail="Unknown request") from exc
    except ConversationClosed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InvalidSelection as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NotRecorded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelLimitReached as exc:
        event("planner", "intake_error", request_id or "new", "", error_type="ModelLimitReached", cause=str(exc))
        raise HTTPException(status_code=429,
                            detail="This request reached its model-call limit, or today's limit is used up.") from exc
    except ModelUnavailable as exc:
        event("planner", "intake_error", request_id or "new", "", error_type="ModelUnavailable", cause=str(exc))
        raise HTTPException(status_code=503,
                            detail="The language model is busy right now. Please try again in a moment.") from exc
    except Exception as exc:
        event("planner", "intake_error", request_id or "new", "", error_type=type(exc).__name__)
        raise HTTPException(status_code=502, detail="The request could not be interpreted. Please try again.") from exc


@app.post("/conversations", response_model=ConversationState)
async def start_conversation(body: ConversationMessage,
                             x_live_mode_token: str | None = Header(default=None)) -> ConversationState:
    request_id = str(body.request_id or uuid4())
    if body.request_id is not None:
        try:
            await intake().state(request_id)
        except UnknownConversation:
            pass
        else:
            raise HTTPException(status_code=409, detail="This conversation already exists.")
    return await _conversation_step(request_id, lambda: intake().start(
        body.message, timezone_name=body.timezone, locale=body.locale, request_id=request_id),
        run_mode(x_live_mode_token))


@app.get("/conversations/{request_id}", response_model=ConversationState)
async def get_conversation(request_id: str) -> ConversationState:
    return await _conversation_step(request_id, lambda: intake().state(request_id))


@app.post("/conversations/{request_id}/messages", response_model=ConversationState)
async def reply_to_conversation(request_id: str, body: ConversationMessage,
                                x_live_mode_token: str | None = Header(default=None)) -> ConversationState:
    async with request_lock(request_id):
        return await _conversation_step(request_id, lambda: intake().reply(request_id, body.message,
                                                                          timezone_name=body.timezone,
                                                                          locale=body.locale),
                                        run_mode(x_live_mode_token))


@app.post("/conversations/{request_id}/suggestions", response_model=ConversationState)
async def select_destinations(request_id: str, body: DestinationSelection,
                              x_live_mode_token: str | None = Header(default=None)) -> ConversationState:
    async with request_lock(request_id):
        return await _conversation_step(request_id, lambda: intake().select(request_id, body.keys),
                                        run_mode(x_live_mode_token))


@app.post("/conversations/{request_id}/confirm", response_model=ConversationState)
async def confirm_conversation(request_id: str,
                               x_live_mode_token: str | None = Header(default=None),
                               body: ConfirmationIntent | None = None) -> ConversationState:
    async with request_lock(request_id):
        state = await _conversation_step(request_id, lambda: intake().state(request_id))
        if state.status not in ("awaiting_confirmation", "planning"):
            raise HTTPException(status_code=409, detail="This trip is not awaiting confirmation.")
        outcome = await runner().store.request_outcome(request_id)
        if outcome is not None and outcome[0] in ("planning", "completed", "failed", "interrupted"):
            return state.model_copy(update={"status": "planning", "message": "Trip already confirmed. Reconnecting to its result."})
        if body is None or body.draft_version != state.draft_version:
            raise HTTPException(status_code=409, detail="The trip changed; please check it again before confirming.")
        # Validate before consuming the graph's confirmation interrupt. A malformed draft
        # stays editable instead of closing a conversation that could never be planned.
        try:
            draft = to_trip_draft(state.draft)
        except (ValidationError, InvalidOperation) as exc:
            raise HTTPException(status_code=422, detail="Trip details need correction before confirmation.") from exc
        # Refusal leaves the graph waiting for confirmation. A retry uses the current
        # spend state; a prior confirmed run never requests a fresh paid authorization.
        chosen = await choose_mode(live_requested(x_live_mode_token))
        if state.status == "awaiting_confirmation":
            state = await _conversation_step(request_id, lambda: intake().confirm(request_id),
                                             runner().trace_mode(chosen[0]))
            if state.status == "clarification_needed":
                return state
        await runner().create_draft(draft, request_id=request_id)
        try:
            await runner().confirm(request_id, chosen=chosen)
        except AlreadyConfirmed:
            return state.model_copy(update={"message": "Trip already confirmed. Reconnecting to its result."})
        return state.model_copy(update={"message": "Trip confirmed. Searching flights and stays."})


@app.post("/requests", response_model=DraftResponse)
async def create_request(draft: TripDraft) -> DraftResponse:
    return await runner().create_draft(draft)


@app.post("/requests/{request_id}/confirm", response_model=ConfirmationResponse)
async def confirm_request(request_id: str,
                          x_live_mode_token: str | None = Header(default=None)) -> ConfirmationResponse:
    chosen = await choose_mode(live_requested(x_live_mode_token))
    try:
        return await runner().confirm(request_id, chosen=chosen)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Unknown request") from exc
    except AlreadyConfirmed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def stored_terminal(request_id: str, outcome: tuple[str, PlanResult | None] | None,
                    after: int, failure: tuple[str | None, str | None] | None = None) -> ProgressEvent | None:
    if outcome is None:
        return None
    status, result = outcome
    if status == "completed" and result is not None:
        return ProgressEvent(schema_version=2, request_id=request_id, sequence=after + 1,
                             kind="result", stage=None, status="completed",
                             message="Plan result ready.", result=result)
    if status in ("failed", "interrupted"):
        code, detail = failure or (None, None)
        code = code if code in ("PLANNING_FAILED", "PLANNING_INTERRUPTED", "LIVE_LIMIT_REACHED",
                                "REQUIRED_EVIDENCE_MISSING") else ("PLANNING_INTERRUPTED" if status == "interrupted"
                                                                   else "PLANNING_FAILED")
        return ProgressEvent(schema_version=2, request_id=request_id, sequence=after + 1,
                             kind="error", stage=None, status="failed",
                             message=detail or ("Planning was interrupted; start a new trip." if status == "interrupted"
                                                else "Planning could not finish; no plan was produced."),
                             error_code=code)
    return None


async def reconciled_terminal(request_id: str, outcome: tuple[str, PlanResult | None] | None,
                              after: int) -> ProgressEvent | None:
    failure = await runner().store.request_failure(request_id) if outcome and outcome[0] in ("failed", "interrupted") else None
    return stored_terminal(request_id, outcome, after, failure)


@app.get("/requests/{request_id}/events", responses={
    200: {"description": "Versioned stage and terminal events over SSE",
          "model": ProgressEvent, "content": {"text/event-stream": {}}}
})
async def request_events(request_id: str, last_event_id: str | None = Header(default=None)) -> Response:
    outcome = await runner().store.request_outcome(request_id)
    if outcome is None:
        raise HTTPException(status_code=404, detail="Unknown request")
    progress = runner().progress
    after = parse_last_event_id(last_event_id)
    try:
        exists = await progress.exists(request_id)
    except Exception:
        exists = False
    if not exists:
        terminal = await reconciled_terminal(request_id, outcome, after)
        if terminal is not None:
            async def recovered():
                yield sse_frame(terminal)
            return StreamingResponse(recovered(), media_type="text/event-stream")
        if outcome[0] == "planning":
            raise HTTPException(status_code=503, detail="Progress is temporarily unavailable; reconnecting may recover the run.")
        return Response(status_code=204)

    async def stream():
        # A reconnecting EventSource sends Last-Event-ID; replay continues after that sequence.
        cursor = after
        while True:
            try:
                items = await progress.read_after(request_id, cursor, block_ms=KEEPALIVE_MS)
            except Exception:
                terminal = await reconciled_terminal(request_id, await runner().store.request_outcome(request_id), cursor)
                if terminal is not None:
                    yield sse_frame(terminal)
                return
            if not items:
                terminal = await reconciled_terminal(request_id, await runner().store.request_outcome(request_id), cursor)
                if terminal is not None:
                    yield sse_frame(terminal)
                    return
                if not await progress.exists(request_id):
                    return
                yield ": keep-alive\n\n"
                continue
            for item in items:
                cursor = item.sequence
                if item.kind == "error":
                    terminal = await reconciled_terminal(request_id, await runner().store.request_outcome(request_id), cursor)
                    if terminal is not None and terminal.kind == "result":
                        yield sse_frame(terminal)
                        return
                yield sse_frame(item)
                if item.kind in ("result", "error"):
                    return

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# Keep-alive rounds without a new step before the stream closes (about two minutes). An open stream
# holds one of the instance's request slots, so it must not outlive its use; a browser still waiting,
# for example at the confirmation pause, reconnects by itself and resumes from Last-Event-ID.
TRACE_IDLE_LIMIT = 8
TRACE_END = "event: end\ndata: {}\n\n"  # the plan is saved: no further step will come


@app.get("/requests/{request_id}/trace", responses={
    200: {"description": "One event per step start and step end, over SSE; replayable from Last-Event-ID",
          "model": TraceEvent, "content": {"text/event-stream": {}}}
})
async def request_trace(request_id: str, last_event_id: str | None = Header(default=None)) -> Response:
    """The live engineering view reads this. It may be opened before the conversation's first message."""
    log = getattr(runner(), "trace_log", None)
    if log is None:
        return Response(status_code=204)

    async def stream():
        cursor, idle = parse_last_event_id(last_event_id), 0
        while idle < TRACE_IDLE_LIMIT:
            try:
                items = await log.read_after(request_id, cursor, block_ms=KEEPALIVE_MS)
            except Exception:
                return
            if not items:
                idle += 1
                yield ": keep-alive\n\n"
                continue
            idle = 0
            for item in items:
                cursor = item.sequence
                yield trace_frame(item)
                if item.step == "save_plan_version" and item.status != "running":
                    yield TRACE_END
                    return

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/plans/{plan_version_id}", response_model=SavedPlan)
async def reopen_plan(plan_version_id: str) -> SavedPlan:
    try:
        saved = await runner().store.get_plan_version(plan_version_id)
    except ValidationError as exc:
        raise HTTPException(status_code=410, detail="This plan was saved with an older result format.") from exc
    if saved is None:
        raise HTTPException(status_code=404, detail="Unknown plan version")
    return saved


@app.post("/plans/{plan_version_id}/revisions", response_model=DraftResponse, status_code=201)
async def revise_plan(plan_version_id: str, body: TripRevision) -> DraftResponse:
    saved = await reopen_plan(plan_version_id)
    changes = body.model_dump(exclude_unset=True, exclude={"rerun", "timezone", "any_hotel", "only_named_hotel"})
    if not changes and not body.rerun and not body.any_hotel and not body.only_named_hotel:
        raise HTTPException(status_code=422, detail="Specify a change or request an explicit re-run.")
    fields = saved.request.model_dump(mode="json", exclude={"request_id", "confirmed_at"})
    fields.update(changes)
    if body.only_named_hotel:
        # A preferred named hotel becomes the only hotel priced; the revision still needs confirmation.
        fields["unsupported_items"] = [{**item, "strength": "required"}
                                       if item["kind"] == "specific_hotel" and item.get("name") else item
                                       for item in fields.get("unsupported_items") or []]
    if body.any_hotel:
        # The traveler chose all hotels over the named one; the revision still needs their confirmation.
        fields["unsupported_items"] = [{**item, "accepted": True} if item["kind"] == "specific_hotel" else item
                                       for item in fields.get("unsupported_items") or []]
    if "budgets" in changes and "budget_basis" not in changes and "budget_per_person" not in changes:
        fields.update(budget_basis="total", budget_per_person=[])
    elif fields.get("budget_basis") == "per_person" and ("adults" in changes or "budget_per_person" in changes):
        try:
            fields["budgets"] = [f"{decimal_string(amount) * fields['adults']:.2f}"
                                 for amount in fields["budget_per_person"]]
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="The revised per-person budget is invalid.")
    # A changed origin or destination drops the airport group and stay area of the code it replaced.
    places = {fields["origin"], *fields["destinations"]}
    fields["airport_groups"] = {code: airports for code, airports in (fields.get("airport_groups") or {}).items()
                                if code in places}
    fields["stay_areas"] = {code: area for code, area in (fields.get("stay_areas") or {}).items()
                            if code in fields["destinations"]}
    try:
        draft = TripDraft.model_validate(fields)
    except ValidationError as exc:
        if isinstance(fields.get("adults"), int) and fields["adults"] > MAX_TRAVELERS:
            raise HTTPException(status_code=422, detail=GROUP_TRAVEL_MESSAGE) from exc
        raise HTTPException(status_code=422, detail="The revised trip has invalid or conflicting fields.") from exc
    issues = find_issues(DraftFields.model_validate({
        "origin": draft.origin, "destinations": draft.destinations,
        "outbound_date": draft.outbound_date, "return_date": draft.return_date,
        "adults": draft.adults, "rooms": draft.rooms,
        "budgets": draft.budgets, "cost_discovery": not draft.budgets,
        "flexible_dates": draft.flexible_dates, "nights": draft.nights, "weekend_only": draft.weekend_only,
        "airport_groups": draft.airport_groups, "stay_areas": draft.stay_areas,
    }), traveler_today(body.timezone))
    if issues:
        raise HTTPException(status_code=422, detail=[issue.question for issue in issues])
    if draft.model_dump(mode="json") == saved.request.model_dump(mode="json", exclude={"request_id", "confirmed_at"}) and not body.rerun:
        raise HTTPException(status_code=422, detail="Nothing changed. Choose re-run to search again.")
    return await runner().create_revision_draft(plan_version_id, draft)


@app.post("/plans/{plan_version_id}/feedback", response_model=FeedbackReceipt, status_code=202)
async def plan_feedback(plan_version_id: str, body: PlanFeedback) -> FeedbackReceipt:
    """a helpful / not helpful rating, recorded as a Langfuse score on the run's session."""
    try:
        saved = await runner().store.get_plan_version(plan_version_id)
    except ValidationError:
        saved = None
    if saved is None:
        raise HTTPException(status_code=404, detail="Unknown plan version")
    recorded = record_plan_rating(saved.request_id, plan_version_id, body.helpful, body.note)
    # A "not helpful" plan becomes a review item; a reviewer can promote it into the regression set.
    queued = False if body.helpful else queue_for_review(saved)
    event("planner", "plan_feedback", saved.request_id, saved.result.trace_id, plan_version_id=plan_version_id,
          helpful=body.helpful, has_note=bool(body.note), recorded=recorded, queued_for_review=queued)
    return FeedbackReceipt(plan_version_id=plan_version_id, recorded=recorded)


@app.post("/plans", response_model=PlanResult)
async def create_plan(request: ConfirmedTripRequest) -> PlanResult:
    """Stateless fixture evaluation of an already-confirmed request, with a template explanation."""
    trace_id = str(uuid4())
    event("planner", "accepted", request.request_id, trace_id, execution_mode="fixture")
    try:
        state = await build_planning_graph(weather=call_weather).ainvoke(
            {"request": request, "trace_id": trace_id, "execution_mode": "fixture", "warnings": []})
        return PlanResult.model_validate(state["result"])
    except Exception as exc:
        event("planner", "error", request.request_id, trace_id, error_type=type(exc).__name__)
        raise HTTPException(status_code=502, detail="Fixture tool request could not be completed") from exc


# The built UI (a Next.js static export) is served from the same origin as the API, so the demo is one URL.
# Mounted last: every API route above takes precedence over a file path. The image sets WEB_DIR;
# without it (tests, `poe api`) only the API is served.
WEB_DIR = os.environ.get("WEB_DIR")
if WEB_DIR and (Path(WEB_DIR) / "index.html").is_file():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

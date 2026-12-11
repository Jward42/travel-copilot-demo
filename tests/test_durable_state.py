"""PostgreSQL and Redis behavior that only real services can show.

Runs when TEST_DATABASE_URL and TEST_REDIS_URL are set (see README); each test
session uses a fresh `durable_test` schema so it never touches Planner data.
"""
import asyncio
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from redis.asyncio import Redis

from services.common.contracts import TripDraft
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import ExtractionResult, SuggestionProposal, SuggestionResult
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall, SuggestionCall
from services.planner.app.progress import ProgressLog
from services.planner.app.runs import PlanRunner
from services.planner.app.store import AlreadyConfirmed, MIGRATIONS, PlanStore, open_pool
from services.tools.app.retrieval import fixture_envelope
from services.tools.app.retrieval import trip_key

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
REDIS_URL = os.environ.get("TEST_REDIS_URL")
pytestmark = pytest.mark.skipif(not (DATABASE_URL and REDIS_URL),
                                reason="set TEST_DATABASE_URL and TEST_REDIS_URL to run")
SCHEMA = "durable_test"


@pytest.fixture(scope="module", autouse=True)
def fresh_schema():
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")


def run(coroutine):
    return asyncio.run(coroutine)


class Planner:
    """One Planner process's connections; closing it and opening another simulates a restart."""

    def __init__(self, planning_graph=None):
        self.pool = open_pool(make_conninfo(DATABASE_URL, options=f"-c search_path={SCHEMA}"))
        self.redis = Redis.from_url(REDIS_URL)
        self.store = PlanStore(self.pool)
        self.runner = PlanRunner(self.store, ProgressLog(self.redis), planning_graph or FixtureGraph())

    async def __aenter__(self):
        await self.pool.open(wait=True)
        await self.store.migrate()
        return self

    async def __aexit__(self, *_):
        await self.runner.shutdown()
        await self.redis.aclose()
        await self.pool.close()


def FixtureGraph(hold: asyncio.Event | None = None):
    """The real planning graph with the Tool Service's fixture lookup called in-process instead of over MCP."""
    async def tool(query):
        graph.retrieved.set()
        if hold is not None:
            await hold.wait()
        return fixture_envelope(query, "complete")

    graph = build_planning_graph(tool=tool)
    graph.retrieved = asyncio.Event()
    return graph


def fixture_draft() -> TripDraft:
    payload = json.loads(Path("fixtures/m11-request.json").read_text())
    payload.pop("request_id")
    payload.pop("confirmed_at")
    return TripDraft.model_validate(payload)


async def all_events(progress: ProgressLog, request_id: str, after: int = 0):
    events = []
    while not events or events[-1].kind not in ("result", "error"):
        batch = await progress.read_after(request_id, after, block_ms=5000)
        assert batch, "stream ended without a terminal event"
        events += batch
        after = batch[-1].sequence
    return events


def test_plan_version_reopens_unchanged_after_restart():
    async def scenario():
        async with Planner() as first:
            created = await first.runner.create_draft(fixture_draft())
            await first.runner.confirm(created.request_id)
            events = await all_events(first.runner.progress, created.request_id)
        delivered = events[-1].result
        assert events[-1].kind == "result" and delivered is not None
        assert [item.sequence for item in events] == list(range(1, len(events) + 1))

        async with Planner() as second:
            saved = await second.store.get_plan_version(delivered.plan_version_id)
            outcome = await second.store.request_outcome(created.request_id)
        assert saved is not None and saved.version_number == 1
        assert outcome == ("completed", delivered)
        assert saved.result == delivered
        assert saved.result.alternatives[0].budget_results[0].hard_total.amount == 1620
        assert saved.request.request_id == created.request_id

    run(scenario())


def test_revision_migration_backfills_existing_requests_and_plan_versions():
    schema = "revision_upgrade_test"
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.execute(f"SET search_path TO {schema}")
        conn.execute((MIGRATIONS / "001_requests_and_plan_versions.sql").read_text(), prepare=False)
        conn.execute("CREATE TABLE schema_migrations (name text PRIMARY KEY, applied_at timestamptz DEFAULT now())")
        conn.execute("INSERT INTO schema_migrations (name) VALUES ('001_requests_and_plan_versions.sql')")
        conn.execute("INSERT INTO requests (request_id, draft, status) VALUES ('legacy', %s, 'completed')",
                     (Jsonb({}),))
        conn.execute("INSERT INTO plan_versions (plan_version_id, request_id, version_number, "
                     "execution_mode, result) VALUES ('legacy-plan', 'legacy', 1, 'fixture', %s)", (Jsonb({}),))

    async def upgrade():
        pool = open_pool(make_conninfo(DATABASE_URL, options=f"-c search_path={schema}"))
        await pool.open(wait=True)
        try:
            assert await PlanStore(pool).migrate() == ["002_revisions.sql", "003_failure_outcomes.sql",
                                                      "004_run_owner.sql"]
            async with pool.connection() as conn:
                request_row = await (await conn.execute("SELECT root_request_id, parent_plan_version_id "
                                                        "FROM requests WHERE request_id = 'legacy'")).fetchone()
                plan_row = await (await conn.execute("SELECT version_number, result FROM plan_versions "
                                                     "WHERE plan_version_id = 'legacy-plan'")).fetchone()
            assert request_row == {"root_request_id": "legacy", "parent_plan_version_id": None}
            assert plan_row == {"version_number": 1, "result": {}}
        finally:
            await pool.close()

    try:
        run(upgrade())
    finally:
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_revision_preserves_old_plan_and_numbers_new_version_across_restart(monkeypatch):
    monkeypatch.setenv("PLAN_FRESHNESS_SECONDS", "1")

    async def scenario():
        async with Planner() as first:
            draft = fixture_draft()
            created = await first.runner.create_draft(draft)
            await first.runner.confirm(created.request_id)
            original = (await all_events(first.runner.progress, created.request_id))[-1].result
            revised = draft.model_copy(update={"budgets": ["2500.00"]})
            prepared = await first.runner.create_revision_draft(original.plan_version_id, revised)
            assert prepared.request_id != created.request_id
            await first.runner.confirm(prepared.request_id)
            replacement = (await all_events(first.runner.progress, prepared.request_id))[-1].result

        async with Planner() as restarted:
            old = await restarted.store.get_plan_version(original.plan_version_id)
            new = await restarted.store.get_plan_version(replacement.plan_version_id)
        assert old.version_number == 1 and new.version_number == 2
        assert new.parent_plan_version_id == old.plan_version_id
        assert old.request.budgets == ["1800.00"] and new.request.budgets == ["2500.00"]
        assert old.request.origin == new.request.origin
        assert old.result == original and new.result == replacement
        assert old.result.alternatives[0].candidate_pool_id == new.result.alternatives[0].candidate_pool_id
        assert old.is_stale and old.fresh_until is None  # synthetic evidence has no capture time

    run(scenario())


def test_failure_reason_remains_machine_readable_after_restart():
    from services.common.contracts import ToolEnvelope

    async def missing(query):
        return ToolEnvelope(schema_version=2, status="error", execution_mode=query.execution_mode,
                            payload=None, evidence_refs=[], warnings=["No recorded trip evidence."],
                            error_code="FIXTURE_NOT_AVAILABLE")

    async def scenario():
        async with Planner(build_planning_graph(tool=missing)) as first:
            created = await first.runner.create_draft(fixture_draft())
            await first.runner.confirm(created.request_id)
            terminal = (await all_events(first.runner.progress, created.request_id))[-1]
        async with Planner() as restarted:
            outcome = await restarted.store.request_outcome(created.request_id)
            failure = await restarted.store.request_failure(created.request_id)
        assert terminal.kind == "error" and terminal.error_code == "REQUIRED_EVIDENCE_MISSING"
        assert outcome == ("failed", None)
        assert failure == (terminal.error_code, terminal.message)

    run(scenario())


def test_route_revision_uses_a_different_query_and_pool():
    seen = []

    async def tool(query):
        seen.append(trip_key(query))
        return fixture_envelope(query, "complete")

    async def scenario():
        async with Planner(build_planning_graph(tool=tool)) as planner:
            draft = fixture_draft().model_copy(update={
                "outbound_date": date(2027, 5, 14), "return_date": date(2027, 5, 17),
                "budgets": ["2500.00"],
            })
            created = await planner.runner.create_draft(draft)
            await planner.runner.confirm(created.request_id)
            first = (await all_events(planner.runner.progress, created.request_id))[-1].result
            revised = draft.model_copy(update={"destinations": ["PDX"]})
            prepared = await planner.runner.create_revision_draft(first.plan_version_id, revised)
            await planner.runner.confirm(prepared.request_id)
            second = (await all_events(planner.runner.progress, prepared.request_id))[-1].result
            saved = await planner.store.get_plan_version(second.plan_version_id)
        assert [item["destination"] for item in seen] == ["SEA", "PDX"]
        assert seen[0] != seen[1]
        assert first.alternatives[0].candidate_pool_id != second.alternatives[0].candidate_pool_id
        assert saved.version_number == 2 and saved.request.destinations == ["PDX"]
        assert saved.is_stale and saved.fresh_until is not None  # captured recorded prices are old

    run(scenario())


def test_plan_versions_reject_updates_and_requests_confirm_once():
    async def scenario():
        async with Planner() as planner:
            created = await planner.runner.create_draft(fixture_draft())
            await planner.store.create_request(created.request_id, fixture_draft())
            await planner.runner.confirm(created.request_id)
            events = await all_events(planner.runner.progress, created.request_id)
            with pytest.raises(AlreadyConfirmed):
                await planner.runner.confirm(created.request_id)
            with pytest.raises(AlreadyConfirmed):
                await planner.store.create_request(created.request_id, fixture_draft())
            with pytest.raises(LookupError):
                await planner.runner.confirm(str(uuid4()))
            async with planner.pool.connection() as conn:
                with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
                    await conn.execute("UPDATE plan_versions SET execution_mode = 'live' "
                                       "WHERE plan_version_id = %s", (events[-1].result.plan_version_id,))

    run(scenario())


def test_replay_after_last_event_id_has_no_gaps_or_repeats():
    async def scenario():
        async with Planner() as planner:
            created = await planner.runner.create_draft(fixture_draft())
            await planner.runner.confirm(created.request_id)
            everything = await all_events(planner.runner.progress, created.request_id)
            resumed = await all_events(planner.runner.progress, created.request_id, after=3)
        assert [item.sequence for item in resumed] == [item.sequence for item in everything[3:]]
        assert resumed == everything[3:]

    run(scenario())


def test_shutdown_ends_an_active_run_with_an_interrupted_event():
    async def scenario():
        graph = FixtureGraph(hold=asyncio.Event())
        async with Planner(graph) as planner:
            created = await planner.runner.create_draft(fixture_draft())
            await planner.runner.confirm(created.request_id)
            await asyncio.wait_for(graph.retrieved.wait(), 5)
            await planner.runner.shutdown()
            events = await all_events(planner.runner.progress, created.request_id)
            async with planner.pool.connection() as conn:
                row = await (await conn.execute("SELECT status FROM requests WHERE request_id = %s",
                                                (created.request_id,))).fetchone()
        assert events[-2].status == "failed" and events[-2].stage == "retrieving"
        assert events[-1].kind == "error" and events[-1].error_code == "PLANNING_INTERRUPTED"
        assert row["status"] == "interrupted"

    run(scenario())


def test_startup_closes_a_run_left_planning_by_a_crash():
    async def scenario():
        async with Planner() as crashed:
            created = await crashed.runner.create_draft(fixture_draft())
            # Confirmed in the database, but the process died before its run task could report anything.
            await crashed.store.confirm_request(created.request_id)
        async with Planner() as restarted:
            interrupted = await restarted.runner.recover()
            events = await all_events(restarted.runner.progress, created.request_id)
        assert created.request_id in interrupted
        assert events[-1].error_code == "PLANNING_INTERRUPTED"

    run(scenario())


def test_clarification_wait_survives_a_restart():
    async def extraction(result: ExtractionResult):
        async def extract(**_):
            return ExtractionCall(result=result, model="stub", prompt_version="test",
                                  input_tokens=1, output_tokens=1, latency_ms=0)
        return extract

    async def scenario():
        async with Planner() as first:
            saver = AsyncPostgresSaver(first.pool)
            await saver.setup()
            intake = IntakeService(await extraction(ExtractionResult(
                origin="SFO", destinations=["SEA"], adults=2, rooms=1, budgets=["1800"])), saver)
            asked = await intake.start("SFO to Seattle for two, one room, $1800 synthetic-private-marker",
                                       today=date(2026, 10, 1))
        assert asked.status == "clarification_needed"

        async with Planner() as second:
            intake = IntakeService(await extraction(ExtractionResult(
                outbound_date="2027-04-12", return_date="2027-04-16")), AsyncPostgresSaver(second.pool))
            answered = await intake.reply(asked.request_id, "April 12 to 16, 2027 synthetic-private-marker")
            history = [snapshot async for snapshot in intake.graph.aget_state_history(
                {"configurable": {"thread_id": asked.request_id}})]
        assert answered.status == "awaiting_confirmation"
        assert answered.draft.origin == "SFO" and answered.draft.outbound_date == date(2027, 4, 12)
        assert len(history) > 2
        assert all("synthetic-private-marker" not in repr(snapshot) for snapshot in history)

    run(scenario())


def test_destination_choice_wait_survives_a_restart():
    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(
            origin="SFO", outbound_date="2027-04-12", return_date="2027-04-16", adults=2, rooms=1,
            cost_discovery=True, suggestions_requested=True), model="stub", prompt_version="test",
            input_tokens=1, output_tokens=1, latency_ms=0)

    async def suggest(**_):
        return SuggestionCall(result=SuggestionResult(suggestions=[
            SuggestionProposal(place="Seattle", airport_code="SEA", reason="Waterfront"),
            SuggestionProposal(place="Portland", airport_code="PDX", reason="Parks"),
        ]), model="stub", prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)

    async def scenario():
        async with Planner() as first:
            saver = AsyncPostgresSaver(first.pool)
            await saver.setup()
            intake = IntakeService(extract, saver, suggest=suggest)
            offered = await intake.start("Where should we go?", today=date(2026, 10, 1))
        assert offered.status == "suggestions_offered" and len(offered.suggestions) == 2
        async with Planner() as second:
            intake = IntakeService(extract, AsyncPostgresSaver(second.pool), suggest=suggest)
            restored = await intake.state(offered.request_id)
            selected = await intake.select(offered.request_id, ["SEA", "PDX"])
        assert restored.suggestions == offered.suggestions
        assert selected.status == "awaiting_confirmation" and selected.draft.destinations == ["SEA", "PDX"]

    run(scenario())


def test_no_credential_is_persisted_in_workflow_state(monkeypatch):
    """after a conversation and a full run, no secret value appears in PostgreSQL or Redis."""
    secrets = {"OPENAI_API_KEY": "sk-test-sentinel-openai", "SERPAPI_API_KEY": "serp-test-sentinel",
               "LIVE_MODE_TOKEN": "live-test-sentinel", "LANGFUSE_SECRET_KEY": "sk-lf-test-sentinel"}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)

    async def extract(**_):
        return ExtractionCall(result=ExtractionResult(
            origin="SFO", destinations=["SEA"], outbound_date="2027-04-12", return_date="2027-04-16",
            adults=2, rooms=1, budgets=["1800"]), model="stub", prompt_version="test",
            input_tokens=1, output_tokens=1, latency_ms=0)

    async def scenario():
        async with Planner() as planner:
            saver = AsyncPostgresSaver(planner.pool)
            await saver.setup()
            intake = IntakeService(extract, saver)
            state = await intake.start("SFO to Seattle April 12 to 16 2027, two of us, one room, $1800",
                                       today=date(2026, 10, 1))
            await intake.confirm(state.request_id)
            created = await planner.runner.create_draft(fixture_draft())
            await planner.runner.confirm(created.request_id)
            await all_events(planner.runner.progress, created.request_id)
            async with planner.pool.connection() as conn:
                tables = [row["table_name"] for row in await (await conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = %s", (SCHEMA,))).fetchall()]
                dumped = []
                for table in tables:
                    rows = await (await conn.execute(f'SELECT row_to_json(t)::text AS row FROM "{table}" t')).fetchall()
                    dumped += [row["row"] for row in rows]
            cached = [str(await planner.redis.dump(key)) for key in await planner.redis.keys("*")]
            return tables, "\n".join(dumped + cached)

    tables, persisted = run(scenario())
    assert {"plan_versions", "requests", "checkpoints"} <= set(tables)
    leaked = [name for name, value in secrets.items() if value in persisted]
    assert leaked == [], f"credentials persisted: {leaked}"


def test_retention_deletes_whole_inactive_families_and_old_conversations():
    """families idle past the period go entirely; one recent revision keeps its family."""
    async def scenario():
        async with Planner() as planner:
            await AsyncPostgresSaver(planner.pool).setup()
            async with planner.pool.connection() as conn:
                await conn.execute("TRUNCATE requests, plan_versions, checkpoints, checkpoint_writes, "
                                   "checkpoint_blobs RESTART IDENTITY CASCADE")

                async def family_member(request_id, root, age_days, parent=None, plan=None):
                    await conn.execute(
                        "INSERT INTO requests (request_id, draft, status, created_at, updated_at, root_request_id, "
                        "parent_plan_version_id) VALUES (%s, '{}', 'completed', now() - make_interval(days => %s), "
                        "now() - make_interval(days => %s), %s, %s)", (request_id, age_days, age_days, root, parent))
                    if plan:
                        await conn.execute(
                            "INSERT INTO plan_versions (plan_version_id, request_id, version_number, execution_mode, "
                            "result, created_at) VALUES (%s, %s, 1, 'fixture', '{}', "
                            "now() - make_interval(days => %s))", (plan, request_id, age_days))

                async def thread(thread_id, age_days):
                    ts = (datetime.now(timezone.utc) - timedelta(days=age_days)).isoformat()
                    await conn.execute("INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, checkpoint, "
                                       "metadata) VALUES (%s, '', %s, %s, '{}')",
                                       (thread_id, f"c-{thread_id}", Jsonb({"ts": ts})))

                await family_member("old-root", "old-root", 10, plan="old-v1")
                await family_member("old-revision", "old-root", 9, parent="old-v1", plan="old-v2")
                await family_member("mixed-root", "mixed-root", 10, plan="mixed-v1")
                await family_member("mixed-revision", "mixed-root", 1, parent="mixed-v1", plan="mixed-v2")
                await family_member("recent-root", "recent-root", 1, plan="recent-v1")
                for thread_id, age in (("old-root", 10), ("abandoned-chat", 8), ("recent-chat", 0)):
                    await thread(thread_id, age)

            counts = await planner.store.purge_expired(7)
            async with planner.pool.connection() as conn:
                requests = {row["request_id"] for row in await (await conn.execute(
                    "SELECT request_id FROM requests")).fetchall()}
                plans = {row["plan_version_id"] for row in await (await conn.execute(
                    "SELECT plan_version_id FROM plan_versions")).fetchall()}
                threads = {row["thread_id"] for row in await (await conn.execute(
                    "SELECT DISTINCT thread_id FROM checkpoints")).fetchall()}
            return counts, requests, plans, threads

    counts, requests, plans, threads = run(scenario())
    assert counts == {"requests": 2, "plan_versions": 2, "conversation_threads": 2}
    assert requests == {"mixed-root", "mixed-revision", "recent-root"}
    assert plans == {"mixed-v1", "mixed-v2", "recent-v1"}
    assert threads == {"recent-chat"}

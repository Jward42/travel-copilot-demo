"""Planner-owned relational state in PostgreSQL: requests and immutable plan versions."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from services.common.contracts import ConfirmedTripRequest, PlanResult, SavedPlan, TripDraft
from services.common.freshness import plan_freshness

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"
# Arbitrary constant key so concurrent Planner instances apply migrations one at a time.
RETENTION_LOCK = 7_302_311
MIGRATION_LOCK = 7_310_001


def evidence_times(result: PlanResult) -> list[tuple[datetime, str]]:
    """Each captured price pool and each available forecast, with its freshness class."""
    times = [(item.captured_at, "price") for item in result.alternatives if item.captured_at is not None]
    return times + [(item.weather.evidence_ref.captured_at, "weather") for item in result.alternatives
                    if item.weather.status == "available"]


class AlreadyConfirmed(ValueError):
    pass


def open_pool(database_url: str) -> AsyncConnectionPool:
    # The LangGraph Postgres checkpointer shares this pool and requires these connection settings.
    # No idle connections are kept, so a serverless PostgreSQL such as Neon can scale to zero between requests.
    # Each request holds at most one connection at a time; the pool is sized to the per-instance concurrency.
    max_size = int(os.environ.get("DATABASE_POOL_MAX_SIZE", 10))
    return AsyncConnectionPool(database_url, open=False, min_size=0, max_size=max_size, max_idle=60,
                               kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})


class PlanStore:
    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def migrate(self) -> list[str]:
        applied_now = []
        async with self.pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))
            try:
                await conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                                   "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
                rows = await (await conn.execute("SELECT name FROM schema_migrations")).fetchall()
                applied = {row["name"] for row in rows}
                for path in sorted(MIGRATIONS.glob("*.sql")):
                    if path.name in applied:
                        continue
                    async with conn.transaction():
                        # A migration file holds several statements, which a prepared statement cannot.
                        await conn.execute(path.read_text(), prepare=False)
                        await conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
                    applied_now.append(path.name)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK,))
        return applied_now

    async def purge_expired(self, days: int) -> dict[str, int]:
        """Delete data with no activity for `days`; returns counts by kind.

        A revision family (a root request and every revision of it) is deleted whole once its
        newest request update or plan version is older than the cutoff, so a recent revision
        never loses its parent. LangGraph checkpoints go by their newest checkpoint time,
        which also removes abandoned conversations that never reached a plan.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        async with self.pool.connection() as conn, conn.transaction():
            # With several instances, one sweeps and the others skip this cycle instead of queueing.
            locked = (await (await conn.execute("SELECT pg_try_advisory_xact_lock(%s) AS locked",
                                                (RETENTION_LOCK,))).fetchone())["locked"]
            if not locked:
                return {"requests": 0, "plan_versions": 0, "conversation_threads": 0, "skipped": 1}
            roots = [row["root_request_id"] for row in await (await conn.execute(
                "SELECT r.root_request_id FROM requests r "
                "LEFT JOIN plan_versions p ON p.request_id = r.request_id "
                "GROUP BY r.root_request_id "
                "HAVING max(greatest(r.updated_at, coalesce(p.created_at, r.updated_at))) < %s",
                (cutoff,))).fetchall()]
            ids = [row["request_id"] for row in await (await conn.execute(
                "SELECT request_id FROM requests WHERE root_request_id = ANY(%s)", (roots,))).fetchall()]
            await conn.execute("UPDATE requests SET parent_plan_version_id = NULL WHERE request_id = ANY(%s)", (ids,))
            plans = (await conn.execute("DELETE FROM plan_versions WHERE request_id = ANY(%s)", (ids,))).rowcount
            await conn.execute("DELETE FROM requests WHERE request_id = ANY(%s) AND request_id <> root_request_id",
                               (ids,))
            await conn.execute("DELETE FROM requests WHERE request_id = ANY(%s)", (roots,))
            threads = []
            if (await (await conn.execute("SELECT to_regclass('checkpoints') AS t")).fetchone())["t"]:
                threads = [row["thread_id"] for row in await (await conn.execute(
                    "SELECT thread_id FROM checkpoints GROUP BY thread_id HAVING max(checkpoint->>'ts') < %s",
                    (cutoff.isoformat(),))).fetchall()]
                for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    await conn.execute(f"DELETE FROM {table} WHERE thread_id = ANY(%s)", (threads,))
        return {"requests": len(ids), "plan_versions": plans, "conversation_threads": len(threads)}

    async def applied_migrations(self) -> list[str]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute("SELECT name FROM schema_migrations ORDER BY name")).fetchall()
        return [row["name"] for row in rows]

    async def ping(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1")

    async def create_request(self, request_id: str, draft: TripDraft) -> None:
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "INSERT INTO requests (request_id, root_request_id, draft, status) "
                "VALUES (%s, %s, %s, 'awaiting_confirmation') "
                "ON CONFLICT (request_id) DO UPDATE SET draft = EXCLUDED.draft, updated_at = now() "
                "WHERE requests.status = 'awaiting_confirmation' AND requests.confirmed_at IS NULL "
                "RETURNING 1",
                (request_id, request_id, Jsonb(draft.model_dump(mode="json"))))).fetchone()
        if row is None:
            raise AlreadyConfirmed("request was already confirmed")

    async def create_revision_request(self, source_plan_version_id: str, draft: TripDraft) -> str:
        request_id = str(uuid4())
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "INSERT INTO requests (request_id, root_request_id, parent_plan_version_id, draft, status) "
                "SELECT %s, r.root_request_id, p.plan_version_id, %s, 'awaiting_confirmation' "
                "FROM plan_versions p JOIN requests r ON r.request_id = p.request_id "
                "WHERE p.plan_version_id = %s RETURNING request_id",
                (request_id, Jsonb(draft.model_dump(mode="json")), source_plan_version_id))).fetchone()
        if row is None:
            raise LookupError(source_plan_version_id)
        return request_id

    async def request_outcome(self, request_id: str) -> tuple[str, PlanResult | None] | None:
        """PostgreSQL is authoritative when a progress event was not delivered."""
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT r.status, p.result FROM requests r "
                "LEFT JOIN LATERAL (SELECT result FROM plan_versions "
                "WHERE request_id = r.request_id ORDER BY version_number DESC LIMIT 1) p ON true "
                "WHERE r.request_id = %s", (request_id,))).fetchone()
        if row is None:
            return None
        return row["status"], PlanResult.model_validate(row["result"]) if row["result"] else None

    async def request_failure(self, request_id: str) -> tuple[str | None, str | None] | None:
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT failure_code, failure_message FROM requests WHERE request_id = %s",
                (request_id,))).fetchone()
        return (row["failure_code"], row["failure_message"]) if row else None

    async def confirm_request(self, request_id: str, owner: str | None = None) -> ConfirmedTripRequest:
        """Record the traveler's confirmation once; the row lock makes a second confirmation fail."""
        async with self.pool.connection() as conn, conn.transaction():
            row = await (await conn.execute(
                "SELECT draft, confirmed_at FROM requests WHERE request_id = %s FOR UPDATE",
                (request_id,))).fetchone()
            if row is None:
                raise LookupError(request_id)
            if row["confirmed_at"] is not None:
                raise AlreadyConfirmed("request was already confirmed")
            request = ConfirmedTripRequest.model_validate({
                **row["draft"], "request_id": request_id, "confirmed_at": datetime.now(timezone.utc)})
            await conn.execute(
                "UPDATE requests SET confirmed_request = %s, confirmed_at = %s, status = 'planning', "
                "owner_instance = %s, updated_at = now() WHERE request_id = %s",
                (Jsonb(request.model_dump(mode="json")), request.confirmed_at, owner, request_id))
        return request

    async def save_plan_version(self, result: PlanResult) -> int:
        async with self.pool.connection() as conn, conn.transaction():
            root = await (await conn.execute("SELECT root_request_id FROM requests WHERE request_id = %s",
                                             (result.request_id,))).fetchone()
            if root is None:
                raise LookupError(result.request_id)
            # Lock the common root before the request, including when two sibling revisions finish together.
            await conn.execute("SELECT 1 FROM requests WHERE request_id = %s FOR UPDATE", (root["root_request_id"],))
            current = await (await conn.execute("SELECT status FROM requests WHERE request_id = %s FOR UPDATE",
                                                (result.request_id,))).fetchone()
            if current["status"] != "planning":
                raise AlreadyConfirmed("request is not planning")
            row = await (await conn.execute(
                "SELECT coalesce(max(p.version_number), 0) + 1 AS next FROM plan_versions p "
                "JOIN requests r ON r.request_id = p.request_id WHERE r.root_request_id = %s",
                (root["root_request_id"],))).fetchone()
            await conn.execute(
                "INSERT INTO plan_versions (plan_version_id, request_id, version_number, execution_mode, "
                "result, evidence_captured_at) VALUES (%s, %s, %s, %s, %s, %s)",
                (result.plan_version_id, result.request_id, row["next"], result.execution_mode,
                 Jsonb(result.model_dump(mode="json")), result.oldest_provider_capture_time))
            await conn.execute("UPDATE requests SET status = 'completed', updated_at = now() "
                               "WHERE request_id = %s", (result.request_id,))
        return row["next"]

    async def get_plan_version(self, plan_version_id: str) -> SavedPlan | None:
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT p.plan_version_id, p.request_id, p.version_number, p.created_at, p.result, "
                "p.evidence_captured_at, r.confirmed_request, r.parent_plan_version_id "
                "FROM plan_versions p JOIN requests r USING (request_id) "
                "WHERE p.plan_version_id = %s", (plan_version_id,))).fetchone()
        if row is None:
            return None
        result = PlanResult.model_validate(row["result"])
        until, stale = plan_freshness(evidence_times(result))
        return SavedPlan(schema_version=2, plan_version_id=row["plan_version_id"], request_id=row["request_id"],
                         version_number=row["version_number"], created_at=row["created_at"],
                         parent_plan_version_id=row["parent_plan_version_id"], fresh_until=until,
                         is_stale=stale, request=row["confirmed_request"], result=result)

    async def finish_request(self, request_id: str, status: str,
                             error_code: str | None = None, message: str | None = None) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE requests SET status = %s, failure_code = %s, failure_message = %s, "
                               "updated_at = now() WHERE request_id = %s AND status = 'planning'",
                               (status, error_code, message, request_id))

    async def unfinished_runs(self, min_age_seconds: int = 0) -> list[tuple[str, str | None]]:
        """Requests still planning, with the instance that runs each (None for runs before migration 004).

        `min_age_seconds` leaves out runs confirmed more recently than that.
        """
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT request_id, owner_instance FROM requests WHERE status = 'planning' "
                "AND updated_at <= now() - make_interval(secs => %s)", (min_age_seconds,))).fetchall()
        return [(row["request_id"], row["owner_instance"]) for row in rows]

    async def interrupt(self, request_ids: list[str]) -> list[str]:
        """Mark these runs interrupted if they are still planning; returns the ones changed."""
        if not request_ids:
            return []
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "UPDATE requests SET status = 'interrupted', failure_code = 'PLANNING_INTERRUPTED', "
                "failure_message = 'Planning was interrupted by a service restart; no plan was produced.', "
                "updated_at = now() "
                "WHERE status = 'planning' AND request_id = ANY(%s) RETURNING request_id", (request_ids,))).fetchall()
        return [row["request_id"] for row in rows]

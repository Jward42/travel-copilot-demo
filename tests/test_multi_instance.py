"""Several Planner instances at once: recovery, retention, and per-conversation locking stay safe.

Needs PostgreSQL and Redis (TEST_DATABASE_URL and TEST_REDIS_URL), like the durable-state tests.
"""
import asyncio
import time
from uuid import uuid4

import pytest
from fastapi import HTTPException
from psycopg.conninfo import make_conninfo
from redis.asyncio import Redis

from services.planner.app import api
from services.planner.app.progress import ProgressLog
from services.planner.app.runs import InstanceLiveness, PlanRunner
from services.planner.app.store import RETENTION_LOCK, PlanStore, open_pool
from tests.test_durable_state import DATABASE_URL, REDIS_URL, SCHEMA, FixtureGraph, fixture_draft

pytestmark = pytest.mark.skipif(not (DATABASE_URL and REDIS_URL),
                                reason="set TEST_DATABASE_URL and TEST_REDIS_URL to run")


class Instance:
    """One Planner instance: its own pool, Redis client, heartbeat, and runner."""

    def __init__(self, graph=None):
        self.pool = open_pool(make_conninfo(DATABASE_URL, options=f"-c search_path={SCHEMA}"))
        self.redis = Redis.from_url(REDIS_URL)
        self.store = PlanStore(self.pool)
        self.liveness = InstanceLiveness(self.redis, f"test-{uuid4()}")
        self.runner = PlanRunner(self.store, ProgressLog(self.redis), graph or FixtureGraph(), liveness=self.liveness)

    async def __aenter__(self):
        await self.pool.open(wait=True)
        await self.store.migrate()
        await self.liveness.beat()
        return self

    async def __aexit__(self, *_):
        await self.runner.shutdown()
        await self.liveness.stop()
        await self.redis.aclose()
        await self.pool.close()


async def status(store: PlanStore, request_id: str) -> str:
    return (await store.request_outcome(request_id))[0]


def test_without_a_shared_heartbeat_a_grace_period_protects_a_run_that_just_started(monkeypatch):
    """Instances with a Redis each (the sidecar) see no heartbeat for one another."""
    async def scenario():
        hold = asyncio.Event()
        async with Instance(FixtureGraph(hold)) as first, Instance() as second:
            created = await first.runner.create_draft(fixture_draft())
            await first.runner.confirm(created.request_id)
            await first.runner.graph.retrieved.wait()
            await first.liveness.stop()  # as seen from an instance that cannot read the first one's heartbeat
            monkeypatch.setenv("RUN_RECOVERY_GRACE_SECONDS", "300")
            assert await second.runner.recover(detected="heartbeat") == []
            assert await status(second.store, created.request_id) == "planning"
            monkeypatch.setenv("RUN_RECOVERY_GRACE_SECONDS", "0")
            assert await second.runner.recover(detected="heartbeat") == [created.request_id]
            hold.set()

    asyncio.run(scenario())


def test_a_starting_instance_leaves_a_live_instances_run_and_closes_a_stopped_ones():
    async def scenario():
        hold = asyncio.Event()
        async with Instance(FixtureGraph(hold)) as first, Instance() as second:
            created = await first.runner.create_draft(fixture_draft())
            await first.runner.confirm(created.request_id)
            await first.runner.graph.retrieved.wait()  # the run is mid-flight on the first instance
            assert await second.runner.recover() == []  # its owner has a heartbeat
            assert await status(second.store, created.request_id) == "planning"
            await first.liveness.stop()  # the first instance stops beating, as a crashed one would
            assert await second.runner.recover(detected="heartbeat") == [created.request_id]
            assert await status(second.store, created.request_id) == "interrupted"
            hold.set()

    asyncio.run(scenario())


def test_only_one_instance_sweeps_retention_at_a_time():
    async def scenario():
        async with Instance() as first:
            async with first.pool.connection() as holder:
                await holder.execute("SELECT pg_advisory_lock(%s)", (RETENTION_LOCK,))
                try:
                    assert (await first.store.purge_expired(7)).get("skipped") == 1
                finally:
                    await holder.execute("SELECT pg_advisory_unlock(%s)", (RETENTION_LOCK,))
            assert "skipped" not in await first.store.purge_expired(7)

    asyncio.run(scenario())


def test_a_conversation_lock_held_by_another_instance_is_waited_for_then_refused(monkeypatch):
    async def scenario():
        redis = Redis.from_url(REDIS_URL)
        monkeypatch.setattr(api, "_rate_redis", redis)
        key = "planner:lock:conversation-1"
        try:
            await redis.set(key, "other-instance", px=300)  # another instance is mid-update
            started = time.monotonic()
            async with api.request_lock("conversation-1"):
                assert time.monotonic() - started >= 0.2
                assert await redis.get(key) not in (None, b"other-instance")
            assert await redis.get(key) is None  # released by its holder
            monkeypatch.setattr(api, "REQUEST_LOCK_MS", 200)
            await redis.set(key, "other-instance", px=5_000)
            with pytest.raises(HTTPException) as refused:
                async with api.request_lock("conversation-1"):
                    pass
            assert refused.value.status_code == 409
            assert await redis.get(key) == b"other-instance"  # never released by a non-holder
        finally:
            await redis.delete(key)
            await redis.aclose()

    asyncio.run(scenario())

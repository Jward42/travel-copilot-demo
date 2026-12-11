"""Spending limits and live retrieval with a mocked provider; no paid call is ever made."""
import asyncio
import os
from decimal import Decimal

import httpx
import pytest
from redis.asyncio import Redis

from services.common.spend import FORCE_FIXTURE_KEY, LEDGER_KEY, Limits, SpendGuard
from services.tools.app.retrieval import LiveRetriever
from tests.test_serpapi import FLIGHTS, HOTELS, QUERY

REDIS_URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="set TEST_REDIS_URL to run")
LIMITS = Limits(run_provider_calls=4, daily_provider_calls=40, daily_soft_usd=Decimal("0.05"),
                daily_hard_usd=Decimal("0.10"), provider_call_usd=Decimal("0.02"))


def run(coroutine):
    return asyncio.run(coroutine)


async def fresh_redis() -> Redis:
    redis = Redis.from_url(REDIS_URL)
    await redis.flushdb()
    return redis


def test_counters_fail_closed_when_redis_is_unreachable():
    async def scenario():
        guard = SpendGuard(Redis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.2), LIMITS)
        assert await guard.reserve_provider_call("r1") == "COUNTER_UNAVAILABLE"
        assert await guard.reserve_model_call("r1") == "COUNTER_UNAVAILABLE"
        assert await guard.state() == ("degraded", "COUNTER_UNAVAILABLE")

    run(scenario())


@needs_redis
def test_a_missing_ledger_blocks_paid_calls_instead_of_reopening_the_allowance():
    async def scenario():
        redis = await fresh_redis()
        guard = SpendGuard(redis, LIMITS)
        assert await guard.reserve_provider_call("r1") == "NO_LEDGER"
        assert await guard.state() == ("degraded", "SPEND_LEDGER_MISSING")
        await redis.set(LEDGER_KEY, "initialized")
        assert await guard.reserve_provider_call("r1") == "OK"
        await redis.aclose()

    run(scenario())


@needs_redis
def test_run_and_daily_ceilings_refuse_the_next_call_and_degrade_then_refuse_new_runs():
    async def scenario():
        redis = await fresh_redis()
        await redis.set(LEDGER_KEY, "initialized")
        guard = SpendGuard(redis, LIMITS)
        assert [await guard.reserve_provider_call("r1") for _ in range(5)] == ["OK"] * 4 + ["RUN_LIMIT"]
        assert await guard.state() == ("degraded", "DAILY_SOFT_LIMIT")  # 0.08 spent, soft 0.05
        assert await guard.reserve_provider_call("r2") == "OK"  # 0.10 reached exactly
        assert await guard.reserve_provider_call("r2") == "DAILY_SPEND_LIMIT"
        assert await guard.state() == ("refusing", "DAILY_SPEND_LIMIT")
        await redis.set(FORCE_FIXTURE_KEY, "1")
        assert await guard.state() == ("degraded", "OPERATOR_FIXTURE_ONLY")
        await redis.aclose()

    run(scenario())


@needs_redis
def test_live_retrieval_caches_results_and_stops_at_the_limit_without_calling():
    calls = []

    def provider(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params["engine"])
        assert request.url.params["api_key"] == "test-key"
        return httpx.Response(200, json=FLIGHTS if request.url.params["engine"] == "google_flights" else HOTELS)

    async def scenario():
        redis = await fresh_redis()
        await redis.set(LEDGER_KEY, "initialized")
        guard = SpendGuard(redis, LIMITS)
        http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
        live = LiveRetriever(redis, guard, "test-key", http)
        first = await live.retrieve(QUERY)
        assert first.status == "ok" and first.execution_mode == "live" and first.usage.provider_calls == 2
        assert {item.quote.scope_evidence for item in first.payload.flights} == {"inferred"}
        second = await live.retrieve(QUERY.model_copy(update={"request_id": "r2"}))
        assert second.usage.provider_calls == 0 and second.usage.cache_hits == 2
        assert second.payload == first.payload and len(calls) == 2
        # A cold cache with the daily ceiling reached: the provider is not called.
        await redis.delete(*await redis.keys("provider:*"))
        await redis.incrby(next(iter(await redis.keys("spend:day:*:usd_micros"))), 10**9)
        third = await live.retrieve(QUERY.model_copy(update={"request_id": "r3"}))
        assert third.error_code == "PROVIDER_LIMIT_REACHED" and len(calls) == 2
        await http.aclose()
        await redis.aclose()

    run(scenario())

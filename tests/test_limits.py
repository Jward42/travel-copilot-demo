"""M3.3 limits: per-address rate limit, per-run token ceiling, and one usage record per run."""
import asyncio
import os
import re
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackHandler
from redis.asyncio import Redis

from services.common.spend import LEDGER_KEY, Limits, SpendGuard
from services.planner.app import api, runs
from services.planner.app.graph import build_planning_graph
from services.planner.app.observability import record_run_usage
from services.planner.app.rate_limit import RateLimit, client_address, retry_after
from services.tools.app.retrieval import fixture_envelope
from tests.test_conversation_api import RecordingRunner
from tests.test_domain import request

REDIS_URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="set TEST_REDIS_URL to run")


class CountingRedis:
    def __init__(self, fail=False):
        self.counts, self.fail = {}, fail

    async def incr(self, key):
        if self.fail:
            raise ConnectionError("cache down")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key, seconds):
        return True


def _request(forwarded=None, peer="10.0.0.9"):
    headers = {"x-forwarded-for": forwarded} if forwarded else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=peer))


def test_only_the_address_a_trusted_proxy_appended_is_used():
    assert client_address(_request("1.1.1.1, 203.0.113.7"), 1) == "203.0.113.7"  # leftmost is client-written
    assert client_address(_request("1.1.1.1, 203.0.113.7"), 0) == "10.0.0.9"  # no proxy trusted locally
    assert client_address(_request(), 1) == "10.0.0.9"


def test_the_window_refuses_after_the_limit_and_reopens_in_the_next_window():
    redis, limit = CountingRedis(), RateLimit(requests=2, window_seconds=600)

    async def scenario():
        now = 1_800_000_200.0  # 200 s into a 600 s window
        first = [await retry_after(redis, "a", limit, now) for _ in range(3)]
        other = await retry_after(redis, "b", limit, now)
        later = await retry_after(redis, "a", limit, now + 400)
        return first, other, later

    first, other, later = asyncio.run(scenario())
    assert first == [None, None, 400] and other is None and later is None
    assert all(re.fullmatch(r"rate:[0-9a-f]{16}:\d+", key) for key in redis.counts)  # addresses are hashed


def test_a_lost_rate_counter_fails_open_because_spend_reservations_fail_closed():
    assert asyncio.run(retry_after(CountingRedis(fail=True), "a", RateLimit(requests=0))) is None


def test_every_post_counts_and_the_refusal_is_readable_by_the_browser(monkeypatch):
    monkeypatch.setattr(api, "_rate_redis", CountingRedis())
    monkeypatch.setattr(api, "RATE_LIMIT", RateLimit(requests=2, window_seconds=600))
    api._runner = RecordingRunner()
    client = TestClient(api.app, raise_server_exceptions=False)
    origin = {"Origin": "http://localhost:3000"}
    assert client.get("/healthz", headers=origin).status_code == 200  # reads are not counted
    statuses = [client.post("/requests/r1/confirm", headers=origin).status_code for _ in range(3)]
    refused = client.post("/conversations", json={"message": "SFO to SEA"}, headers=origin)
    assert 429 not in statuses[:2] and statuses[2] == 429 and refused.status_code == 429
    assert "Too many requests" in refused.json()["detail"] and int(refused.headers["Retry-After"]) > 0
    assert refused.headers["access-control-allow-origin"] == "http://localhost:3000"


@needs_redis
def test_a_run_stops_calling_models_at_its_token_ceiling_and_reports_its_usage():
    async def scenario():
        redis = Redis.from_url(REDIS_URL)
        await redis.flushdb()
        await redis.set(LEDGER_KEY, "initialized")
        guard = SpendGuard(redis, Limits(run_model_tokens=40_000, provider_call_usd=Decimal("0.02")))
        assert await guard.reserve_model_call("r1") == "OK"
        await guard.record_model_cost(30_000, 5_000, "openai:gpt-5.4-mini", "r1")
        assert await guard.reserve_model_call("r1") == "OK"  # 35,000 used: below the ceiling
        await guard.record_model_cost(4_000, 1_000, "openai:gpt-5.4-mini", "r1")
        assert await guard.reserve_model_call("r1") == "RUN_TOKEN_LIMIT"
        assert await guard.reserve_model_call("r2") == "OK"  # another request is unaffected
        assert await guard.reserve_provider_call("r1") == "OK"
        usage = await guard.run_usage("r1")
        await redis.aclose()
        return usage, await SpendGuard(Redis.from_url(REDIS_URL)).month_provider_calls()

    usage, month_calls = asyncio.run(scenario())
    assert usage["model_calls"] == 2 and usage["model_tokens"] == 40_000 and usage["provider_calls"] == 1
    assert usage["cost_status"] == "estimated" and usage["estimated_provider_cost_usd"] == "0.02"
    # gpt-5.4-mini: 34,000 input at 0.75 and 6,000 output at 4.50 per million tokens.
    assert usage["estimated_model_cost_usd"] == "0.0525" and usage["estimated_total_cost_usd"] == "0.0725"
    assert month_calls == 1


def test_each_run_records_duration_outcome_and_usage(monkeypatch):
    class Store:
        async def save_plan_version(self, result):
            return 1

    class Progress:
        async def emit(self, *_args, **_kwargs):
            return None

    class Guard:
        async def run_usage(self, request_id):
            return {"model_calls": 1, "cost_status": "estimated"}

    logged = []
    monkeypatch.setattr(runs, "event", lambda service, node, request_id, trace_id, **fields: logged.append(
        (node, fields)))
    monkeypatch.setattr(runs, "tracing_config", lambda *args, **kwargs: {"metadata": {"langfuse_session_id": "r1"}})

    async def tool(query):
        return fixture_envelope(query, "complete")

    runner = runs.PlanRunner(Store(), Progress(), build_planning_graph(tool=tool), Guard())
    asyncio.run(runner._run(request(), "fixture", []))
    usage = [fields for node, fields in logged if node == "run_usage"]
    assert len(usage) == 1 and usage[0]["outcome"] == "delivered" and usage[0]["execution_mode"] == "fixture"
    assert usage[0]["duration_ms"] >= 0 and usage[0]["cost_status"] == "estimated"


def test_recording_usage_survives_a_trace_store_failure():
    class Broken(AsyncCallbackHandler):
        raise_error = True

        async def on_chain_start(self, *args, **kwargs):
            raise ConnectionError("Langfuse unavailable")

    asyncio.run(record_run_usage({"metadata": {}, "callbacks": [Broken()]}, {"outcome": "delivered"}))

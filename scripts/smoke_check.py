"""Post-deployment smoke check of a Planner (and its private Tool Service) in fixture mode.

    uv run --no-sync python -m scripts.smoke_check --base-url https://<planner> [--tool-url https://<tool-service>]

No SerpAPI search is made. The check costs one extraction and one explanation model call.
It verifies health and readiness, one chat turn, a recorded two-destination plan (both
destinations priced, the hostel flagged, the explanation passing the deterministic check,
weather labeled), reopening the saved plan, and, with --tool-url, that the Tool Service
refuses a caller without the Planner's identity. It checks that every migration in the
repository is applied. With --verify-kill-switch (needs REDIS_URL for the hosted Redis and
LIVE_MODE_TOKEN) it turns the operator fixture-only switch on, confirms that a live-token
request is served from fixtures, and restores the switch. With Langfuse keys in the environment it
also waits for that run's trace in the `production` environment, so lost observability
fails the check instead of looking like a quiet night. It prints one JSON line per check and
exits non-zero if any check fails.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import httpx
from pathlib import Path

from services.common.contracts import PlanResult
from services.common.env import load_env
from services.planner.app.explain import check_explanation

TRIP = {"schema_version": 2, "origin": "SFO", "destinations": ["SEA", "PDX"], "outbound_date": "2027-05-14",
        "return_date": "2027-05-17", "adults": 2, "rooms": 1, "currency": "USD", "budgets": [],
        "preference_order": ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price", "stable_option_id"]}


def stream_result(client: httpx.Client, base: str, request_id: str) -> dict:
    with client.stream("GET", f"{base}/requests/{request_id}/events") as events:
        for line in events.iter_lines():
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if event["kind"] in ("result", "error"):
                    return event
    raise RuntimeError("the progress stream ended without a terminal event")


def trace_arrived(request_id: str, environment: str, wait_seconds: int = 90) -> bool:
    """Poll Langfuse for the planning run's usage record (ingestion takes seconds to a minute)."""
    host = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
    auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])
    since = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        found = httpx.get(f"{host}/api/public/v2/observations", auth=auth, timeout=30, params={
            "fromStartTime": since, "name": "run_usage", "environment": environment, "limit": 200,
            "fields": "core,basic"})
        # Langfuse moves the LangChain session metadata into the observation's sessionId.
        if found.status_code == 200 and any(item.get("sessionId") == request_id for item in found.json()["data"]):
            return True
        time.sleep(10)
    return False


def verify_kill_switch(client: httpx.Client, base: str) -> bool:
    """With the operator switch on, a request carrying the live token must be served from fixtures."""
    from redis import Redis

    from services.common.spend import FORCE_FIXTURE_KEY

    redis = Redis.from_url(os.environ["REDIS_URL"])
    already_on = bool(redis.exists(FORCE_FIXTURE_KEY))
    redis.set(FORCE_FIXTURE_KEY, "1")
    try:
        request_id = client.post(f"{base}/requests", json=TRIP).json()["request_id"]
        confirmed = client.post(f"{base}/requests/{request_id}/confirm",
                                headers={"X-Live-Mode-Token": os.environ["LIVE_MODE_TOKEN"]})
        stream_result(client, base, request_id)  # let the fixture run finish before restoring the switch
        return confirmed.status_code == 200 and confirmed.json()["execution_mode"] == "fixture"
    finally:
        if not already_on:
            redis.delete(FORCE_FIXTURE_KEY)
        redis.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tool-url", default=None, help="the private Tool Service URL; it must refuse this caller")
    parser.add_argument("--verify-kill-switch", action="store_true",
                        help="briefly turn on the fixture-only switch and confirm live requests degrade")
    parser.add_argument("--trace-environment", default="production",
                        help="Langfuse environment the hosted Planner traces into")
    args = parser.parse_args()
    load_env()
    base = args.base_url.rstrip("/")
    results = []

    def check(name: str, passed: bool, **detail) -> None:
        results.append(passed)
        print(json.dumps({"check": name, "passed": passed, **detail}))

    with httpx.Client(timeout=120) as client:
        check("health", client.get(f"{base}/health").status_code == 200)
        ready = client.get(f"{base}/ready")
        check("ready", ready.status_code == 200 and ready.json().get("status") == "ready",
              postgres=ready.json().get("postgres"), redis=ready.json().get("redis"))
        expected = sorted(path.name for path in Path("services/planner/migrations").glob("*.sql"))
        check("migrations_current", ready.json().get("migrations") == expected, expected=len(expected),
              applied=len(ready.json().get("migrations") or []))

        started = time.perf_counter()
        turn = client.post(f"{base}/conversations", json={
            "message": "Two of us from SFO to Seattle May 14 to 17 2027, one room, budget $1,400."})
        state = turn.json() if turn.status_code == 200 else {}
        check("chat_turn", state.get("status") == "awaiting_confirmation",
              status_code=turn.status_code, seconds=round(time.perf_counter() - started, 1))

        started = time.perf_counter()
        request_id = client.post(f"{base}/requests", json=TRIP).json()["request_id"]
        client.post(f"{base}/requests/{request_id}/confirm").raise_for_status()
        event = stream_result(client, base, request_id)
        seconds = round(time.perf_counter() - started, 1)
        if event["kind"] != "result":
            check("fixture_plan", False, error=event.get("error_code"), seconds=seconds)
            return 1
        plan = PlanResult.model_validate(event["result"])
        lowest = {item.destination: item.cost_discovery.lowest for item in plan.alternatives}
        check("fixture_plan", plan.outcome == "delivered" and all(lowest.values()), seconds=seconds,
              totals={place: str(item.total.amount) for place, item in lowest.items() if item})
        check("hostel_flagged", lowest["SEA"] is not None and lowest["SEA"].stay_flags == ["HOSTEL"])
        check("explanation_checked", plan.explanation is not None and not check_explanation(plan.explanation.text, plan),
              source=plan.explanation.source if plan.explanation else None)
        check("weather_labeled", all(item.weather.status == "available" or item.weather.reason_code
                                     for item in plan.alternatives),
              reasons=[item.weather.reason_code for item in plan.alternatives])

        if args.verify_kill_switch:
            check("kill_switch", verify_kill_switch(client, base))

        reopened = client.get(f"{base}/plans/{plan.plan_version_id}")
        check("plan_reopens", reopened.status_code == 200 and reopened.json()["result"]["plan_version_id"]
              == plan.plan_version_id)

    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        check("trace_recorded", trace_arrived(request_id, args.trace_environment),
              environment=args.trace_environment)
    else:
        check("trace_recorded", False, reason="unverified: Langfuse keys are not set")
    if args.tool_url:
        refused = httpx.post(f"{args.tool_url.rstrip('/')}/mcp", timeout=30)
        check("tool_service_private", refused.status_code in (401, 403), status_code=refused.status_code)
    print(json.dumps({"summary": f"{sum(results)}/{len(results)} checks passed"}))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

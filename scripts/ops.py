"""Operator controls for live mode: spend ledger, fixture-only switch, and today's usage.

    uv run --no-sync python -m scripts.ops init-ledger
    uv run --no-sync python -m scripts.ops force-fixture on|off
    uv run --no-sync python -m scripts.ops usage
    uv run --no-sync python -m scripts.ops reconcile

Changes take effect on the next run without a redeploy. `reconcile`
compares this month's SerpAPI searches as billed by SerpAPI with the searches the
app counted; the account endpoint itself does not use a search.
"""
import argparse
import asyncio
import json
import os
from datetime import datetime, timezone

import httpx

from redis.asyncio import Redis

from services.common.env import load_env
from services.common.spend import FORCE_FIXTURE_KEY, LEDGER_KEY, SpendGuard


async def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-ledger", help="allow paid calls; run once per Redis instance and after any data loss")
    switch = sub.add_parser("force-fixture", help="force every run to fixture data")
    switch.add_argument("state", choices=("on", "off"))
    sub.add_parser("usage")
    sub.add_parser("reconcile", help="compare SerpAPI's billed searches with the app's counter for this month")
    args = parser.parse_args()
    load_env()
    redis = Redis.from_url(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"))
    try:
        if args.command == "init-ledger":
            created = await redis.set(LEDGER_KEY, datetime.now(timezone.utc).isoformat(), nx=True)
            print("ledger initialized" if created else "ledger already present")
        elif args.command == "force-fixture":
            if args.state == "on":
                await redis.set(FORCE_FIXTURE_KEY, "1")
            else:
                await redis.delete(FORCE_FIXTURE_KEY)
            print(f"fixture-only switch {args.state}")
        elif args.command == "reconcile":
            print(json.dumps(await reconcile(SpendGuard(redis)), indent=2))
            return
        print(json.dumps({**await SpendGuard(redis).usage(),
                          "state": (await SpendGuard(redis).state())[0]}, indent=2))
    finally:
        await redis.aclose()


async def reconcile(guard: SpendGuard) -> dict:
    """Actual provider usage next to the app's estimate; a gap means searches outside counted live runs."""
    key = os.environ.get("SERPAPI_API_KEY") or os.environ.get("serp_api_token")
    if not key:
        return {"error": "SERPAPI_API_KEY is not set"}
    async with httpx.AsyncClient(timeout=30) as http:
        account = (await http.get("https://serpapi.com/account.json", params={"api_key": key})).json()
    counted = await guard.month_provider_calls()
    billed = account.get("this_month_usage")
    return {
        "month": datetime.now(timezone.utc).strftime("%Y-%m"),
        "serpapi_plan": account.get("plan_name"),
        "serpapi_searches_billed_this_month": billed,
        "serpapi_searches_left": account.get("total_searches_left"),
        "app_counted_live_searches": counted,
        "uncounted_searches": None if billed is None else billed - counted,
        "estimated_provider_cost_usd": str(guard.limits.provider_call_usd * counted),
        "note": "Uncounted searches come from fixture captures, evals, or other clients sharing the key; "
                "SerpAPI's month may follow the account's billing cycle rather than the calendar month.",
    }


if __name__ == "__main__":
    asyncio.run(main())

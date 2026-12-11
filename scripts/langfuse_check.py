"""Check the Langfuse integration through the current public APIs (no legacy endpoints).

    uv run --no-sync python -m scripts.langfuse_check [--hours 24]

Reports recent eval experiments (`/api/public/experiments`), whether recent model
generations link a managed prompt and carry usage and cost (`/api/public/v2/observations`),
and recent scores by name (scores v3). Organizations created on or after 2026-09-16 cannot
use the legacy trace, session, dataset-run, and v2 score endpoints.
"""
import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx

from services.common.env import load_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--environment", default="production",
                        help="Langfuse tracing environment whose planning runs are counted")
    parser.add_argument("--max-fallback-rate", type=float, default=None,
                        help="exit non-zero when more than this share of planning runs fell back to the template")
    args = parser.parse_args()
    load_env()
    from langfuse import Langfuse

    since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    client = Langfuse()
    experiments = client.api.experiments.list(from_start_time=since, limit=20).data
    host = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
    response = httpx.get(f"{host}/api/public/v2/observations", timeout=60,
                         auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
                         params={"fromStartTime": since.isoformat(), "type": "GENERATION", "limit": 500,
                                 "fields": "core,basic,prompt,model,usage"})
    response.raise_for_status()
    generations = response.json()["data"]
    scores = client.api.scores_v3.get_many_v3(from_timestamp=since, limit=100).data

    def named(name: str) -> list[dict]:
        """Observations with this name in the chosen environment (local and eval traces are separate)."""
        found = httpx.get(f"{host}/api/public/v2/observations", timeout=60,
                          auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
                          params={"fromStartTime": since.isoformat(), "name": name, "environment": args.environment,
                                  "limit": 1000, "fields": "core,metadata"})
        found.raise_for_status()
        return found.json()["data"]

    plans = len(named("plan"))
    # attempts == 0 means no explanation model was configured (template by design), not a failed answer.
    fallbacks = sum(((item.get("metadata") or {}).get("attempts") or 0) > 0 for item in named("explanation_fallback"))
    report = {
        "since": since.isoformat(timespec="seconds"),
        "experiments": [{"name": item.name, "items": item.item_count, "started": str(item.start_time)[:19]}
                        for item in experiments],
        "generations": {
            "total": len(generations),
            "linked_to_managed_prompt": sum(bool(item.get("promptName")) for item in generations),
            "with_usage": sum(bool(item.get("usageDetails")) for item in generations),
            "with_cost": sum((item.get("totalCost") or 0) > 0 for item in generations),
            "by_prompt": dict(Counter(f"{item.get('promptName')} v{item.get('promptVersion')}"
                                      for item in generations if item.get("promptName"))),
        },
        "scores_by_name": dict(Counter(item.name for item in scores)),
        "environment": args.environment,
        "planning_runs": plans,
        "explanation_fallbacks": fallbacks,
        "fallback_rate": round(fallbacks / plans, 3) if plans else None,
    }
    print(json.dumps(report, indent=2))
    if args.max_fallback_rate is not None and plans and fallbacks / plans > args.max_fallback_rate:
        raise SystemExit(f"GATE FAILED: {fallbacks} of {plans} planning runs fell back to the template "
                         f"(above {args.max_fallback_rate})")


if __name__ == "__main__":
    main()

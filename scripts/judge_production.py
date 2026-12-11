"""Nightly online evaluation: judge a bounded sample of recent production plans.

    uv run --no-sync python -m scripts.judge_production --hours 24 --max-plans 10 \\
        --judge openai:gpt-4.1-mini --min-grounding 0.8

1. Finds recent planning runs in the Langfuse `production` environment and takes their plan
   version identifiers, newest first, at most --max-plans.
2. Reopens each plan from the hosted Planner's public API (`GET /plans/{id}`), so the plan is the
   validated, saved version rather than a trace's serialization. Plans past retention are skipped.
3. Re-runs the deterministic explanation check, and judges model-written explanations with the same
   DeepEval rubric as the frozen eval (grounding, usefulness, trade-off clarity).
4. Writes each score to Langfuse on the run's session (`online_*`), so production quality appears
   beside the traces and the travelers' own ratings.

The job fails when any delivered explanation fails the deterministic check, or when the mean judged
grounding falls below --min-grounding. A day with no production plan passes and says so.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from statistics import mean

import httpx

from services.common.contracts import SavedPlan
from services.common.env import load_env
from services.planner.app.explain import check_explanation

HOSTED_PLANNER = os.environ.get("PLANNER_URL", "http://127.0.0.1:8000")
JUDGE_TIMEOUT_SECONDS = 180


def plan_ids(observations: list[dict], limit: int) -> list[str]:
    """Plan version ids from planning-run observations, newest first, without repeats."""
    ordered = sorted(observations, key=lambda item: item.get("startTime") or "", reverse=True)
    found: list[str] = []
    for item in ordered:
        output = item.get("output")
        try:
            output = json.loads(output) if isinstance(output, str) else output
            plan_version_id = output["result"]["plan_version_id"]
        except (TypeError, KeyError, ValueError):
            continue  # a run that stopped before a plan, or an output too large to keep
        if isinstance(plan_version_id, str) and plan_version_id not in found:
            found.append(plan_version_id)
        if len(found) == limit:
            break
    return found


def gate(results: list[dict], min_grounding: float) -> list[str]:
    """Failure reasons for the job; empty means it passes."""
    failures = [f"{item['plan_version_id']}: {item['violations']}" for item in results if item["violations"]]
    grounding = [item["scores"]["grounding"] for item in results
                 if item.get("scores") and item["scores"].get("grounding") is not None]
    if grounding and mean(grounding) < min_grounding:
        failures.append(f"mean judged grounding {mean(grounding):.2f} is below {min_grounding}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--max-plans", type=int, default=10)
    parser.add_argument("--judge", default="openai:gpt-4.1-mini")
    parser.add_argument("--min-grounding", type=float, default=0.8)
    parser.add_argument("--planner-url", default=os.environ.get("PLANNER_URL", HOSTED_PLANNER))
    args = parser.parse_args()
    load_env()
    from scripts.run_explanation_eval import judge
    from services.planner.app.observability import flush, langfuse_client

    host = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
    auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])
    since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    response = httpx.get(f"{host}/api/public/v2/observations", auth=auth, timeout=60, params={
        "fromStartTime": since.isoformat(), "name": "plan", "environment": "production", "limit": 200,
        "fields": "core,basic,io"})
    response.raise_for_status()
    ids = plan_ids(response.json()["data"], args.max_plans)
    client = langfuse_client()
    results, skipped = [], []
    for plan_version_id in ids:
        reply = httpx.get(f"{args.planner_url}/plans/{plan_version_id}", timeout=60)
        if reply.status_code != 200:
            skipped.append(plan_version_id)  # past retention, or not saved
            continue
        saved = SavedPlan.model_validate(reply.json())
        plan, explanation = saved.result, saved.result.explanation
        entry = {"plan_version_id": plan_version_id, "session_id": saved.request_id,
                 "source": explanation.source if explanation else None, "violations": [], "scores": None}
        if explanation is not None:
            entry["violations"] = check_explanation(explanation.text, plan)
            if explanation.source == "model":
                pool = ThreadPoolExecutor(max_workers=1)
                try:
                    entry["scores"] = pool.submit(judge, {}, plan, explanation.text, args.judge).result(
                        timeout=JUDGE_TIMEOUT_SECONDS)
                except Exception as exc:
                    entry["judge_error"] = type(exc).__name__
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
        if client is not None:
            for name, value in (entry["scores"] or {}).items():
                if value is not None:
                    client.create_score(name=f"online_{name}", value=float(value), data_type="NUMERIC",
                                        session_id=saved.request_id, comment=f"plan {plan_version_id}",
                                        metadata={"judge": args.judge, "plan_version_id": plan_version_id})
            client.create_score(name="online_check_passed", value=0.0 if entry["violations"] else 1.0,
                                data_type="BOOLEAN", session_id=saved.request_id,
                                metadata={"plan_version_id": plan_version_id})
        results.append(entry)
    flush()
    failures = gate(results, args.min_grounding)
    print(json.dumps({"since": since.isoformat(timespec="seconds"), "planning_runs_sampled": len(ids),
                      "judged": sum(bool(item["scores"]) for item in results), "skipped": skipped,
                      "template_explanations": sum(item["source"] == "template" for item in results),
                      "results": results, "failures": failures}, indent=2))
    if not ids:
        print("No production plan in the window; nothing to judge.")
    if failures:
        print("GATE FAILED: " + "; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

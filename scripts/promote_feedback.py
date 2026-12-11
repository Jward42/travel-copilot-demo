"""Promote reviewed "not helpful" plans into the frozen explanation regression set.

    uv run --no-sync python -m scripts.promote_feedback --list
    uv run --no-sync python -m scripts.promote_feedback --item feedback-<plan_version_id> --reason "..."

Reads items from the Langfuse `plan-feedback-review` dataset (filled by the Planner when a traveler
rates a plan "not helpful") and appends the plan, without its explanation, to
`evals/explanation/feedback_plans.jsonl`. The nightly explanation eval then explains every promoted
plan with the candidate or production prompt, so a fixed complaint stays fixed. A reviewer must
give the reason; promotion is a human decision, and the file change goes through a normal PR.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from services.common.contracts import PlanResult
from services.common.env import load_env

FEEDBACK_PLANS = Path("evals/explanation/feedback_plans.jsonl")
DATASET = "plan-feedback-review"


def load_promoted(path: Path = FEEDBACK_PLANS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def promoted_case(item, reason: str, now: datetime) -> dict:
    """A frozen-set case from a review item: the plan as delivered, minus its explanation."""
    plan = PlanResult.model_validate(item.input["plan"]).model_copy(update={"explanation": None})
    return {"id": item.id, "plan": plan.model_dump(mode="json"),
            "provenance": {"kind": "production_feedback", "source": f"Langfuse {DATASET} item {item.id}",
                           "session_id": (item.metadata or {}).get("session_id"),
                           "promoted_at": now.isoformat(timespec="seconds"), "reason": reason}}


def promote(items, reason: str, path: Path = FEEDBACK_PLANS, now: datetime | None = None) -> list[str]:
    """Append each item not already promoted; returns the ids added."""
    known = {case["id"] for case in load_promoted(path)}
    added = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for item in items:
            if item.id in known:
                continue
            out.write(json.dumps(promoted_case(item, reason, now or datetime.now(timezone.utc))) + "\n")
            added.append(item.id)
    return added


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="list review items and whether each is promoted")
    parser.add_argument("--item", action="append", default=[], help="review item id to promote (repeatable)")
    parser.add_argument("--reason", help="why this plan belongs in the regression set (required to promote)")
    args = parser.parse_args()
    load_env()
    from services.planner.app.observability import langfuse_client

    client = langfuse_client()
    if client is None:
        raise SystemExit("Langfuse is not configured.")
    items = {item.id: item for item in client.get_dataset(DATASET).items}
    if args.list:
        known = {case["id"] for case in load_promoted()}
        for item in items.values():
            meta = item.metadata or {}
            print(f"{item.id}  session={meta.get('session_id')}  source={meta.get('explanation_source')}  "
                  f"promoted={item.id in known}")
        return
    if not args.item or not args.reason:
        raise SystemExit("Give --item and --reason to promote, or --list.")
    missing = [item_id for item_id in args.item if item_id not in items]
    if missing:
        raise SystemExit(f"Unknown review items: {', '.join(missing)}")
    added = promote([items[item_id] for item_id in args.item], args.reason)
    print(f"promoted {len(added)}: {', '.join(added) or 'none (already promoted)'}; review and commit {FEEDBACK_PLANS}")


if __name__ == "__main__":
    main()

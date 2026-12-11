"""Nightly report: what travelers asked for that the comparison could not do, without what they typed.

    uv run --no-sync python -m scripts.unmet_report --hours 24 [--environment production]

Reads two observation names from Langfuse in the chosen environment:

- `unmet_request`: one per unsupported item when a conversation first raises it, and one more when
  the traveler accepts the supported alternative. Each carries only kind, strength, stage, whether
  it blocked the search, and whether it was accepted (`UNMET_FIELDS` in observability.py).
- `clarify_reply`: the outcome category of each model-phrased clarification reply, with the fixed issue
  codes it asked about, so conversations asked the same question again can be counted.

It prints counts by kind, how often the clarification reply fell back to code-written text, and how
many conversations were asked the same open questions on consecutive turns (a loop). It
makes no model or provider call and never fails the job on its numbers; it is a report, not a gate.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import httpx

from services.common.env import load_env

KINDS_ORDER = ("blocked", "required", "preferred", "unclear", "accepted")


def summarize(unmet: list[dict], clarify: list[dict]) -> dict:
    """Counts only; any field outside the fixed record is ignored, so no text can reach the report."""
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for item in unmet:
        meta = item.get("metadata") or {}
        kind = meta.get("kind")
        if not isinstance(kind, str):
            continue
        counts = by_kind[kind]
        if meta.get("stage") == "accepted":
            counts["accepted"] += 1
            continue
        counts["raised"] += 1
        if meta.get("strength") in ("required", "preferred", "unclear"):
            counts[meta["strength"]] += 1
        if meta.get("blocked") is True:
            counts["blocked"] += 1
    outcomes = Counter(str((item.get("metadata") or {}).get("outcome") or "unknown") for item in clarify)
    asked = sum(count for outcome, count in outcomes.items() if outcome not in ("skipped", "code_disclosure"))
    shown = outcomes.get("ok", 0)
    repeats = repeated_questions(clarify)
    return {
        "repeated_questions": {
            # Conversations where a turn left exactly the open questions of the turn before: going in circles.
            "conversations_with_a_repeat": sum(1 for count in repeats.values() if count),
            "repeated_turns": sum(repeats.values()),
            "conversations_asked": len(repeats),
        },
        "unmet_by_kind": {kind: {"raised": counts["raised"], **{key: counts[key] for key in KINDS_ORDER}}
                          for kind, counts in sorted(by_kind.items(), key=lambda pair: -pair[1]["raised"])},
        "unmet_raised": sum(counts["raised"] for counts in by_kind.values()),
        "clarify_replies": {
            "outcomes": dict(outcomes),
            # A fixed code disclosure is by design, not a fallback; only model attempts are rated.
            "model_attempts": asked,
            "fell_back_to_code_text": asked - shown,
            "fallback_rate": round((asked - shown) / asked, 3) if asked else None,
        },
    }


def repeated_questions(clarify: list[dict]) -> dict[str, int]:
    """Per conversation, how many clarification turns asked exactly the open questions of the turn before."""
    by_session: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in clarify:
        meta = item.get("metadata") or {}
        session = meta.get("conversation") or meta.get("langfuse_session_id") or ""
        issues = meta.get("issues")
        if isinstance(session, str) and session and isinstance(issues, str) and issues:
            by_session[session].append((str(item.get("startTime") or ""), issues))
    repeats = {}
    for session, turns in by_session.items():
        ordered = [issues for _, issues in sorted(turns)]
        repeats[session] = sum(1 for earlier, later in zip(ordered, ordered[1:]) if earlier == later)
    return repeats


def observations(name: str, since: datetime, environment: str) -> list[dict]:
    host = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
    response = httpx.get(f"{host}/api/public/v2/observations", timeout=60,
                         auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
                         params={"fromStartTime": since.isoformat(), "name": name, "environment": environment,
                                 "limit": 1000, "fields": "core,metadata"})
    response.raise_for_status()
    return response.json()["data"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--environment", default="production")
    args = parser.parse_args()
    load_env()
    since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    report = summarize(observations("unmet_request", since, args.environment),
                       observations("clarify_reply", since, args.environment))
    print(json.dumps({"since": since.isoformat(timespec="seconds"), "environment": args.environment, **report},
                     indent=2))


if __name__ == "__main__":
    main()

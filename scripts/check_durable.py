"""Check SSE replay and plan reopening through the running Planner.

`run` creates and confirms the fixture trip, drops the progress stream after three
events, reconnects with Last-Event-ID, and checks that the saved plan version
matches the delivered result. `reopen` fetches a plan version by ID, typically
after `docker compose restart planner`, and checks its fixture totals.
"""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from services.common.contracts import DraftResponse, ProgressEvent, SavedPlan


def post(url: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode() if payload is not None else b""
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def read_events(url: str, last_event_id: int | None, limit: int | None) -> list[ProgressEvent]:
    headers = {"Last-Event-ID": str(last_event_id)} if last_event_id is not None else {}
    events: list[ProgressEvent] = []
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        for raw in response:
            if raw.startswith(b"data: "):
                events.append(ProgressEvent.model_validate_json(raw[6:]))
                if events[-1].kind in ("result", "error") or len(events) == limit:
                    break
    return events


def reopen(base_url: str, plan_version_id: str) -> SavedPlan:
    with urlopen(f"{base_url}/plans/{plan_version_id}", timeout=20) as response:
        saved = SavedPlan.model_validate(json.load(response))
    budget = saved.result.alternatives[0].budget_results[0]
    assert saved.version_number == 1
    assert budget.status == "feasible"
    assert [budget.selection.flight.candidate_id, budget.selection.lodging.candidate_id] == ["F1", "H1"]
    assert str(budget.hard_total.amount) == "1620.00" and str(budget.remaining.amount) == "180.00"
    return saved


def budget_total(saved: SavedPlan) -> str:
    return str(saved.result.alternatives[0].budget_results[0].hard_total.amount)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    reopen_parser = sub.add_parser("reopen")
    reopen_parser.add_argument("plan_version_id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    if args.command == "reopen":
        saved = reopen(args.base_url, args.plan_version_id)
        print(f"reopened plan version {saved.version_number} of request {saved.request_id}: "
              f"total {budget_total(saved)}, saved {saved.created_at.isoformat()}")
        return

    draft = json.loads(Path("fixtures/m11-request.json").read_text())
    draft.pop("request_id")
    draft.pop("confirmed_at")
    created = DraftResponse.model_validate(post(f"{args.base_url}/requests", draft))
    post(f"{args.base_url}/requests/{created.request_id}/confirm")
    events_url = f"{args.base_url}/requests/{created.request_id}/events"

    first = read_events(events_url, None, limit=3)
    resumed = read_events(events_url, first[-1].sequence, limit=None)
    sequences = [item.sequence for item in first + resumed]
    assert sequences == list(range(1, len(sequences) + 1)), f"gap or repeat in {sequences}"
    assert resumed[-1].kind == "result" and resumed[-1].result is not None

    saved = reopen(args.base_url, resumed[-1].result.plan_version_id)
    assert saved.result == resumed[-1].result
    print(f"events 1-{first[-1].sequence} then replay {resumed[0].sequence}-{resumed[-1].sequence} "
          f"after Last-Event-ID {first[-1].sequence}; no gaps or repeats")
    print(f"saved plan version: {saved.plan_version_id}")


if __name__ == "__main__":
    main()

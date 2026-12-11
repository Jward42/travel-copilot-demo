"""Run a comparison through the running Planner and check its money invariants.

    # Fixture: two destinations, cost discovery (no budget)
    uv run --no-sync python -m scripts.check_compare --destinations SEA PDX
    # Fixture: one destination, two budgets sharing one pool
    uv run --no-sync python -m scripts.check_compare --destinations SEA --budgets 900 1100
    # Live provider prices (needs LIVE_MODE_TOKEN in the environment and an initialized ledger)
    uv run --no-sync python -m scripts.check_compare --destinations SEA PDX --live

Checks: one pool per destination, every total equals its flight plus lodging,
verified totals only in hard-total fields, every estimate named in the
explanation, and every explanation amount present in the plan.
"""
import argparse
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from services.common.contracts import PlanResult, ProgressEvent
from services.common.env import load_env
from services.planner.app.explain import check_explanation


def post(url: str, payload: dict | None = None, headers: dict | None = None) -> dict:
    body = json.dumps(payload).encode() if payload is not None else b""
    request = Request(url, data=body, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"{exc.code}: {exc.read().decode()}") from None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destinations", nargs="+", required=True)
    parser.add_argument("--budgets", nargs="*", default=[])
    parser.add_argument("--origin", default="SFO")
    parser.add_argument("--outbound", default="2027-05-14")
    parser.add_argument("--return", dest="return_date", default="2027-05-17")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    load_env()

    draft = {"schema_version": 2, "origin": args.origin, "destinations": args.destinations,
             "outbound_date": args.outbound, "return_date": args.return_date, "adults": 2, "rooms": 1,
             "currency": "USD", "budgets": [f"{float(item):.2f}" for item in args.budgets],
             "preference_order": ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price",
                                  "stable_option_id"]}
    headers = {"X-Live-Mode-Token": os.environ["LIVE_MODE_TOKEN"]} if args.live else {}
    created = post(f"{args.base_url}/requests", draft)
    confirmed = post(f"{args.base_url}/requests/{created['request_id']}/confirm", headers=headers)
    events = []
    with urlopen(f"{args.base_url}/requests/{created['request_id']}/events", timeout=120) as response:
        for raw in response:
            if raw.startswith(b"data: "):
                events.append(ProgressEvent.model_validate_json(raw[6:]))
                if events[-1].kind in ("result", "error"):
                    break
    if events[-1].kind == "error":
        raise SystemExit(f"{events[-1].error_code}: {events[-1].message}")
    plan = PlanResult.model_validate(events[-1].result)

    assert len({item.candidate_pool_id for item in plan.alternatives}) == len(args.destinations)
    for alternative in plan.alternatives:
        picks = [result.selection for result in alternative.budget_results if result.selection]
        picks += [other.selection for result in alternative.budget_results for other in result.other_options]
        for result in alternative.budget_results:
            if result.selection:
                verified = result.selection.total_kind == "verified"
                assert (result.hard_total is not None) == verified
                assert (result.estimated_total is not None) == (not verified)
        if alternative.cost_discovery and alternative.cost_discovery.lowest:
            found = alternative.cost_discovery
            picks += [item for item in (found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport) if item]
        for pick in picks:
            assert pick.total.amount == pick.flight.money.amount + pick.lodging.money.amount
    assert plan.explanation is not None
    assert check_explanation(plan.explanation.text, plan) == []

    summary = {"mode": confirmed["execution_mode"], "label": plan.display_label, "warnings": plan.warnings,
               "explanation_source": plan.explanation.source, "explanation_attempts": plan.explanation.attempts,
               "comparison": plan.comparison.model_dump(mode="json") if plan.comparison else None,
               "alternatives": []}
    for alternative in plan.alternatives:
        item = {"destination": alternative.destination, "pool": alternative.candidate_pool_id,
                "captured_at": alternative.captured_at.isoformat() if alternative.captured_at else None}
        if alternative.cost_discovery and alternative.cost_discovery.lowest:
            lowest = alternative.cost_discovery.lowest
            item["lowest"] = [lowest.flight.label, lowest.lodging.label, str(lowest.total.amount), lowest.total_kind]
        item["budgets"] = [[str(result.budget), result.status,
                            str(result.selection.total.amount) if result.selection else None,
                            result.selection.lodging.label if result.selection else None]
                           for result in alternative.budget_results]
        item["same_selection"] = alternative.budgets_same_selection
        summary["alternatives"].append(item)
    print(json.dumps(summary, indent=1))
    print("explanation:", plan.explanation.text)


if __name__ == "__main__":
    main()

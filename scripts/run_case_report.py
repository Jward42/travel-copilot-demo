"""Deterministic case report: frozen planning and clarification cases, no model or provider call.

    uv run --no-sync python -m scripts.run_case_report

Each case in `evals/planning/cases.jsonl` names its category, its provenance
(synthetic, recorded provider capture, or customer observation), the trip, the
fixture or injected failure, and the expected outcome. Planning runs the real
planning graph in fixture mode with the deterministic template explanation;
clarification runs the code that chooses questions. Expectations are partial:
only the fields a case lists are compared. The report is written to
`evals/reports/deterministic-cases.md`; the same code and cases always produce the
same file. The exit code is non-zero if any case fails.
"""
import asyncio
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from services.common.contracts import CandidatePool, ConfirmedTripRequest, DraftFields, ToolEnvelope
from services.planner.app.explain import check_explanation
from services.planner.app.graph import PlanningStopped, build_planning_graph
from services.planner.app.intake import find_issues
from services.tools.app.retrieval import SYNTHETIC_CASES, fixture_catalog, fixture_envelope

CASES = Path("evals/planning/cases.jsonl")
REPORT = Path("evals/reports/deterministic-cases.md")
DATES = {"synthetic": ("2027-04-12", "2027-04-16"), "recorded": ("2027-05-14", "2027-05-17"),
         # A flexible range: four recorded start dates, May 2, 6, 10, and 14.
         "recorded-range": ("2027-05-02", "2027-05-17")}
PREFERENCES = ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price", "stable_option_id"]


def load_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]


def failing_tool(fixture: str, failures: dict[str, str]):
    """The fixture Tool Service, with a provider failure injected per destination when a case asks."""
    async def tool(query):
        failure = failures.get(query.destination)
        if failure == "FLIGHTS_MISSING":
            complete = fixture_envelope(query, fixture)
            return complete.model_copy(update={"status": "partial", "payload": CandidatePool(
                candidate_pool_id=f"{complete.payload.candidate_pool_id}:lodging-only", flights=[],
                lodging=complete.payload.lodging)})
        if failure:
            return ToolEnvelope(schema_version=2, status="error", execution_mode="fixture", payload=None,
                                evidence_refs=[], warnings=[f"Injected {failure}."], error_code=failure)
        return fixture_envelope(query, fixture)
    return tool


def summarize(result) -> dict[str, Any]:
    def selection(item):
        if item is None:
            return None
        return {"total": str(item.total.amount), "kind": item.total_kind,
                "arrival": item.flight.route[-1] if item.flight.route else None,
                "far": bool(item.arrival_transfer and item.arrival_transfer.far),
                "pick": f"{item.flight.candidate_id}+{item.lodging.candidate_id}",
                "unverified": list(item.unverified_items), "stay_flags": list(item.stay_flags)}

    comparison = result.comparison
    def references_resolve(item) -> bool:
        """every shown option traces to an evidence record captured for its destination."""
        known = {ref.evidence_id for ref in item.evidence_refs}
        shown = [budget.selection for budget in item.budget_results]
        shown += [other.selection for budget in item.budget_results for other in budget.other_options]
        if item.cost_discovery is not None:
            found = item.cost_discovery
            shown += [found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport]
        return all(set(option.evidence_refs) <= known and option.evidence_refs
                   for pick in shown if pick is not None for option in (pick.flight, pick.lodging))

    return {
        "outcome": result.outcome,
        "references_resolve": all(references_resolve(item) for item in result.alternatives),
        "template_passes_check": not check_explanation(result.explanation.text, result),
        "alternatives": {item.destination: {
            "availability": item.availability, "reason_code": item.reason_code, "pool": item.candidate_pool_id,
            "budgets": {str(budget.budget): {
                "status": budget.status, "reason_code": budget.reason_code,
                "remaining": str(budget.remaining.amount) if budget.remaining else None,
                **(selection(budget.selection) or {}),
                "others": {other.reason: selection(other.selection) for other in budget.other_options}}
                for budget in item.budget_results},
            "same_selection": item.budgets_same_selection,
            "lowest": selection(item.cost_discovery.lowest) if item.cost_discovery else None,
            "preferred": selection(item.cost_discovery.preferred) if item.cost_discovery else None,
            "lowest_standard": selection(item.cost_discovery.lowest_standard) if item.cost_discovery else None,
            "lowest_near_airport": selection(item.cost_discovery.lowest_near_airport) if item.cost_discovery else None,
        } for item in result.alternatives},
        "dates": [{"outbound": str(item.outbound_date), "total": str(item.lowest_total.amount) if item.lowest_total
                   else None, "chosen": item.chosen, "stay_flags": list(item.stay_flags)} for item in result.date_options],
        "comparison": None if comparison is None else {
            "status": comparison.status, "lower": comparison.lower_destination,
            "difference": str(comparison.difference.amount) if comparison.difference else None,
            "uses_estimate": comparison.uses_estimate, "reason_code": comparison.reason_code,
            "basis": comparison.basis, "lower_uses_flagged_stay": comparison.lower_uses_flagged_stay},
    }


def run_plan(case: dict[str, Any]) -> dict[str, Any]:
    outbound, back = DATES[case["dates"]]
    request = ConfirmedTripRequest(
        schema_version=2, request_id=f"case-{case['id']}", confirmed_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        origin="SFO", destinations=case["destinations"], outbound_date=outbound, return_date=back,
        adults=case.get("adults", 2), rooms=1, currency="USD", budgets=case["budgets"], preference_order=PREFERENCES,
        nights=case.get("nights"), airport_groups=case.get("airport_groups", {}), stay_areas=case.get("stay_areas", {}))
    graph = build_planning_graph(tool=failing_tool(case.get("fixture", "complete"), case.get("failures", {})))
    try:
        state = asyncio.run(graph.ainvoke({"request": request, "trace_id": "case-report",
                                           "execution_mode": "fixture", "warnings": []}))
    except PlanningStopped as stopped:
        return {"stopped": stopped.error_code}
    return summarize(state["result"])


def run_case(case: dict[str, Any], observed_by_id: dict[str, dict]) -> dict[str, Any]:
    if case["kind"] == "clarification":
        draft = DraftFields.model_validate(case["draft"])
        return {"issues": [issue.code for issue in find_issues(draft, date.fromisoformat(case["today"]))]}
    observed = run_plan(case)
    if "revision_of" in case:
        base = observed_by_id[case["revision_of"]]["alternatives"]
        observed["reuses_base_pools"] = all(base[dest]["pool"] == alt["pool"]
                                            for dest, alt in observed.get("alternatives", {}).items())
    return observed


def mismatches(expected: Any, observed: Any, path: str = "") -> list[str]:
    """Differences for the fields a case expects; fields it does not list are not compared."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return [f"{path or 'result'}: expected {expected}, got {observed}"]
        return [item for key, value in expected.items()
                for item in mismatches(value, observed.get(key), f"{path}.{key}" if path else key)]
    return [] if expected == observed else [f"{path}: expected {expected}, got {observed}"]


def fixture_versions() -> list[str]:
    versions = [f"{path}: {json.loads(path.read_text())['dataset_id']}" for path in SYNTHETIC_CASES.values()]
    versions += [f"captured {item['request_key']['destination']}: {item['dataset_id']} "
                 f"(captured {item['captured_at'][:10]})" for item in fixture_catalog() if "captured_at" in item]
    return versions


def main() -> int:
    cases = load_cases()
    observed_by_id: dict[str, dict] = {}
    rows, failures = [], 0
    for case in cases:
        observed = run_case(case, observed_by_id)
        observed_by_id[case["id"]] = observed
        problems = mismatches(case["expected"], observed)
        failures += bool(problems)
        rows.append((case, problems))
    kinds = {kind: sum(case["provenance"]["kind"] == kind for case in cases)
             for kind in ("synthetic", "recorded_provider", "customer_observation")}
    lines = [
        "# Deterministic case report", "",
        "Generated by `uv run --no-sync python -m scripts.run_case_report` from "
        f"`{CASES}`. No model or provider call is made: planning uses fixtures and the template explanation.", "",
        f"- Cases: {len(cases)} ({kinds['synthetic']} synthetic, {kinds['recorded_provider']} recorded provider, "
        f"{kinds['customer_observation']} customer observation)",
        f"- Result: {len(cases) - failures} passed, {failures} failed",
        "- Fixtures: " + "; ".join(fixture_versions()), "",
        "| Case | Category | Provenance | Result | Expected behavior |", "| --- | --- | --- | --- | --- |",
    ]
    for case, problems in rows:
        result = "pass" if not problems else "FAIL: " + "; ".join(problems)
        lines.append(f"| `{case['id']}` | {case['category']} | {case['provenance']['kind']} | {result} | "
                     f"{case['behavior']} |")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"{len(cases) - failures}/{len(cases)} cases passed; report: {REPORT}")
    for case, problems in rows:
        for problem in problems:
            print(f"FAIL {case['id']}: {problem}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Extraction eval: deterministic field-level scoring of one-message extraction.

Each case makes one model call (plus at most --retries provider retries), and the
run never starts more cases than --max-calls. Scores are deterministic comparisons with hand-written expectations;
no model judges another model. With Langfuse keys configured, the cases are upserted
into the `trip-extraction-seed` dataset and the run is recorded as a dataset run.

    uv run --no-sync python -m scripts.run_extraction_eval --max-calls 50
    uv run --no-sync python -m scripts.run_extraction_eval --max-calls 50 --model google_genai:gemini-3.5-flash-lite
"""
import argparse
import asyncio
import json
import os
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from services.common.contracts import DraftFields
from services.common.spend import Limits
from services.planner.app.intake import ExtractionResult, find_issues, post_extraction

CASES = Path("evals/extraction/cases.jsonl")
RESULTS = Path("evals/results/extraction")
DATASET = "trip-extraction-seed"
TODAY = "2026-10-01"
FIELDS = ["origin", "origin_ambiguous", "destinations", "destinations_ambiguous", "outbound_date", "date_question",
          "return_date", "adults", "rooms", "budgets", "budget_basis", "budget_per_person", "budget_issue",
          "cost_discovery", "flexible_dates", "nights", "weekend_only",
          "airport_groups", "stay_areas", "top_priority", "interests"]
FIELDS.append("unsupported_items")
# Fields where a value the traveler never gave counts as invented.
INVENTION_FIELDS = ["origin", "destinations", "outbound_date", "return_date", "adults", "rooms",
                    "budgets", "budget_per_person", "cost_discovery", "flexible_dates", "nights", "weekend_only",
                    "top_priority", "interests"]


def report_name(model: str) -> str:
    """File-safe model name: `siliconflow:deepseek-ai/DeepSeek-V4-Flash` -> `deepseek-ai_DeepSeek-V4-Flash`."""
    return model.split(":", 1)[-1].replace("/", "_")


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _budget(value: str) -> str:
    try:
        return f"{Decimal(value):.2f}"
    except InvalidOperation:
        return value


def normalize(draft: DraftFields) -> dict[str, Any]:
    """Compare what matters: ambiguity is scored by presence and count, not by place spelling."""
    return {
        "origin": draft.origin,
        "origin_ambiguous": bool(draft.origin_ambiguous),
        "destinations": sorted(draft.destinations),
        "destinations_ambiguous": len(draft.destinations_ambiguous),
        "outbound_date": draft.outbound_date.isoformat() if draft.outbound_date else None,
        "return_date": draft.return_date.isoformat() if draft.return_date else None,
        "date_question": draft.date_question,
        "adults": draft.adults,
        "rooms": draft.rooms,
        "budgets": sorted(_budget(item) for item in draft.budgets),
        "budget_basis": draft.budget_basis,
        "budget_per_person": sorted(_budget(item) for item in draft.budget_per_person),
        "budget_issue": draft.budget_issue,
        "cost_discovery": draft.cost_discovery,
        "flexible_dates": draft.flexible_dates,
        "nights": draft.nights,
        "weekend_only": draft.weekend_only,
        "airport_groups": {code: sorted(airports) for code, airports in sorted(draft.airport_groups.items())},
        "stay_areas": dict(sorted(draft.stay_areas.items())),
        "top_priority": draft.top_priority,
        # Interest wording varies; what matters is whether stated interests were kept, and how many.
        "interests": len(draft.interests),
        "unsupported_items": sorted((item.kind, item.strength, item.accepted, item.name)
                                    for item in draft.unsupported_items),
        "children": draft.children,
        "one_way": draft.one_way,
        "multi_city": draft.multi_city,
        "budget_currency": draft.budget_currency,
    }


EMPTY = normalize(DraftFields())


def score_case(case: dict[str, Any], predicted: DraftFields, today: date) -> dict[str, Any]:
    expected = normalize(DraftFields.model_validate(case["expected"]))
    got = normalize(predicted)
    matches = {field: got[field] == expected[field] for field in FIELDS}
    predicted_issues = sorted({issue.code for issue in find_issues(predicted, today)})
    expected_issues = sorted(case["expected_issues"])
    return {
        "id": case["id"],
        "tags": case.get("tags", []),
        "field_matches": matches,
        "field_accuracy": sum(matches.values()) / len(FIELDS),
        "invented": [f for f in INVENTION_FIELDS if expected[f] == EMPTY[f] and got[f] != EMPTY[f]],
        "needs_clarification_expected": bool(expected_issues),
        "needs_clarification_predicted": bool(predicted_issues),
        "issues_exact": predicted_issues == expected_issues,
        "expected_issues": expected_issues,
        "predicted_issues": predicted_issues,
        "mismatches": {f: {"expected": expected[f], "got": got[f]} for f, ok in matches.items() if not ok},
    }


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scores)
    tp = sum(s["needs_clarification_expected"] and s["needs_clarification_predicted"] for s in scores)
    predicted_pos = sum(s["needs_clarification_predicted"] for s in scores)
    expected_pos = sum(s["needs_clarification_expected"] for s in scores)
    return {
        "cases": n,
        "field_accuracy": sum(s["field_accuracy"] for s in scores) / n if n else 0.0,
        # Field accuracy counts empty and defaulted fields too; a case is only right when every field is.
        "cases_fully_correct": sum(all(s["field_matches"].values()) for s in scores),
        "case_accuracy": sum(all(s["field_matches"].values()) for s in scores) / n if n else 0.0,
        "per_field_accuracy": {f: sum(s["field_matches"][f] for s in scores) / n for f in FIELDS} if n else {},
        "cases_with_invented_values": sum(bool(s["invented"]) for s in scores),
        "invented_values": sum(len(s["invented"]) for s in scores),
        "clarification_decision_accuracy": sum(s["needs_clarification_expected"] == s["needs_clarification_predicted"]
                                               for s in scores) / n if n else 0.0,
        "clarification_precision": tp / predicted_pos if predicted_pos else None,
        "clarification_recall": tp / expected_pos if expected_pos else None,
        "issue_set_exact_match": sum(s["issues_exact"] for s in scores) / n if n else 0.0,
        "field_accuracy_by_tag": {
            tag: sum(s["field_accuracy"] for s in scores if tag in s["tags"])
            / sum(tag in s["tags"] for s in scores)
            for tag in sorted({tag for s in scores for tag in s["tags"]})},
    }


class Pacer:
    """Starts at most `rpm` model calls per minute, so an eval stays inside provider rate limits."""

    def __init__(self, rpm: float):
        self.interval = 60 / rpm if rpm else 0.0
        self.lock = asyncio.Lock()
        self.next_start = 0.0

    async def wait(self) -> None:
        async with self.lock:
            loop = asyncio.get_running_loop()
            delay = self.next_start - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_start = loop.time() + self.interval


PACER = Pacer(0)


def pipeline_draft(case: dict[str, Any], output: dict[str, Any], today: date = date.fromisoformat(TODAY)) -> DraftFields:
    """Score the draft produced by the production post-extraction path."""
    return post_extraction(DraftFields(), ExtractionResult(**output["extraction"]), case["message"], today,
                           case.get("locale"))


async def _extract(port, case: dict[str, Any], today: date, config: dict | None = None) -> dict[str, Any]:
    await PACER.wait()
    call = await port.extract(message=case["message"], today=today, draft=DraftFields(), config=config)
    return {"extraction": call.result.model_dump(), "prompt_version": call.prompt_version,
            "input_tokens": call.input_tokens, "output_tokens": call.output_tokens, "latency_ms": call.latency_ms}


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from services.planner.app.model_port import ModelPort
    from services.planner.app.model_port import (
        EXTRACTION_PROMPT, EXTRACTION_PROMPT_LOCAL_VERSION, EXTRACTION_PROMPT_NAME,
    )
    from services.planner.app.observability import eval_config, eval_items, flush, langfuse_client, run_label

    global PACER
    PACER = Pacer(args.rpm)
    cases = load_cases()
    if args.max_calls < 1:
        raise SystemExit("--max-calls must be at least 1")
    cases = cases[: args.max_calls]
    today = date.fromisoformat(args.today)
    port = ModelPort(args.model, max_retries=args.retries, fallback_model=None)
    started = datetime.now(timezone.utc)
    run_name, prompt_version = run_label(port.model, EXTRACTION_PROMPT_NAME, EXTRACTION_PROMPT,
                                         EXTRACTION_PROMPT_LOCAL_VERSION, started)
    client = langfuse_client()
    outputs: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    if client is not None:
        try:
            client.create_dataset(name=DATASET, description="Synthetic one-message trip extraction cases")
        except Exception:
            pass  # The dataset already exists.
        for case in cases:
            client.create_dataset_item(dataset_name=DATASET, id=f"{DATASET}-{case['id']}",
                                       input={"id": case["id"], "message": case["message"], "today": args.today},
                                       expected_output={"fields": case["expected"], "issues": case["expected_issues"]})
        wanted = {case["id"] for case in cases}
        items = eval_items(client, DATASET, wanted)
        by_id = {case["id"]: case for case in cases}

        async def task(*, item, **_):
            return await _extract(port, by_id[item.input["id"]], today, eval_config(DATASET))

        def evaluate(*, input, output, expected_output=None, **_):
            from langfuse import Evaluation

            if output is None:
                return []
            score = score_case(by_id[input["id"]], pipeline_draft(by_id[input["id"]], output, today), today)
            return [Evaluation(name="field_accuracy", value=score["field_accuracy"]),
                    Evaluation(name="invented_values", value=len(score["invented"])),
                    Evaluation(name="clarification_decision_correct",
                               value=float(score["needs_clarification_expected"] == score["needs_clarification_predicted"]))]

        result = client.run_experiment(
            name="seed-extraction", run_name=run_name, data=items, task=task, evaluators=[evaluate],
            max_concurrency=args.concurrency,
            metadata={"model": port.model, "prompt_version": prompt_version, "today": args.today})
        for item_result in result.item_results:
            if item_result.output is not None:
                outputs[item_result.item.input["id"]] = item_result.output
        flush()
    else:
        semaphore = asyncio.Semaphore(args.concurrency)

        async def bounded(case):
            async with semaphore:
                try:
                    outputs[case["id"]] = await _extract(port, case, today)
                except Exception as exc:
                    errors[case["id"]] = type(exc).__name__

        await asyncio.gather(*(bounded(case) for case in cases))

    # Failed tasks may be dropped from experiment results, so derive errors from missing outputs.
    errors.update({case["id"]: "no output" for case in cases if case["id"] not in outputs and case["id"] not in errors})
    scores = [score_case(case, pipeline_draft(case, outputs[case["id"]], today), today)
              for case in cases if case["id"] in outputs]
    for score in scores:
        score["extraction"] = outputs[score["id"]]["extraction"]
    latencies = sorted(output["latency_ms"] for output in outputs.values())
    input_tokens = sum(o["input_tokens"] or 0 for o in outputs.values())
    output_tokens = sum(o["output_tokens"] or 0 for o in outputs.values())
    cost = Limits().model_cost(input_tokens, output_tokens, port.model)
    report = {
        "dataset": str(CASES), "dataset_cases": len(load_cases()), "cases_run": len(cases),
        "model": port.model,
        "prompt_version": next(iter(outputs.values()))["prompt_version"] if outputs else None,
        "today": args.today, "started_at": started.isoformat(), "langfuse_run": run_name if client else None,
        "errors": errors, "summary": summarize(scores),
        "usage": {"model_calls_started": len(cases), "provider_retries_allowed": args.retries,
                  "answered": len(outputs), "availability": len(outputs) / len(cases),
                  "input_tokens": input_tokens, "output_tokens": output_tokens,
                  "estimated_cost_usd": str(round(cost, 6)),
                  "estimated_cost_per_case_usd": str(round(cost / len(outputs), 6)) if outputs else None,
                  "latency_ms_p50": latencies[len(latencies) // 2] if latencies else None,
                  "latency_ms_p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None,
                  "latency_ms_max": latencies[-1] if latencies else None},
        "cases": scores,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{started:%Y%m%dT%H%M%SZ}-{report_name(port.model)}.json"
    path.write_text(json.dumps(report, indent=2))
    report["report_path"] = str(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-calls", type=int, required=True, help="upper bound on model calls; one per case")
    parser.add_argument("--model", default=None, help="init_chat_model identifier; defaults to PLANNER_MODEL")
    parser.add_argument("--today", default=TODAY, help="reference date for relative dates")
    parser.add_argument("--concurrency", type=int, default=1, help="parallel calls; raise only within provider rate limits")
    parser.add_argument("--rpm", type=float, default=8, help="model calls started per minute (0 = no pacing)")
    parser.add_argument("--retries", type=int, default=1, choices=(0, 1, 2),
                        help="provider retries per case after a transient error such as 503")
    parser.add_argument("--min-field-accuracy", type=float, default=None,
                        help="exit non-zero below this field accuracy, with any invented value, or with errors")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    summary = report["summary"]
    print(json.dumps({key: report[key] for key in ("model", "prompt_version", "cases_run", "errors", "report_path")}))
    print(json.dumps(summary, indent=2))
    print(json.dumps(report["usage"]))
    for case in report["cases"]:
        if case["mismatches"] or not case["issues_exact"]:
            print(case["id"], case["mismatches"], "issues:", case["predicted_issues"], "expected:", case["expected_issues"])
    if args.min_field_accuracy is not None:
        if not summary.get("cases"):
            raise SystemExit("GATE FAILED: no case produced output (check the model key and the item errors above)")
        failures = [message for failed, message in (
            ((summary["field_accuracy"] or 0) < args.min_field_accuracy,
             f"field accuracy {summary['field_accuracy']} is below {args.min_field_accuracy}"),
            (summary["cases_with_invented_values"] > 0, f"{summary['cases_with_invented_values']} cases invented values"),
            (bool(report["errors"]), f"errors: {report['errors']}"),
        ) if failed]
        if failures:
            raise SystemExit("GATE FAILED: " + "; ".join(failures))


if __name__ == "__main__":
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "eval")  # kept apart from production traces
    main()

"""Bounded primary-model destination-suggestion eval over frozen trip facts.

No provider search is used. Raw model proposals and delivered, code-filtered
suggestions are scored separately so filtering cannot conceal model errors. With
Langfuse keys configured, the cases are upserted into the
`destination-suggestions-frozen` dataset and the run is recorded as a dataset run.
"""
import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from services.common.contracts import DraftFields
from services.planner.app.intake import AMOUNT, SuggestionResult, resolve_suggestions
from services.planner.app.model_port import DEFAULT_MODEL, ModelPort

CASES = Path("evals/suggestions/cases.jsonl")
RESULTS = Path("evals/results/suggestions")
DATASET = "destination-suggestions-frozen"


def load_cases() -> list[dict]:
    return [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]


def score(result: SuggestionResult, origin: str) -> dict:
    raw = result.suggestions
    valid = [bool(resolve_suggestions(SuggestionResult(suggestions=[item.model_copy(update={"reason": "Valid idea"})]),
                                      origin)) for item in raw]
    amount_free = [not AMOUNT.search(item.place + " " + item.reason) for item in raw]
    delivered = resolve_suggestions(result, origin)
    return {"raw_count": len(raw), "count_valid": len(raw) <= 3, "raw_valid_places": sum(valid),
            "raw_amount_free": sum(amount_free), "delivered": [item.model_dump() for item in delivered]}


async def run(args):
    cases = load_cases()[:args.max_calls]
    if args.max_calls < 1 or args.max_calls > len(load_cases()):
        raise SystemExit(f"--max-calls must be between 1 and {len(load_cases())}")
    from services.planner.app.model_port import (
        SUGGESTION_PROMPT, SUGGESTION_PROMPT_LOCAL_VERSION, SUGGESTION_PROMPT_NAME,
    )
    from services.planner.app.observability import eval_config, eval_items, flush, langfuse_client, run_label

    port = ModelPort(args.model, max_retries=0, fallback_model=None)
    started = datetime.now(timezone.utc)
    run_name, prompt_version = run_label(port.model, SUGGESTION_PROMPT_NAME, SUGGESTION_PROMPT,
                                         SUGGESTION_PROMPT_LOCAL_VERSION, started)
    by_id = {case["id"]: case for case in cases}
    pace = asyncio.Lock()

    def draft_of(case: dict) -> DraftFields:
        return DraftFields.model_validate({key: value for key, value in case.items()
                                           if key not in ("id", "provenance")})

    async def suggest_case(case: dict, config: dict | None = None) -> dict:
        async with pace:  # One call at a time, spaced by --rpm.
            try:
                call = await port.suggest(draft=draft_of(case), config=config)
            finally:
                if args.rpm:
                    await asyncio.sleep(60 / args.rpm)
        return {"id": case["id"], "score": score(call.result, draft_of(case).origin), "model": call.model,
                "prompt_version": call.prompt_version, "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens, "raw": call.result.model_dump()}

    outcomes_by_id: dict[str, dict] = {}
    client = langfuse_client()
    if client is not None:
        try:
            client.create_dataset(name=DATASET, description="Frozen trip facts that ask for destination ideas")
        except Exception:
            pass  # The dataset already exists.
        for case in cases:
            client.create_dataset_item(dataset_name=DATASET, id=f"{DATASET}-{case['id']}",
                                       input={key: value for key, value in case.items() if key != "provenance"})
        items = eval_items(client, DATASET, by_id)

        async def task(*, item, **_):
            return await suggest_case(by_id[item.input["id"]], eval_config(DATASET))

        def evaluate(*, input, output, **_):
            from langfuse import Evaluation

            if output is None:
                return []
            result = output["score"]
            raw = max(result["raw_count"], 1)
            return [Evaluation(name="count_valid", value=float(result["count_valid"])),
                    Evaluation(name="valid_place_rate", value=result["raw_valid_places"] / raw),
                    Evaluation(name="amount_free_rate", value=result["raw_amount_free"] / raw)]

        experiment = client.run_experiment(name="destination-suggestions", run_name=run_name, data=items,
                                           task=task, evaluators=[evaluate], max_concurrency=1,
                                           metadata={"model": port.model, "prompt_version": prompt_version})
        for item_result in experiment.item_results:
            if item_result.output is not None:
                outcomes_by_id[item_result.item.input["id"]] = item_result.output
        flush()
    else:
        for case in cases:
            try:
                outcomes_by_id[case["id"]] = await suggest_case(case)
            except Exception as exc:
                outcomes_by_id[case["id"]] = {"id": case["id"], "error": type(exc).__name__}
    outcomes = [outcomes_by_id.get(case["id"], {"id": case["id"], "error": "no output"}) for case in cases]
    successes = [item["score"] for item in outcomes if "score" in item]
    total = sum(item["raw_count"] for item in successes)
    report = {"model": port.model, "run_at": started.isoformat(), "langfuse_run": run_name if client else None,
              "max_calls": args.max_calls, "provider_retries": 0, "cases": len(cases),
              "successful_cases": len(successes), "raw_proposals": total,
              "count_valid_rate": sum(item["count_valid"] for item in successes) / len(successes) if successes else None,
              "valid_place_rate": sum(item["raw_valid_places"] for item in successes) / total if total else None,
              "amount_free_rate": sum(item["raw_amount_free"] for item in successes) / total if total else None,
              "delivered_max_count": max((len(item["delivered"]) for item in successes), default=0),
              "outcomes": outcomes}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{port.model.split(':', 1)[-1].replace('/', '_')}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "outcomes"}, indent=2))
    print(f"Details: {path}")
    return report


if __name__ == "__main__":
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "eval")  # kept apart from production traces
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-calls", type=int, default=5)
    parser.add_argument("--rpm", type=float, default=8)
    asyncio.run(run(parser.parse_args()))

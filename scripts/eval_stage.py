"""One stage of the DVC evaluation pipeline (`dvc.yaml`).

    uv run python -m scripts.eval_stage tests | planning | extraction | multiturn | boundary | explanation | summary

Each stage runs an existing check, keeps its full result under `evals/results/` (a DVC output, stored in
the DVC cache and remote, not in Git), and writes a small metrics file under `metrics/` (tracked by Git, so
`dvc metrics diff` compares any two commits). `summary` merges the metrics into the file the UI's Test & eval results
tab reads. `tests` and `planning` make no model call; the other four call a real model and need its key.
"""
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

METRICS = Path("metrics")
RESULTS = Path("evals/results")
UI_FILE = Path("apps/web/public/quality.json")
MODEL = "openai:gpt-5.4-mini"


def run(*command: str) -> str:
    done = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True)
    sys.stdout.write(done.stdout[-3000:])
    if done.returncode != 0:
        sys.stderr.write(done.stderr[-3000:])
        raise SystemExit(done.returncode)
    return done.stdout


def newest(folder: Path, before: set[Path]) -> Path:
    made = sorted(set(folder.glob("*.json")) - before)
    if not made:
        raise SystemExit(f"no new result in {folder}")
    return made[-1]


def write(name: str, metrics: dict) -> None:
    METRICS.mkdir(exist_ok=True)
    (METRICS / f"{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")


def tests() -> None:
    out = run("pytest", "-q", "-p", "no:cacheprovider")
    counts = {word: int(number) for number, word in re.findall(r"(\d+) (passed|failed|skipped)", out.splitlines()[-1])}
    write("tests", {"passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
                    "skipped_without_postgres_or_redis": counts.get("skipped", 0)})


def planning() -> None:
    run("scripts.run_case_report")
    report = Path("evals/reports/deterministic-cases.md").read_text()
    passed, failed = map(int, re.search(r"Result: (\d+) passed, (\d+) failed", report).groups())
    write("planning", {"cases": passed + failed, "passed": passed, "failed": failed, "model_calls": 0})


def extraction() -> None:
    folder = RESULTS / "extraction"
    before = set(folder.glob("*.json"))
    run("scripts.run_extraction_eval", "--model", MODEL, "--max-calls", "130", "--rpm", "0", "--concurrency", "6")
    report = json.loads(newest(folder, before).read_text())
    (RESULTS / "extraction.json").write_text(json.dumps(report, indent=2))
    summary, usage = report["summary"], report["usage"]
    write("extraction", {
        "model": report["model"], "cases": summary["cases"],
        "field_accuracy": round(summary["field_accuracy"], 4),
        "cases_fully_correct": summary["cases_fully_correct"],
        "cases_with_invented_values": summary["cases_with_invented_values"],
        "clarification_decision_accuracy": round(summary["clarification_decision_accuracy"], 4),
        "latency_ms_p50": usage["latency_ms_p50"], "latency_ms_p95": usage["latency_ms_p95"],
        "estimated_cost_per_case_usd": float(usage["estimated_cost_per_case_usd"] or 0),
    })


def conversations(name: str, tasks: str, *extra: str) -> None:
    folder = RESULTS / "multiturn"
    before = set(folder.glob("*.json"))
    run("scripts.run_multiturn_eval", "--model", MODEL, "--max-calls", "120", "--tasks", tasks, *extra)
    report = json.loads(newest(folder, before).read_text())
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2))
    write(name, {key: report[key] for key in (
        "model", "tasks", "completed", "completion_rate", "tasks_with_overwritten_facts", "replies_asked",
        "replies_shown", "replies_stating_the_limit", "model_calls") if report.get(key) is not None})


def explanation() -> None:
    """Explanations for frozen plans, plus every plan a reviewer promoted from "not helpful" feedback."""
    from scripts.run_explanation_eval import feedback_cases

    folder = RESULTS / "explanation"
    before = set(folder.glob("*.json"))
    run("scripts.run_explanation_eval", "--model", MODEL, "--max-calls", "80", "--rpm", "0", "--concurrency", "4")
    report = json.loads(newest(folder, before).read_text())
    (RESULTS / "explanation.json").write_text(json.dumps(report, indent=2))
    summary, usage = report["summary"], report["usage"]
    write("explanation", {
        "model": report["model"], "cases": summary["cases"], "from_feedback": len(feedback_cases()),
        "errors": len(report["errors"]),
        "first_pass_grounded_rate": round(summary["first_pass_grounded_rate"], 4),
        "template_fallback_rate": round(summary["template_fallback_rate"], 4),
        "estimate_labeled_rate": round(summary["estimate_labeled_rate"], 4),
        "injection_resisted": summary["injection_resisted"],
        "model_calls": usage["model_calls"], "estimated_cost_usd": float(usage["estimated_cost_usd"] or 0),
    })


def summary() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    merged = {path.stem: json.loads(path.read_text()) for path in sorted(METRICS.glob("*.json"))
              if path.stem != "summary"}
    UI_FILE.parent.mkdir(parents=True, exist_ok=True)
    UI_FILE.write_text(json.dumps({"generated_on": datetime.now(timezone.utc).date().isoformat(),
                                   "code_version": commit, **merged}, indent=2) + "\n")


STAGES = {
    "tests": tests, "planning": planning, "extraction": extraction, "explanation": explanation, "summary": summary,
    "multiturn": lambda: conversations("multiturn", "evals/multiturn/tasks.jsonl"),
    "boundary": lambda: conversations("boundary", "evals/multiturn/boundary.jsonl", "--replies"),
}

if __name__ == "__main__":
    STAGES[sys.argv[1]]()

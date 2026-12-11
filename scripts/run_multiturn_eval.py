"""Multi-turn task eval: does a real model plus the intake graph finish a conversation correctly?

    uv run --no-sync python -m scripts.run_multiturn_eval --model openai:gpt-5.4-mini --max-calls 40

Each task in `evals/multiturn/tasks.jsonl` is a short conversation that changes, negates, or adds to an
earlier turn: a new destination, no budget after all, a stated priority, one airport of a group, and so
on. The tasks are held out: none was used to tune a prompt. Each turn runs the real intake graph
(model extraction, then the code rules) with an in-memory checkpointer, so nothing is stored.

A task is **completed** when, after its last turn, every scored field equals the expected draft, the
open questions are exactly the expected ones, and the draft is ready to confirm when no question is
expected. The report also counts **overwritten facts**: fields that were right after an earlier turn
and wrong at the end, although the later turn did not ask to change them.

`--tasks evals/multiturn/boundary.jsonl --replies` runs the boundary set: requests beyond what the
app prices (a country, two cities in one trip, children, one-way, euros, two rooms). It also scores the
assistant's first reply: was a checked model reply shown (not the code fallback), and does it state
the limit (`reply_mentions`: each group needs one of its words)?
"""
import argparse
import asyncio
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from scripts.run_extraction_eval import Pacer, normalize, report_name, score_case
from services.common.contracts import DraftFields
from services.common.env import load_env

TASKS = Path("evals/multiturn/tasks.jsonl")
RESULTS = Path("evals/results/multiturn")
REPORT = Path("evals/reports/multiturn-eval.md")
BOUNDARY_REPORT = Path("evals/reports/boundary-eval.md")
TODAY = date(2026, 10, 1)


def load_tasks(path: Path = TASKS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def overwritten(task: dict, drafts: list[DraftFields]) -> list[str]:
    """Fields the final draft lost: right after some earlier turn, wrong at the end."""
    expected = normalize(DraftFields.model_validate(task["expected"]))
    final = normalize(drafts[-1])
    lost = set()
    for draft in drafts[:-1]:
        earlier = normalize(draft)
        lost |= {field for field, value in expected.items() if earlier[field] == value and final[field] != value}
    return sorted(lost)


def score_reply(task: dict, reply: str | None, shown: bool) -> dict:
    """The first clarification reply: shown as a checked model reply, and stating the limit.

    A conversation that asked nothing (the model resolved everything itself) has no reply to score.
    """
    if reply is None:
        return {"reply": None, "reply_asked": False, "reply_shown": None, "reply_states_limit": None}
    text = reply.casefold()
    mentions = all(any(word.casefold() in text for word in group) for group in task.get("reply_mentions", []))
    return {"reply": reply, "reply_asked": True, "reply_shown": shown, "reply_states_limit": mentions}


def score_task(task: dict, statuses: list[str], drafts: list[DraftFields]) -> dict:
    case = {"id": task["id"], "expected": task["expected"], "expected_issues": task["expected_issues"], "tags": []}
    score = score_case(case, drafts[-1], TODAY)
    ready = statuses[-1] == "awaiting_confirmation" if not task["expected_issues"] else True
    return {"id": task["id"], "completed": not score["mismatches"] and score["issues_exact"] and ready,
            "final_status": statuses[-1], "statuses": statuses, "mismatches": score["mismatches"],
            "issues": score["predicted_issues"], "overwritten": overwritten(task, drafts)}


async def run(model: str, max_calls: int, rpm: float, tasks_path: Path = TASKS, replies: bool = False) -> dict:
    from services.planner.app.intake_graph import IntakeService
    from services.planner.app.model_port import ModelPort

    port = ModelPort(model, fallback_model=None)
    service = IntakeService(port.extract, suggest=port.suggest, clarify=port.clarify if replies else None)
    pacer = Pacer(rpm)
    tasks = load_tasks(tasks_path)
    calls, results = 0, []
    for task in tasks:
        if calls + len(task["turns"]) > max_calls:
            break
        statuses, drafts, first_reply = [], [], None
        await pacer.wait()
        state = await service.start(task["turns"][0], today=TODAY)
        calls += 1
        statuses.append(state.status), drafts.append(state.draft)
        if state.status == "clarification_needed":
            first_reply = (state.message + (" " + " ".join(state.questions) if not state.questions_in_message else ""),
                           state.questions_in_message)
        for message in task["turns"][1:]:
            if state.status not in ("clarification_needed", "awaiting_confirmation", "suggestions_offered"):
                break
            await pacer.wait()
            state = await service.reply(state.request_id, message)
            calls += 1
            statuses.append(state.status), drafts.append(state.draft)
        result = score_task(task, statuses, drafts)
        if replies:
            result.update(score_reply(task, *(first_reply or (None, False))))
        results.append(result)
    completed = sum(item["completed"] for item in results)
    return {"model": model, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tasks": len(results), "completed": completed,
            "completion_rate": completed / len(results) if results else 0.0,
            "tasks_with_overwritten_facts": sum(bool(item["overwritten"]) for item in results),
            "replies_asked": sum(bool(item.get("reply_asked")) for item in results) if replies else None,
            "replies_shown": sum(bool(item.get("reply_shown")) for item in results) if replies else None,
            "replies_stating_the_limit": sum(bool(item.get("reply_states_limit")) for item in results) if replies else None,
            "model_calls": calls, "results": results}


def write_report(report: dict, path: Path = REPORT, tasks_path: Path = TASKS) -> None:
    replies = report.get("replies_shown") is not None
    lines = ["# Boundary conversation eval" if replies else "# Multi-turn task eval", "",
             f"Generated by `scripts.run_multiturn_eval` on {report['run_at']} with `{report['model']}`, "
             f"{report['tasks']} held-out tasks from `{tasks_path}` (each turn runs the real model and "
             "the intake code rules). A task is completed when the final draft matches every scored field, the open "
             "questions are exactly the expected ones, and the draft is ready to confirm.", "",
             f"**Completed: {report['completed']} / {report['tasks']}** "
             f"({report['completion_rate'] * 100:.0f}%). Tasks that lost an earlier fact: "
             f"{report['tasks_with_overwritten_facts']}. Model calls: {report['model_calls']}.", "",
             *([f"**First reply:** {report['replies_asked']} / {report['tasks']} tasks asked a question. A checked "
                f"model reply was shown in {report['replies_shown']} / {report['replies_asked']} of those and stated "
                f"the limit in {report['replies_stating_the_limit']} / {report['replies_asked']}. A reply "
                "that fails the code checks (a missed question, an amount the traveler did not give, a code, a "
                "booking promise) falls back to the code-written questions.", ""] if replies else []),
             "| Task | Completed | Turn statuses | Problems |" + (" First reply |" if replies else ""),
             "| --- | --- | --- | --- |" + (" --- |" if replies else "")]
    for item in report["results"]:
        problems = "; ".join([*(f"{field}: expected {value['expected']}, got {value['got']}"
                                for field, value in item["mismatches"].items()),
                              *(f"lost {field}" for field in item["overwritten"])]) or "—"
        reply = ""
        if replies:
            label = "no question asked" if not item["reply_asked"] else "limit stated" if item["reply_states_limit"] \
                else "shown" if item["reply_shown"] else "fallback"
            reply = f" {label}: {(item['reply'] or '—').replace('|', '/')} |"
        lines.append(f"| {item['id']} | {'yes' if item['completed'] else 'no'} | {' → '.join(item['statuses'])} | "
                     f"{problems} |{reply}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai:gpt-5.4-mini")
    parser.add_argument("--max-calls", type=int, required=True, help="upper bound on model calls (one per turn)")
    parser.add_argument("--rpm", type=float, default=30)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--replies", action="store_true", help="also phrase and score the clarification replies")
    args = parser.parse_args()
    load_env()
    report = asyncio.run(run(args.model, args.max_calls, args.rpm, args.tasks, args.replies))
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS / f"{stamp}-{report_name(args.model)}.json").write_text(json.dumps(report, indent=2))
    write_report(report, BOUNDARY_REPORT if args.replies else REPORT, args.tasks)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    for item in report["results"]:
        if not item["completed"] or item["overwritten"]:
            print(item["id"], item["statuses"], item["mismatches"], item["issues"], item["overwritten"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

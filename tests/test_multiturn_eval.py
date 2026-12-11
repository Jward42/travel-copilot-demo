"""Scoring for the multi-turn task eval (no model calls)."""
from datetime import date

from services.common.contracts import DraftFields
from scripts.run_multiturn_eval import load_tasks, overwritten, score_task
from scripts.run_extraction_eval import summarize, score_case

TASK = {"id": "t", "turns": ["a", "b"], "expected_issues": [],
        "expected": {"origin": "SFO", "destinations": ["PDX"], "outbound_date": "2027-05-14",
                     "return_date": "2027-05-17", "adults": 2, "rooms": 1, "cost_discovery": True}}


def draft(**changes) -> DraftFields:
    return DraftFields.model_validate({**TASK["expected"], **changes})


def test_a_task_completes_only_with_every_field_right_and_the_draft_ready():
    assert score_task(TASK, ["awaiting_confirmation", "awaiting_confirmation"], [draft(destinations=["SEA"]), draft()])["completed"]
    assert not score_task(TASK, ["awaiting_confirmation", "clarification_needed"], [draft(), draft()])["completed"]
    assert not score_task(TASK, ["awaiting_confirmation"] * 2, [draft(), draft(adults=3)])["completed"]


def test_facts_lost_after_an_earlier_turn_are_reported():
    assert overwritten(TASK, [draft(destinations=["SEA"]), draft(outbound_date=None)]) == ["outbound_date"]
    assert overwritten(TASK, [draft(destinations=["SEA"]), draft()]) == []


def test_the_task_file_is_valid_and_ids_are_unique():
    tasks = load_tasks()
    assert len({task["id"] for task in tasks}) == len(tasks) >= 10
    assert all(len(task["turns"]) >= 2 for task in tasks)


def test_case_accuracy_counts_only_fully_correct_cases():
    case = {"id": "c", "expected": TASK["expected"], "expected_issues": [], "tags": []}
    right = score_case(case, draft(), date(2026, 10, 1))
    wrong = score_case(case, draft(adults=3), date(2026, 10, 1))
    summary = summarize([right, wrong])
    assert summary["cases_fully_correct"] == 1 and summary["case_accuracy"] == 0.5
    assert summary["field_accuracy"] > 0.9  # the field average hides the wrong case

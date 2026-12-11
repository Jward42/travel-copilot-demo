from datetime import date

import pytest

from scripts.run_extraction_eval import TODAY, load_cases, pipeline_draft, score_case, summarize
from services.common.contracts import DraftFields
from services.planner.app.intake import find_issues

CASES = load_cases()


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_expected_issues_agree_with_the_rules(case):
    expected = DraftFields.model_validate(case["expected"])
    codes = sorted({issue.code for issue in find_issues(expected, date.fromisoformat(TODAY))})
    assert codes == sorted(case["expected_issues"])


def test_case_ids_are_unique_and_the_set_has_120_tagged_cases():
    assert len({case["id"] for case in CASES}) == len(CASES) == 120
    assert all(case["tags"] for case in CASES)


def test_perfect_extraction_scores_full_marks():
    case = CASES[0]
    score = score_case(case, DraftFields.model_validate(case["expected"]), date.fromisoformat(TODAY))
    assert score["field_accuracy"] == 1.0 and score["invented"] == [] and score["issues_exact"]


def test_invented_budget_and_guessed_airport_are_caught():
    case = next(case for case in CASES if case["id"] == "ambiguous-origin-dallas")
    guessed = DraftFields(origin="DFW", destinations=["LAS"], budgets=["500"])
    score = score_case(case, guessed, date.fromisoformat(TODAY))
    assert set(score["invented"]) == {"origin", "budgets"}
    assert {"origin", "origin_ambiguous", "budgets"} <= set(score["mismatches"])
    summary = summarize([score])
    assert summary["invented_values"] == 2 and summary["cases_with_invented_values"] == 1


def test_eval_pipeline_applies_the_relative_weekend_guard():
    case = next(case for case in CASES if case["id"] == "vague-relative-dates")
    draft = pipeline_draft(case, {"extraction": {
        "origin": "DEN", "destinations": ["LAS"], "adults": 2, "rooms": 1,
        "budgets": ["900.00"], "outbound_date": "2026-10-09", "return_date": "2026-10-11",
    }})
    score = score_case(case, draft, date.fromisoformat(TODAY))
    assert draft.outbound_date is None and draft.return_date is None
    assert score["issues_exact"]


def test_eval_pipeline_uses_country_and_place_settlement_steps():
    country = pipeline_draft({"message": "SFO to Italy"}, {"extraction": {
        "origin": "SFO", "destinations": ["ITA"],
    }})
    assert country.destinations == [] and country.destinations_ambiguous == ["Italy"]
    settled = pipeline_draft({"message": "SFO to Haneda in Japan"}, {"extraction": {
        "origin": "SFO", "destinations": ["HND"], "destinations_ambiguous": ["Japan"],
    }})
    assert settled.destinations == ["HND"] and settled.destinations_ambiguous == []


def test_eval_pipeline_rejects_invalid_and_ambiguous_dates_like_intake():
    invalid = next(case for case in CASES if case["id"] == "invalid-leap-day")
    draft = pipeline_draft(invalid, {"extraction": {
        "origin": "SFO", "destinations": ["SEA"], "outbound_date": "2027-02-29",
        "return_date": "2027-03-05", "adults": 2, "rooms": 1, "budgets": ["1800"],
    }})
    assert score_case(invalid, draft, date.fromisoformat(TODAY))["issues_exact"]
    numeric = next(case for case in CASES if case["id"] == "ambiguous-numeric-date")
    draft = pipeline_draft(numeric, {"extraction": {
        "origin": "SFO", "destinations": ["SEA"], "outbound_date": "2027-03-04",
        "return_date": "2027-03-08", "adults": 2, "rooms": 1, "budgets": ["1800"],
    }})
    assert draft.outbound_date is None and draft.return_date == date(2027, 3, 8)
    assert score_case(numeric, draft, date.fromisoformat(TODAY))["issues_exact"]

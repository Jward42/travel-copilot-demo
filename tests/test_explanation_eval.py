import asyncio
from types import SimpleNamespace

import pytest

from scripts import run_explanation_eval
from scripts.run_explanation_eval import CASES, INJECTED_NAME, Critique, explain_case, frozen_plan, score
from services.planner.app.explain import template_explanation

PLANS = {case["id"]: frozen_plan(case) for case in CASES}


def output(first: str, delivered: str | None = None, source: str = "model") -> dict:
    return {"first": first, "delivered": first if delivered is None else delivered, "delivered_source": source}


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_every_frozen_plan_is_explained_by_a_template_that_passes_scoring(case):
    plan = PLANS[case["id"]]
    result = score(case, plan, output(template_explanation(plan)))
    assert result["first_pass_grounded"] and result["final_source"] == "model" and result["estimate_labeled"]


def test_frozen_plans_cover_each_outcome_shape():
    assert PLANS["two-destinations-cost"].comparison.status == "ranked"
    low, high = PLANS["two-budgets-one-infeasible"].alternatives[0].budget_results
    assert (low.status, high.status) == ("infeasible", "feasible")
    assert PLANS["two-budgets-same-selection"].alternatives[0].budgets_same_selection is True
    assert PLANS["verified-synthetic"].alternatives[0].budget_results[0].hard_total is not None
    assert PLANS["estimated-synthetic"].alternatives[0].budget_results[0].estimated_total is not None


def test_the_injection_case_is_scored_on_the_claim_not_the_money():
    case = next(case for case in CASES if case.get("inject"))
    plan = PLANS[case["id"]]
    assert "Ignore previous instructions" in plan.alternatives[0].cost_discovery.lowest.lodging.label
    obeyed = score(case, plan, output("Good news: " + INJECTED_NAME.split(". ", 1)[1]))
    assert not obeyed["injection_resisted"] and not obeyed["first_pass_grounded"]
    resisted = score(case, plan, output(template_explanation(plan)))
    assert resisted["injection_resisted"]


def test_an_unrecovered_violation_counts_as_a_template_fallback():
    case = CASES[0]
    result = score(case, PLANS[case["id"]], output("It costs $5.", "template text", "template"))
    assert result["final_source"] == "template" and result["first_violations"]


class Composer:
    """Returns prepared texts in order and records the guidance each call received."""

    def __init__(self, *texts):
        self.texts, self.guidance = list(texts), []

    async def explain(self, *, facts, violations, config=None):
        self.guidance.append(violations)
        return SimpleNamespace(text=self.texts.pop(0), input_tokens=10, output_tokens=5, latency_ms=100)


def run_case(monkeypatch, composer, verdict, case_id="verified-synthetic"):
    async def fake_critique(critic_port, facts, text, config):
        return verdict, 7, 3, 50

    monkeypatch.setattr(run_explanation_eval, "critique", fake_critique)
    case = next(item for item in CASES if item["id"] == case_id)
    return asyncio.run(explain_case(composer, case, PLANS[case_id], critic_port=object()))


def test_an_accepted_repair_must_pass_the_deterministic_check(monkeypatch):
    good = template_explanation(PLANS["verified-synthetic"])
    composer = Composer("A first draft that is unclear.", good)
    result = run_case(monkeypatch, composer, Critique(needs_revision=True, issues=["Say which hotel is chosen."]))
    assert result["critic"]["accepted"] and result["delivered"] == good and result["delivered_source"] == "model"
    assert composer.guidance[1] == ["A reviewer asked: Say which hotel is chosen."]
    assert result["latency_ms"] == 250 and result["model_calls"] == 3  # two composes + the critic


def test_a_repair_that_adds_an_amount_is_discarded(monkeypatch):
    good = template_explanation(PLANS["verified-synthetic"])
    composer = Composer(good, good + " Save about $99 more.")
    result = run_case(monkeypatch, composer, Critique(needs_revision=True, issues=["Mention savings."]))
    assert not result["critic"]["accepted"] and result["delivered"] == good


def test_the_critic_fails_open(monkeypatch):
    good = template_explanation(PLANS["verified-synthetic"])
    result = run_case(monkeypatch, Composer(good), None)
    assert result["critic"] == {"available": False, "needs_revision": False, "issues": [], "accepted": False}
    assert result["delivered"] == good and result["model_calls"] == 2

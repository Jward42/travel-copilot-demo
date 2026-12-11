import asyncio

from services.planner.app.domain import build_plan, evaluate_alternative
from services.planner.app.explain import check_explanation, explain, template_explanation
from tests.test_domain import envelope, flight, request, stay


def plan(fees="included", budgets=("1800.00", "2500.00")):
    trip = request(budgets=budgets)
    pool = envelope([flight("F1", "900.00")], [stay("H1", "720.00", fees=fees)])
    return build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", pool)], [])


class ScriptedExplainer:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.violations_seen = []

    async def __call__(self, *, facts, violations, config=None):
        assert "evidence_refs" not in str(facts)
        self.violations_seen.append(list(violations))
        return self.texts.pop(0)


def test_amounts_from_the_plan_pass_in_either_format():
    assert check_explanation("USD 1,620.00 total, $180 left of $1,800.", plan()) == []


def test_an_invented_or_abbreviated_amount_is_caught():
    violations = check_explanation("The total is USD 1,620.00 and fees add $45. About $1.6k overall.", plan())
    assert violations == ["amount not in the plan: $45", "amount not in the plan: $1.6k"]


def test_an_estimate_must_be_called_an_estimate():
    assert check_explanation("The trip costs USD 1,620.00.", plan(fees="unknown")) == [
        "an estimated total is not called an estimate"]
    assert check_explanation("The estimated total is USD 1,620.00.", plan(fees="unknown")) == []


def test_cost_discovery_cannot_claim_a_higher_budget_has_no_better_match():
    discovery = plan(budgets=())
    assert check_explanation("There is no better match for your preferences at a higher budget.", discovery) == [
        "a budget comparison is claimed without two budgets"]
    checked = asyncio.run(explain(discovery, ScriptedExplainer(
        "There is no better match for your preferences at a higher budget.", template_explanation(discovery))))
    assert checked.source == "model" and checked.attempts == 2
    assert "no better match" not in checked.text


def test_template_passes_its_own_check_and_explains_identical_budgets():
    for case in (plan(), plan(fees="unknown")):
        text = template_explanation(case)
        assert check_explanation(text, case) == []
    assert "no better match" in template_explanation(plan())


def test_a_bad_explanation_is_recomposed_once_with_its_violations():
    explainer = ScriptedExplainer("It costs $1,500.", "It costs USD 1,620.00 and leaves USD 180.00.")
    result = asyncio.run(explain(plan(), explainer))
    assert result.source == "model" and result.attempts == 2
    assert explainer.violations_seen == [[], ["amount not in the plan: $1,500"]]


def test_two_bad_explanations_fall_back_to_the_template():
    result = asyncio.run(explain(plan(), ScriptedExplainer("It costs $1,500.", "Still $1,500.")))
    assert result.source == "template" and result.attempts == 2
    assert result.text == template_explanation(plan())
    assert result.violations == ["amount not in the plan: $1,500"]


def test_a_model_failure_never_fails_the_plan():
    async def broken(**_):
        raise RuntimeError("provider down")

    result = asyncio.run(explain(plan(), broken))
    assert result.source == "template"


def test_a_slow_model_gets_the_template_within_the_budget(monkeypatch):
    import services.planner.app.explain as explain_module

    async def slow(**_):
        await asyncio.sleep(5)
        return "too late"

    monkeypatch.setattr(explain_module, "ATTEMPT_BUDGET_SECONDS", 0.05)
    result = asyncio.run(explain(plan(), slow))
    assert result.source == "template"


def test_template_unavailability_uses_plain_reason_instead_of_a_code():
    original = plan()
    unavailable = original.alternatives[0].model_copy(update={"availability": "unavailable",
                                                           "reason_code": "PROVIDER_ERROR"})
    result = original.model_copy(update={"alternatives": [unavailable]})
    text = template_explanation(result)
    assert "search did not respond" in text
    assert "provider error" not in text.lower()

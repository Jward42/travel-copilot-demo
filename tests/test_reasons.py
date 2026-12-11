"""Code-computed reasons, like-for-like comparison, and amount attribution."""
import asyncio
from datetime import date, datetime, timezone

from services.common.contracts import ConfirmedTripRequest
from services.planner.app.explain import check_explanation, explanation_facts, template_explanation
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import preference_order
from services.tools.app.retrieval import fixture_envelope


async def _recorded(query):
    return fixture_envelope(query, "complete")


def recorded_plan(destinations=("SEA", "PDX"), budgets=()):
    request = ConfirmedTripRequest(
        schema_version=2, request_id="reasons", confirmed_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        origin="SFO", destinations=list(destinations), outbound_date=date(2027, 5, 14),
        return_date=date(2027, 5, 17), adults=2, rooms=1, currency="USD", budgets=list(budgets),
        preference_order=preference_order(None))
    return asyncio.run(build_planning_graph(tool=_recorded).ainvoke(
        {"request": request, "trace_id": "t", "execution_mode": "fixture", "warnings": []}))["result"]


def test_destinations_are_compared_on_standard_stays_when_both_have_one():
    comparison = recorded_plan().comparison
    # SEA's cheapest is a USD 880 hostel; like for like, SEA's USD 994 hotel is USD 98 below PDX's USD 1,092.
    assert (comparison.lower_destination, str(comparison.difference.amount), comparison.basis) == (
        "SEA", "98.00", "standard_stay")
    assert not comparison.lower_uses_flagged_stay


def test_an_amount_attributed_to_the_wrong_destination_or_a_reversed_comparison_is_caught():
    plan = recorded_plan()
    assert check_explanation(template_explanation(plan), plan) == []
    swapped = ("Seattle's lowest estimated total is USD 1,092.00 and Portland's is USD 880.00 (a hostel); "
               "both are estimates.")
    assert any("attributed to SEA" in item for item in check_explanation(swapped, plan))
    reversed_claim = "Portland is USD 98.00 cheaper than Seattle with a standard hotel, an estimate."
    assert any("wrong destination as cheaper" in item for item in check_explanation(reversed_claim, plan))
    right = "Seattle is USD 98.00 cheaper than Portland with a standard hotel, an estimate."
    assert not any("cheaper" in item for item in check_explanation(right, plan))
    pricier = "Portland costs USD 98.00 more than Seattle with a standard hotel, an estimate."
    assert not any("wrong destination" in item for item in check_explanation(pricier, plan))


def test_the_explanation_sees_the_confirmed_order_and_what_extra_money_buys():
    plan = recorded_plan(("SEA",), ("1000.00", "1400.00"))
    facts = explanation_facts(plan)
    assert facts["preference_order"][0] == "nonstop_flights"
    found = recorded_plan(("SEA",)).alternatives[0].cost_discovery
    if found.preferred is not None:
        assert found.preferred_step.extra.amount == abs(found.preferred.total.amount - found.lowest.total.amount)
    for result in plan.alternatives[0].budget_results:
        for other in result.other_options:
            step = other.step
            assert step.extra.amount == abs(other.selection.total.amount - result.selection.total.amount)
            assert step.stay_change or step.flight_change

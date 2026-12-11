"""A budget shows its recommendation plus up to two other complete options within the same budget."""
from hypothesis import given

from services.planner.app.domain import build_plan, evaluate_alternative
from services.planner.app.explain import check_explanation, template_explanation
from tests.test_domain import envelope, flight, request, stay
from tests.test_properties import PROPERTY, budgets, flights, oracle_pool, stays


def test_a_hostel_recommendation_comes_with_a_standard_hotel_and_the_lowest_total():
    hostel = stay("H1", "232.00", rating="4.6").model_copy(update={"name": "Green Tortoise Hostel"})
    hotel = stay("H2", "344.00", rating="3.9")
    cheap = stay("H3", "200.00", rating="3.0")
    trip = request(budgets=("1000.00",))
    [result] = evaluate_alternative(trip, "SEA", envelope([flight("F1", "626.00")], [hostel, hotel, cheap])).budget_results
    assert result.selection.lodging.candidate_id == "H1"  # the preference order still recommends the hostel
    assert [(item.reason, item.selection.lodging.candidate_id, str(item.remaining.amount))
            for item in result.other_options] == [("STANDARD_STAY_WITHIN_BUDGET", "H2", "30.00"),
                                                  ("LOWEST_WITHIN_BUDGET", "H3", "174.00")]
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", envelope(
        [flight("F1", "626.00")], [hostel, hotel, cheap]))], [])
    text = template_explanation(plan)
    assert check_explanation(text, plan) == [] and "with a standard hotel" in text
    assert any("internal codes" in item for item in check_explanation(text + " LOWEST_WITHIN_BUDGET", plan))


def test_a_single_option_has_no_others():
    [result] = evaluate_alternative(request(), "SEA", envelope([flight("F1", "900.00")],
                                                               [stay("H1", "720.00")])).budget_results
    assert result.other_options == []


@PROPERTY
@given(flights(), stays(), budgets)
def test_other_options_are_distinct_complete_and_within_the_budget(flight_options, stay_options, budget):
    tier = oracle_pool(flight_options, stay_options)
    [result] = evaluate_alternative(request(budgets=(f"{budget:.2f}",)), "SEA",
                                    envelope(flight_options, stay_options)).budget_results
    if result.selection is None:
        assert result.other_options == []
        return
    by_ids = {pair["ids"]: pair for pair in tier}
    seen = {(result.selection.flight.candidate_id, result.selection.lodging.candidate_id)}
    for other in result.other_options:
        ids = (other.selection.flight.candidate_id, other.selection.lodging.candidate_id)
        assert ids not in seen and ids in by_ids  # distinct, and from the same strongest tier
        seen.add(ids)
        assert other.selection.total.amount == by_ids[ids]["total"] <= budget
        assert other.remaining.amount == budget - other.selection.total.amount
    lowest = min(pair["total"] for pair in tier if pair["total"] <= budget)
    if result.selection.total.amount != lowest:
        assert any(other.reason == "LOWEST_WITHIN_BUDGET" and other.selection.total.amount == lowest
                   for other in result.other_options)

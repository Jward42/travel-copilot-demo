"""Property-based checks of the money, selection, and comparison rules.

Hypothesis generates candidate pools and budgets. Each property compares the planner's
result with a small brute-force oracle written from the design rules, not from domain.py,
so a regression in the implementation cannot also rewrite the expectation. Runs are
derandomized: the same command always explores the same examples.
"""
from decimal import Decimal
from itertools import product

from hypothesis import assume, given, settings, strategies as st

from services.planner.app.domain import (
    build_plan, compare_destinations, computed_amounts, evaluate_alternative, standard_headline,
)
from services.planner.app.explain import check_explanation, usd
from tests.test_domain import envelope, flight, request, stay

PROPERTY = settings(max_examples=150, derandomize=True, deadline=None)
TOTAL, BASE, UNKNOWN = "TOTAL_WITH_TAXES_AND_FEES", "BASE_ONLY", "UNKNOWN"

amounts = st.decimals(min_value=Decimal("1.00"), max_value=Decimal("3000.00"), places=2)
budgets = st.decimals(min_value=Decimal("100.00"), max_value=Decimal("6000.00"), places=2)


@st.composite
def flights(draw, destination="SEA"):
    count = draw(st.integers(1, 4))
    return [flight(f"F{index}", f"{draw(amounts):.2f}", destination=destination,
                   stops=draw(st.integers(0, 2)), basis=draw(st.sampled_from([TOTAL, TOTAL, BASE, UNKNOWN])),
                   scope=draw(st.sampled_from(["full_party", "full_party", "per_traveler"])),
                   fees=draw(st.sampled_from(["included", "included", "unknown"])),
                   evidence=draw(st.sampled_from(["stated", "stated", "inferred"])))
            for index in range(count)]


@st.composite
def stays(draw):
    count = draw(st.integers(1, 4))
    return [stay(f"H{index}", f"{draw(amounts):.2f}",
                 rating=draw(st.sampled_from(["3.5", "4.0", "4.6", None])),
                 basis=draw(st.sampled_from([TOTAL, TOTAL, BASE, UNKNOWN])),
                 scope=draw(st.sampled_from(["full_stay", "full_stay", "per_night"])),
                 fees=draw(st.sampled_from(["included", "included", "unknown"])),
                 capacity=draw(st.sampled_from([2, 3, 2, 1, None])), rooms=draw(st.sampled_from([1, 1, 2, None])))
            for index in range(count)]


def oracle_pool(flight_options, stay_options):
    """Every addable flight-plus-stay pair, from the written rules alone.

    Eligible: a known price basis, a whole-party flight amount, a full-stay lodging amount,
    no room known to be too small or a wrong room count, and both amounts on the same basis.
    Verified: both TOTAL, fees included, party coverage stated, room capacity and count known.
    When any verified pair exists only verified pairs compete; otherwise labeled estimates do.
    """
    pairs = []
    for f, s in product(flight_options, stay_options):
        fq, sq = f.quote, s.quote
        if UNKNOWN in (fq.money.price_basis, sq.money.price_basis) or fq.money.price_basis != sq.money.price_basis:
            continue
        if fq.amount_scope != "full_party" or sq.amount_scope != "full_stay":
            continue
        if (sq.room_capacity is not None and sq.room_capacity < 2) or (sq.quoted_rooms not in (None, 1)):
            continue
        verified = (fq.money.price_basis == TOTAL and fq.mandatory_fee_status == "included"
                    and sq.mandatory_fee_status == "included" and fq.scope_evidence == "stated"
                    and sq.room_capacity is not None and sq.quoted_rooms is not None)
        pairs.append({"ids": (f.candidate_id, s.candidate_id), "total": fq.money.amount + sq.money.amount,
                      "flight": fq.money.amount, "stay": sq.money.amount, "verified": verified})
    strongest = [pair for pair in pairs if pair["verified"]]
    return strongest or pairs


@PROPERTY
@given(flights(), stays(), budgets)
def test_every_budget_result_matches_the_written_money_rules(flight_options, stay_options, budget):
    tier = oracle_pool(flight_options, stay_options)
    [result] = evaluate_alternative(request(budgets=(f"{budget:.2f}",)), "SEA",
                                    envelope(flight_options, stay_options)).budget_results
    affordable = [pair for pair in tier if pair["total"] <= budget]
    if not tier:
        assert result.status == "unavailable" and result.selection is None
        return
    if not affordable:
        assert result.status == "infeasible" and result.selection is None and result.remaining is None
        return
    assert result.status == "feasible"
    selection = result.selection
    chosen = next(pair for pair in tier
                  if pair["ids"] == (selection.flight.candidate_id, selection.lodging.candidate_id))
    # Arithmetic: the total is exactly flight + stay, within the budget, and the remainder is exact.
    assert selection.total.amount == chosen["total"] == selection.flight.money.amount + selection.lodging.money.amount
    assert selection.total.amount <= budget and result.remaining.amount == budget - selection.total.amount
    # Honesty: a verified total and an estimate are never confused.
    if chosen["verified"]:
        assert selection.total_kind == "verified" and not selection.unverified_items
        assert result.hard_total.amount == chosen["total"] and result.estimated_total is None
        assert not result.remaining_is_estimate
    else:
        assert selection.total_kind == "estimated" and selection.unverified_items
        assert result.hard_total is None and result.estimated_total.amount == chosen["total"]
        assert result.remaining_is_estimate


@PROPERTY
@given(flights(), stays())
def test_ineligible_amounts_never_enter_a_total(flight_options, stay_options):
    allowed = {pair["ids"] for pair in oracle_pool(flight_options, stay_options)}
    alternative = evaluate_alternative(request(budgets=()), "SEA", envelope(flight_options, stay_options))
    discovery = alternative.cost_discovery
    for selection in (discovery.lowest, discovery.preferred):
        if selection is not None:
            assert (selection.flight.candidate_id, selection.lodging.candidate_id) in allowed
    if allowed:
        assert discovery.lowest.total.amount == min(pair["total"] for pair in oracle_pool(flight_options, stay_options))
    else:
        assert discovery.status == "unavailable" and discovery.lowest is None


@PROPERTY
@given(flights(), stays(), budgets, budgets)
def test_raising_a_budget_never_loses_feasibility(flight_options, stay_options, first, second):
    assume(first != second)  # A request's two budgets must differ.
    low, high = sorted([first, second])
    results = evaluate_alternative(request(budgets=(f"{low:.2f}", f"{high:.2f}")), "SEA",
                                   envelope(flight_options, stay_options)).budget_results
    if results[0].status == "feasible":
        assert results[1].status == "feasible"


@PROPERTY
@given(flights(), stays(), budgets, st.randoms(use_true_random=False))
def test_candidate_order_never_changes_the_result(flight_options, stay_options, budget, random):
    shuffled_flights, shuffled_stays = flight_options[:], stay_options[:]
    random.shuffle(shuffled_flights)
    random.shuffle(shuffled_stays)
    trip = request(budgets=(f"{budget:.2f}",))
    original = evaluate_alternative(trip, "SEA", envelope(flight_options, stay_options))
    reordered = evaluate_alternative(trip, "SEA", envelope(shuffled_flights, shuffled_stays))
    assert original.budget_results == reordered.budget_results


@PROPERTY
@given(flights("SEA"), stays(), flights("PDX"), stays())
def test_destination_comparison_is_symmetric_and_exact(sea_flights, sea_stays, pdx_flights, pdx_stays):
    trip = request(destinations=("SEA", "PDX"), budgets=())
    sea = evaluate_alternative(trip, "SEA", envelope(sea_flights, sea_stays, "sea"))
    pdx = evaluate_alternative(trip, "PDX", envelope(pdx_flights, pdx_stays, "pdx"))
    forward, backward = compare_destinations([sea, pdx]), compare_destinations([pdx, sea])
    if sea.cost_discovery.lowest is None or pdx.cost_discovery.lowest is None:
        assert forward.status == backward.status == "not_ranked"
        return
    # Like for like: when both destinations have a standard stay, those totals are compared, not a flagged stay's.
    picks = [standard_headline(sea), standard_headline(pdx)]
    standard = None not in picks
    if not standard:
        picks = [sea.cost_discovery.lowest, pdx.cost_discovery.lowest]
    assert forward.basis == backward.basis == ("standard_stay" if standard else "any_stay")
    a, b = picks[0].total.amount, picks[1].total.amount
    assert forward.difference.amount == backward.difference.amount == abs(a - b)
    assert forward.lower_destination == backward.lower_destination == (None if a == b else ("SEA" if a < b else "PDX"))


@PROPERTY
@given(flights(), stays(), budgets)
def test_the_explanation_check_accepts_every_computed_amount_and_rejects_a_cent_off(flight_options, stay_options,
                                                                                   budget):
    trip = request(budgets=(f"{budget:.2f}",))
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", envelope(flight_options, stay_options))], [])
    allowed = computed_amounts(plan)
    for amount in allowed:
        text = f"The estimated plan uses {usd(amount)}."
        assert not [item for item in check_explanation(text, plan) if item.startswith("amount")]
    off = max(allowed, default=Decimal("100.00")) + Decimal("0.01")
    assert any(item.startswith("amount") for item in check_explanation(f"An estimate of {usd(off)}.", plan))


@PROPERTY
@given(flights(), stays())
def test_a_verified_total_always_wins_over_any_estimate(flight_options, stay_options):
    pairs = oracle_pool(flight_options, stay_options)
    assume(pairs and pairs[0]["verified"])  # Some verified pair exists, so estimates must not compete.
    alternative = evaluate_alternative(request(budgets=()), "SEA", envelope(flight_options, stay_options))
    assert alternative.cost_discovery.lowest.total_kind == "verified"
    assert alternative.cost_discovery.lowest.total.amount == min(pair["total"] for pair in pairs)


@PROPERTY
@given(flights(), stays(), st.data())
def test_a_total_exactly_equal_to_the_budget_fits(flight_options, stay_options, data):
    pairs = oracle_pool(flight_options, stay_options)
    assume(pairs)
    budget = data.draw(st.sampled_from(sorted({pair["total"] for pair in pairs})), label="budget equal to a total")
    [result] = evaluate_alternative(request(budgets=(f"{budget:.2f}",)), "SEA",
                                    envelope(flight_options, stay_options)).budget_results
    assert result.status == "feasible" and result.selection.total.amount <= budget
    assert result.remaining.amount >= 0


@PROPERTY
@given(flights(), stays(), st.lists(st.integers(-2, 2), min_size=4, max_size=4))
def test_quotes_for_other_dates_never_enter_a_total(flight_options, stay_options, shifts):
    """Date ranges: a flight or stay quoted for different dates is excluded, never adjusted."""
    from datetime import timedelta

    shifted_flights = [option.model_copy(update={"quote": option.quote.model_copy(update={
        "outbound_date": option.quote.outbound_date + timedelta(days=shifts[index % 4])})})
        for index, option in enumerate(flight_options)]
    shifted_stays = [option.model_copy(update={"quote": option.quote.model_copy(update={
        "check_out": option.quote.check_out + timedelta(days=shifts[(index + 1) % 4])})})
        for index, option in enumerate(stay_options)]
    on_dates = ({f.candidate_id for f, shift in zip(shifted_flights, [shifts[i % 4] for i in range(len(shifted_flights))])
                 if shift == 0},
                {s.candidate_id for s, shift in zip(shifted_stays, [shifts[(i + 1) % 4] for i in range(len(shifted_stays))])
                 if shift == 0})
    discovery = evaluate_alternative(request(budgets=()), "SEA", envelope(shifted_flights, shifted_stays)).cost_discovery
    for selection in (discovery.lowest, discovery.preferred):
        if selection is not None:
            assert selection.flight.candidate_id in on_dates[0] and selection.lodging.candidate_id in on_dates[1]

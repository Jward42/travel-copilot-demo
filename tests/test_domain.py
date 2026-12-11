from datetime import date, datetime, timezone

from services.common.contracts import (
    CandidatePool, ConfirmedTripRequest, EvidenceRef, FlightOption, FlightQuote, LodgingOption, LodgingQuote,
    Money, ToolEnvelope,
)
from services.planner.app.domain import build_plan, computed_amounts, evaluate_alternative
from services.planner.app.graph import build_tool_query

OUT, BACK = date(2027, 4, 12), date(2027, 4, 16)
PREFERENCES = ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price", "stable_option_id"]


def request(destinations=("SEA",), budgets=("1800.00",)) -> ConfirmedTripRequest:
    return ConfirmedTripRequest(
        schema_version=2, request_id="r1", confirmed_at=datetime(2026, 10, 1, tzinfo=timezone.utc), origin="SFO",
        destinations=list(destinations), outbound_date=OUT, return_date=BACK, adults=2, rooms=1, currency="USD",
        budgets=list(budgets), preference_order=PREFERENCES)


def flight(cid, amount, *, stops=0, destination="SEA", basis="TOTAL_WITH_TAXES_AND_FEES", scope="full_party",
           fees="included", evidence="stated", adults=2) -> FlightOption:
    return FlightOption(
        candidate_id=cid, origin="SFO", destination=destination, airlines=["Air"], stops_each_way=stops,
        quote=FlightQuote(money=Money(amount=amount, currency="USD", price_basis=basis), amount_scope=scope,
                          scope_evidence=evidence, queried_adults=adults, itinerary_kind="round_trip",
                          outbound_date=OUT, return_date=BACK, mandatory_fee_status=fees),
        evidence_refs=[f"e:{cid}"])


def stay(cid, amount, *, rating="4.0", basis="TOTAL_WITH_TAXES_AND_FEES", scope="full_stay", fees="included",
         capacity=2, rooms=1) -> LodgingOption:
    return LodgingOption(
        candidate_id=cid, name=f"Hotel {cid}", guest_rating=rating,
        quote=LodgingQuote(money=Money(amount=amount, currency="USD", price_basis=basis), amount_scope=scope,
                           quoted_guests=2, quoted_rooms=rooms, room_capacity=capacity, check_in=OUT,
                           check_out=BACK, nights=4, mandatory_fee_status=fees),
        evidence_refs=[f"e:{cid}"])


def envelope(flights, stays, pool="pool-1") -> ToolEnvelope:
    refs = [EvidenceRef(evidence_id=ref, origin="synthetic", sanitizer_version="t", sanitized_payload_key=ref)
            for option in [*flights, *stays] for ref in option.evidence_refs]
    return ToolEnvelope(schema_version=2, status="ok", execution_mode="fixture",
                        payload=CandidatePool(candidate_pool_id=pool, flights=flights, lodging=stays),
                        evidence_refs=refs, warnings=[])


def test_fully_covered_quotes_make_a_verified_hard_total():
    [result] = evaluate_alternative(request(), "SEA", envelope([flight("F1", "900.00")],
                                                               [stay("H1", "720.00")])).budget_results
    assert result.status == "feasible" and result.selection.total_kind == "verified"
    assert result.hard_total.amount == 1620 and result.estimated_total is None
    assert result.remaining.amount == 180 and not result.remaining_is_estimate


def test_unverified_fees_and_capacity_make_a_labeled_estimate_never_a_hard_total():
    pool = envelope([flight("F1", "900.00", fees="unknown", evidence="inferred")],
                    [stay("H1", "720.00", fees="unknown", capacity=None, rooms=None)])
    [result] = evaluate_alternative(request(), "SEA", pool).budget_results
    assert result.hard_total is None and result.estimated_total.amount == 1620
    assert result.remaining_is_estimate
    assert result.selection.unverified_items == ["FLIGHT_MANDATORY_FEES", "FLIGHT_PARTY_COVERAGE",
                                                 "LODGING_MANDATORY_FEES", "LODGING_ROOM_CAPACITY",
                                                 "LODGING_ROOM_COUNT"]


def test_unknown_basis_per_traveler_and_per_night_amounts_stay_outside_every_total():
    pool = envelope([flight("F1", "450.00", scope="per_traveler"), flight("F2", "900.00", basis="UNKNOWN")],
                    [stay("H1", "180.00", scope="per_night")])
    alternative = evaluate_alternative(request(), "SEA", pool)
    [result] = alternative.budget_results
    assert result.status == "unavailable" and result.selection is None
    assert {quote.candidate_id: quote.reason_code for quote in alternative.informational_quotes} == {
        "F1": "NOT_A_WHOLE_PARTY_AMOUNT", "F2": "PRICE_BASIS_UNKNOWN", "H1": "NOT_A_FULL_STAY_AMOUNT"}


def test_mixed_price_bases_are_never_added():
    pool = envelope([flight("F1", "800.00", basis="BASE_ONLY")], [stay("H1", "720.00")])
    [result] = evaluate_alternative(request(), "SEA", pool).budget_results
    assert result.status == "unavailable"


def test_verified_totals_win_over_cheaper_estimates():
    pool = envelope([flight("F1", "900.00"), flight("F2", "500.00", fees="unknown")], [stay("H1", "720.00")])
    alternative = evaluate_alternative(request(budgets=()), "SEA", pool)
    assert alternative.cost_discovery.lowest.flight.candidate_id == "F1"
    assert alternative.cost_discovery.lowest.total_kind == "verified"


def test_infeasible_budget_states_why():
    [result] = evaluate_alternative(request(budgets=("1000.00",)), "SEA",
                                    envelope([flight("F1", "900.00")], [stay("H1", "720.00")])).budget_results
    assert result.status == "infeasible" and result.reason_code == "CHEAPEST_COMPLETE_TOTAL_EXCEEDS_BUDGET"
    assert result.hard_total is None and result.remaining is None


def test_two_budgets_share_one_pool_and_a_higher_budget_buys_the_preferred_option():
    pool = envelope([flight("F1", "700.00", stops=1), flight("F2", "950.00")],
                    [stay("H1", "600.00", rating="3.5"), stay("H2", "900.00", rating="4.6")])
    alternative = evaluate_alternative(request(budgets=("1400.00", "2000.00")), "SEA", pool)
    low, high = alternative.budget_results
    assert (low.selection.flight.candidate_id, low.selection.lodging.candidate_id) == ("F1", "H1")
    assert (high.selection.flight.candidate_id, high.selection.lodging.candidate_id) == ("F2", "H2")
    assert alternative.budgets_same_selection is False


def test_identical_selections_are_flagged_for_explanation():
    pool = envelope([flight("F1", "900.00")], [stay("H1", "720.00")])
    alternative = evaluate_alternative(request(budgets=("1800.00", "2500.00")), "SEA", pool)
    assert alternative.budgets_same_selection is True


def test_cost_discovery_reports_lowest_and_a_distinct_preferred_option_without_a_budget():
    pool = envelope([flight("F1", "600.00", stops=1), flight("F2", "800.00")], [stay("H1", "700.00")])
    discovery = evaluate_alternative(request(budgets=()), "SEA", pool).cost_discovery
    assert discovery.lowest.flight.candidate_id == "F1" and discovery.lowest.total.amount == 1300
    assert discovery.preferred.flight.candidate_id == "F2"


def test_two_destinations_keep_separate_pools_and_are_compared():
    trip = request(destinations=("SEA", "PDX"), budgets=())
    sea = evaluate_alternative(trip, "SEA", envelope([flight("F1", "900.00")], [stay("H1", "720.00")], "sea"))
    pdx = evaluate_alternative(trip, "PDX", envelope([flight("P1", "600.00", destination="PDX")],
                                                     [stay("Q1", "650.00", fees="unknown")], "pdx"))
    plan = build_plan(trip, "t", "p", [sea, pdx], [])
    assert [item.candidate_pool_id for item in plan.alternatives] == ["sea", "pdx"]
    assert plan.comparison.lower_destination == "PDX" and plan.comparison.difference.amount == 370
    assert plan.comparison.uses_estimate is True


def test_a_destination_without_a_total_is_not_ranked():
    trip = request(destinations=("SEA", "PDX"), budgets=())
    sea = evaluate_alternative(trip, "SEA", envelope([flight("F1", "900.00")], [stay("H1", "720.00")]))
    pdx = evaluate_alternative(trip, "PDX", envelope([], [stay("Q1", "650.00")]))
    assert build_plan(trip, "t", "p", [sea, pdx], []).comparison.status == "not_ranked"


def test_identical_inputs_produce_identical_selections_and_amounts():
    pool = envelope([flight("F1", "700.00"), flight("F2", "700.00")], [stay("H1", "600.00"), stay("H2", "600.00")])
    runs = [evaluate_alternative(request(budgets=("1400.00", "2000.00")), "SEA", pool) for _ in range(3)]
    assert all(run == runs[0] for run in runs)


def test_budgets_never_reach_the_provider_query():
    query = build_tool_query(request(budgets=("1400.00", "2000.00")), "SEA", "r1", "t", "c1")
    assert "budget" not in str(query.model_dump()).lower()
    assert query == build_tool_query(request(budgets=("999.00",)), "SEA", "r1", "t", "c1")


def test_explanation_may_cite_totals_components_remainders_and_differences():
    pool = envelope([flight("F1", "700.00", stops=1), flight("F2", "950.00")],
                    [stay("H1", "600.00", rating="3.5"), stay("H2", "900.00", rating="4.6")])
    trip = request(budgets=("1400.00", "2000.00"))
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", pool)], [])
    assert {1300, 1850, 100, 150, 550, 1400, 2000, 700, 600, 950, 900} <= computed_amounts(plan)

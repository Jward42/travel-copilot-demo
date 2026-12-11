"""Deterministic money and selection rules.

Provider evidence supplies prices; this module decides which amounts may be
combined, whether a total is verified or an estimate, which combination each
budget selects, and how two destinations compare. No model output enters here.
"""
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Iterable, Protocol

from services.common.contracts import (
    AlternativeResult, ArrivalTransfer, BudgetResult, ConfirmedTripRequest, SelectionStep, CostDiscovery, DateOption, DestinationComparison,
    OtherOption,
    FlightOption, InformationalQuote, LodgingOption, Money, PlanResult, PriceBasis, Selection, named_hotel,
    CHAIN_BRANDS, hotel_key,
    SelectedOption, ToolEnvelope, decimal_string,
    WeatherContext,
)
from services.planner.app.local_context import local_context
from services.planner.app.unsupported import limit_note

UNVERIFIED_LABELS = {
    "FLIGHT_MANDATORY_FEES": "flight mandatory fees",
    "FLIGHT_PARTY_COVERAGE": "that the flight price covers the whole party",
    "LODGING_MANDATORY_FEES": "lodging mandatory fees",
    "LODGING_ROOM_CAPACITY": "room capacity for the party",
    "LODGING_ROOM_COUNT": "the number of rooms",
}


STAY_FLAG_LABELS = {
    "HOSTEL": "a hostel, not a standard hotel",
    "MOTEL": "a motel, not a standard hotel",
    "VACATION_RENTAL": "a vacation rental, not a hotel",
    "ONE_STAR": "a one-star property, below a standard hotel",
    "UNRATED": "an unrated listing with no star class or guest rating, which may not be a standard hotel",
}
# Provider types are not enough: SerpAPI listed a hostel as "hotel". "Inn" is deliberately absent
# (Holiday Inn Express is a standard hotel).
HOSTEL_NAME = re.compile(r"\b(?:hostel|dorm(?:itory)?|capsule)\b", re.I)
MOTEL_NAME = re.compile(r"\bmotel\b", re.I)


def stay_flags(stay: LodgingOption) -> list[str]:
    """Stays a traveler expecting a standard hotel should be told about, from name, type, and stars."""
    kind = (stay.property_type or "").lower()
    flags = []
    if HOSTEL_NAME.search(stay.name) or "hostel" in kind:
        flags.append("HOSTEL")
    if MOTEL_NAME.search(stay.name) or "motel" in kind:
        flags.append("MOTEL")
    if "vacation rental" in kind:
        flags.append("VACATION_RENTAL")
    if stay.hotel_class == 1:
        flags.append("ONE_STAR")
    if not flags and stay.hotel_class is None and stay.guest_rating is None:
        # SerpAPI typed apartment listings such as "Kurt's Sweet Suite - 84 Walkscore" as "hotel" with no
        # stars and no reviews; nothing then shows that the stay is a standard hotel.
        flags.append("UNRATED")
    return flags


class TripScope(Protocol):
    """Route and party facts for one destination's search."""

    origin: str
    outbound_date: date
    return_date: date
    adults: int
    rooms: int
    currency: str
    airport_groups: dict[str, list[str]]
    stay_areas: dict[str, str]


@dataclass(frozen=True)
class Tier:
    """Whether one option can enter a total, and what about it is unverified."""

    eligible: bool
    unverified: tuple[str, ...] = ()
    reason_code: str | None = None


@dataclass(frozen=True)
class Combination:
    flight: FlightOption
    lodging: LodgingOption
    total: Decimal
    basis: PriceBasis
    unverified: tuple[str, ...]

    @property
    def kind(self) -> str:
        return "verified" if not self.unverified and self.basis == PriceBasis.TOTAL else "estimated"

    @property
    def ids(self) -> tuple[str, str]:
        return self.flight.candidate_id, self.lodging.candidate_id


def flight_tier(option: FlightOption, scope: TripScope, destination: str) -> Tier:
    quote = option.quote
    # A nearby-airport group accepts any of its airports at each end.
    origins = scope.airport_groups.get(scope.origin) or [scope.origin]
    destinations = scope.airport_groups.get(destination) or [destination]
    if not (option.origin in origins and option.destination in destinations
            and quote.itinerary_kind == "round_trip"
            and quote.outbound_date == scope.outbound_date and quote.return_date == scope.return_date
            and quote.queried_adults == scope.adults and quote.money.currency == scope.currency):
        return Tier(False, reason_code="TRIP_COVERAGE_MISMATCH")
    if option.arrival_date is not None and option.arrival_date >= scope.return_date:
        return Tier(False, reason_code="ARRIVAL_DATE_UNAVAILABLE")
    if quote.money.price_basis == PriceBasis.UNKNOWN:
        return Tier(False, reason_code="PRICE_BASIS_UNKNOWN")
    if quote.amount_scope != "full_party":
        # Per-traveler amounts are never multiplied into a total.
        return Tier(False, reason_code="NOT_A_WHOLE_PARTY_AMOUNT")
    unverified = []
    if quote.mandatory_fee_status != "included" or quote.money.price_basis != PriceBasis.TOTAL:
        unverified.append("FLIGHT_MANDATORY_FEES")
    if quote.scope_evidence == "inferred":
        unverified.append("FLIGHT_PARTY_COVERAGE")
    return Tier(True, tuple(unverified))


def lodging_tier(option: LodgingOption, scope: TripScope) -> Tier:
    quote = option.quote
    if not (quote.check_in < quote.check_out == scope.return_date
            and quote.nights == (quote.check_out - quote.check_in).days and quote.quoted_guests == scope.adults
            and quote.money.currency == scope.currency):
        return Tier(False, reason_code="TRIP_COVERAGE_MISMATCH")
    if quote.money.price_basis == PriceBasis.UNKNOWN:
        return Tier(False, reason_code="PRICE_BASIS_UNKNOWN")
    if quote.amount_scope != "full_stay":
        # Per-night amounts are never multiplied into a stay total.
        return Tier(False, reason_code="NOT_A_FULL_STAY_AMOUNT")
    if quote.room_capacity is not None and quote.room_capacity < scope.adults:
        return Tier(False, reason_code="ROOM_CAPACITY_TOO_SMALL")
    if quote.quoted_rooms is not None and quote.quoted_rooms != scope.rooms:
        return Tier(False, reason_code="ROOM_COUNT_MISMATCH")
    unverified = []
    if quote.mandatory_fee_status != "included" or quote.money.price_basis != PriceBasis.TOTAL:
        unverified.append("LODGING_MANDATORY_FEES")
    if quote.room_capacity is None:
        unverified.append("LODGING_ROOM_CAPACITY")
    if quote.quoted_rooms is None:
        unverified.append("LODGING_ROOM_COUNT")
    return Tier(True, tuple(unverified))


def check_evidence(envelope: ToolEnvelope) -> None:
    known = {ref.evidence_id for ref in envelope.evidence_refs}
    for option in [*envelope.payload.flights, *envelope.payload.lodging]:
        if not set(option.evidence_refs) <= known:
            raise ValueError("candidate has an unresolved evidence reference")


def complete_combinations(scope: TripScope, destination: str, envelope: ToolEnvelope,
                          ) -> tuple[list[Combination], list[InformationalQuote]]:
    """Every flight-plus-stay pair whose amounts may be added, before any budget is applied."""
    check_evidence(envelope)
    pool = envelope.payload
    flights = [(option, flight_tier(option, scope, destination)) for option in pool.flights]
    stays = [(option, lodging_tier(option, scope)) for option in pool.lodging]
    informational = [InformationalQuote(candidate_id=option.candidate_id, money=option.quote.money,
                                        evidence_refs=option.evidence_refs, reason_code=tier.reason_code)
                     for option, tier in [*flights, *stays] if not tier.eligible]
    combinations = []
    for flight, flight_check in flights:
        for stay, stay_check in stays:
            if not (flight_check.eligible and stay_check.eligible):
                continue
            if stay.quote.check_in != (flight.arrival_date or scope.outbound_date):
                continue
            if flight.quote.money.price_basis != stay.quote.money.price_basis:
                continue  # Mixed bases cannot be added.
            combinations.append(Combination(
                flight=flight, lodging=stay,
                total=flight.quote.money.amount + stay.quote.money.amount,
                basis=flight.quote.money.price_basis,
                unverified=tuple(sorted({*flight_check.unverified, *stay_check.unverified})),
            ))
    return combinations, informational


def strongest_tier(combinations: list[Combination]) -> list[Combination]:
    """Use verified totals when any exist; otherwise fall back to labeled estimates."""
    verified = [item for item in combinations if item.kind == "verified"]
    return verified or combinations


def preference_key(preferences: Iterable[str]):
    def key(item: Combination):
        # A hotel the traveler named comes first; without one, every stay ties here.
        parts = [not item.lodging.requested]
        for preference in preferences:
            if preference == "nonstop_flights":
                parts.append(item.flight.stops_each_way > 0)
            elif preference == "higher_hotel_guest_rating":
                parts.append(-(item.lodging.guest_rating or Decimal("0")))
            elif preference == "lower_total_price":
                parts.append(item.total)
            elif preference == "stable_option_id":
                parts.append(item.ids)
        return (*parts, item.total, item.ids)
    return key


def money(amount: Decimal, basis: PriceBasis) -> Money:
    return Money(amount=f"{amount:.2f}", currency="USD", price_basis=basis)


def to_selection(item: Combination) -> Selection:
    flight, stay = item.flight, item.lodging
    stops = "Nonstop" if flight.stops_each_way == 0 else f"{flight.stops_each_way} stop(s)"
    if flight.stops_basis == "outbound_only":
        stops += " outbound"
    rating = f"rating {stay.guest_rating}" if stay.guest_rating is not None else "no rating"
    stars = f" · {stay.hotel_class}-star" if stay.hotel_class else ""
    return Selection(
        flight=SelectedOption(
            candidate_id=flight.candidate_id, kind="flight",
            label=" / ".join(flight.airlines) or flight.candidate_id,
            detail=f"{flight.origin}–{flight.destination} round trip · {stops}", route=[flight.origin, flight.destination],
            money=flight.quote.money, evidence_refs=flight.evidence_refs),
        lodging=SelectedOption(
            candidate_id=stay.candidate_id, kind="lodging", label=stay.name,
            detail=f"{stay.quote.nights} nights · {rating}{stars}" + (f" · {stay.property_type}" if stay.property_type else ""),
            money=stay.quote.money, evidence_refs=stay.evidence_refs, requested=stay.requested),
        total=money(item.total, item.basis), total_kind=item.kind, unverified_items=list(item.unverified),
        arrival_date=flight.arrival_date, check_in=stay.quote.check_in, check_out=stay.quote.check_out,
        hotel_nights=stay.quote.nights,
        stay_flags=stay_flags(stay),
    )


def is_far(item: Combination, stay_area: str | None) -> bool:
    """Whether the flight lands at an airport flagged far from the stay area."""
    from services.planner.app.airport_groups import DRIVE_MINUTES, FAR_AIRPORT_MINUTES

    drives = DRIVE_MINUTES.get(stay_area or "", {})
    return item.flight.destination in drives and \
        drives[item.flight.destination] - min(drives.values()) >= FAR_AIRPORT_MINUTES


def _stops(selection: Selection) -> str:
    parts = selection.flight.detail.split(" · ")
    return parts[1] if len(parts) > 1 else selection.flight.detail


def _stay(selection: Selection) -> str:
    detail = " · ".join(part for part in selection.lodging.detail.split(" · ")[1:] if part)
    return f"{selection.lodging.label} ({detail})" if detail else selection.lodging.label


def selection_step(start: Selection, end: Selection) -> SelectionStep:
    """What moving from `start` to `end` changes: money, flight, and stay, all from computed fields."""
    flight_change = None
    if start.flight.candidate_id != end.flight.candidate_id:
        flight_change = f"{start.flight.label}, {_stops(start)} → {end.flight.label}, {_stops(end)}"
    stay_change = None
    if start.lodging.candidate_id != end.lodging.candidate_id:
        stay_change = f"{_stay(start)} → {_stay(end)}"
    return SelectionStep(extra=money(abs(end.total.amount - start.total.amount), end.total.price_basis),
                         costs_more=end.total.amount > start.total.amount,
                         flight_change=flight_change, stay_change=stay_change)


def evaluate_budget(budget: Decimal, pool: list[Combination], preferences: list[str],
                    stay_area: str | None = None) -> BudgetResult:
    if not pool:
        return BudgetResult(budget=budget, status="unavailable", reason_code="NO_COMPLETE_TOTAL",
                            selection=None, hard_total=None, estimated_total=None, remaining=None,
                            remaining_is_estimate=False)
    affordable = [item for item in pool if item.total <= budget]
    if not affordable:
        reason = "CHEAPEST_COMPLETE_TOTAL_EXCEEDS_BUDGET"
        if pool[0].kind == "estimated":
            reason = "CHEAPEST_ESTIMATED_TOTAL_EXCEEDS_BUDGET"
        return BudgetResult(budget=budget, status="infeasible", reason_code=reason, selection=None,
                            hard_total=None, estimated_total=None, remaining=None, remaining_is_estimate=False)
    best = min(affordable, key=preference_key(preferences))
    total = money(best.total, best.basis)
    estimated = best.kind == "estimated"
    return BudgetResult(
        budget=budget, status="feasible", reason_code=None, selection=to_selection(best),
        hard_total=None if estimated else total, estimated_total=total if estimated else None,
        remaining=money(budget - best.total, best.basis), remaining_is_estimate=estimated,
        other_options=other_options(budget, best, affordable, preferences, stay_area),
    )


def other_options(budget: Decimal, best: Combination, affordable: list[Combination],
                  preferences: list[str], stay_area: str | None = None) -> list[OtherOption]:
    """Up to three more options within the budget, so the traveler is not handed a single pick.

    A standard stay comes first when the recommendation's stay is flagged (a hostel, for
    example); a nearer airport when its flight lands far from the stay area; then the lowest
    total within the budget. Each differs from the recommendation.
    """
    picks: list[tuple[str, Combination]] = []
    if is_far(best, stay_area):
        near = [item for item in affordable if not is_far(item, stay_area)]
        if near:
            picks.append(("NEAR_AIRPORT_WITHIN_BUDGET", min(near, key=preference_key(preferences))))
    if stay_flags(best.lodging):
        standard = [item for item in affordable if not stay_flags(item.lodging)]
        if standard:
            picks.append(("STANDARD_STAY_WITHIN_BUDGET", min(standard, key=preference_key(preferences))))
    picks.append(("LOWEST_WITHIN_BUDGET", min(affordable, key=lambda item: (item.total, item.ids))))
    shown, options = {best.ids}, []
    for reason, item in picks:
        if item.ids not in shown:
            shown.add(item.ids)
            selection = to_selection(item)
            options.append(OtherOption(reason=reason, selection=selection,
                                       remaining=money(budget - item.total, item.basis),
                                       step=selection_step(to_selection(best), selection)))
    return options


def evaluate_cost_discovery(pool: list[Combination], preferences: list[str],
                            stay_area: str | None = None) -> CostDiscovery:
    if not pool:
        return CostDiscovery(status="unavailable", reason_code="NO_COMPLETE_TOTAL", lowest=None, preferred=None)
    lowest = min(pool, key=lambda item: (item.total, item.ids))
    preferred = min(pool, key=preference_key(preferences))
    standard = None
    if stay_flags(lowest.lodging):
        options = [item for item in pool if not stay_flags(item.lodging)]
        standard = min(options, key=lambda item: (item.total, item.ids)) if options else None
    near = None
    if is_far(lowest, stay_area):
        options = [item for item in pool if not is_far(item, stay_area)]
        near = min(options, key=lambda item: (item.total, item.ids)) if options else None
    shown = {lowest.ids, preferred.ids, standard.ids if standard is not None else None}
    preferred_selection = to_selection(preferred) if preferred.ids != lowest.ids else None
    return CostDiscovery(status="available", reason_code=None, lowest=to_selection(lowest),
                         preferred=preferred_selection,
                         preferred_step=selection_step(to_selection(lowest), preferred_selection)
                         if preferred_selection else None,
                         lowest_standard=to_selection(standard)
                         if standard is not None and standard.ids != preferred.ids else None,
                         lowest_near_airport=to_selection(near) if near is not None and near.ids not in shown else None)


def arrival_transfer(selection: Selection, stay_area: str | None) -> ArrivalTransfer | None:
    """The curated typical drive from the selected flight's arrival airport to the stay area, if known."""
    from services.planner.app.airport_groups import DRIVE_MINUTES, FAR_AIRPORT_MINUTES

    drives = DRIVE_MINUTES.get(stay_area or "", {})
    airport = selection.flight.route[-1] if selection.flight.route else None
    if airport not in drives:
        return None
    closest = min(drives, key=lambda code: (drives[code], code))
    return ArrivalTransfer(airport=airport, stay_area=stay_area, typical_drive_minutes=drives[airport],
                           closest_airport=closest, closest_drive_minutes=drives[closest],
                           far=drives[airport] - drives[closest] >= FAR_AIRPORT_MINUTES)


def with_transfers(alternative: AlternativeResult, stay_area: str | None) -> AlternativeResult:
    """Attach arrival drive times to every shown selection; money, budgets, and ranking are unchanged."""
    if not stay_area:
        return alternative

    def mark(selection: Selection | None) -> Selection | None:
        if selection is None:
            return None
        return selection.model_copy(update={"arrival_transfer": arrival_transfer(selection, stay_area)})

    budgets = [result.model_copy(update={
        "selection": mark(result.selection),
        "other_options": [other.model_copy(update={"selection": mark(other.selection)})
                          for other in result.other_options]}) for result in alternative.budget_results]
    found = alternative.cost_discovery
    if found is not None:
        found = found.model_copy(update={"lowest": mark(found.lowest), "preferred": mark(found.preferred),
                                         "lowest_standard": mark(found.lowest_standard),
                                         "lowest_near_airport": mark(found.lowest_near_airport)})
    return alternative.model_copy(update={"budget_results": budgets, "cost_discovery": found})


def evaluate_alternative(request: ConfirmedTripRequest, destination: str, envelope: ToolEnvelope) -> AlternativeResult:
    reason = None
    if envelope.payload is None:
        reason = envelope.error_code or "RETRIEVAL_FAILED"
    elif not envelope.payload.flights and not envelope.payload.lodging:
        reason = "REQUIRED_EVIDENCE_MISSING"
    elif not envelope.payload.flights:
        reason = "FLIGHTS_MISSING"
    elif not envelope.payload.lodging:
        reason = "LODGING_MISSING"
    if envelope.payload is None:
        return AlternativeResult(
            destination=destination, candidate_pool_id=None, execution_mode=envelope.execution_mode,
            provider=envelope.provider, captured_at=envelope.captured_at, availability="unavailable",
            reason_code=reason, budget_results=[BudgetResult(
                budget=decimal_string(value), status="unavailable", reason_code=reason, selection=None,
                hard_total=None, estimated_total=None, remaining=None, remaining_is_estimate=False)
                for value in request.budgets], budgets_same_selection=None,
            cost_discovery=CostDiscovery(status="unavailable", reason_code=reason, lowest=None, preferred=None)
            if request.cost_discovery else None, informational_quotes=[], evidence_refs=envelope.evidence_refs)
    combinations, informational = complete_combinations(request, destination, envelope)
    pool = strongest_tier(combinations)
    pool.sort(key=lambda item: (item.total, item.ids))
    stay_area = request.stay_areas.get(destination)
    budgets = [evaluate_budget(decimal_string(value), pool, request.preference_order, stay_area)
               for value in request.budgets]
    if reason and not pool:
        budgets = [item.model_copy(update={"reason_code": reason}) for item in budgets]
    same, step = None, None
    if len(budgets) == 2:
        picks = [result.selection for result in budgets]
        same = all(picks) and (picks[0].flight.candidate_id, picks[0].lodging.candidate_id) == (
            picks[1].flight.candidate_id, picks[1].lodging.candidate_id)
        if all(picks) and not same:
            low, high = sorted(budgets, key=lambda result: result.budget)
            step = selection_step(low.selection, high.selection)
    discovery = evaluate_cost_discovery(pool, request.preference_order, stay_area) if request.cost_discovery else None
    if reason and discovery is not None and discovery.status == "unavailable":
        discovery = discovery.model_copy(update={"reason_code": reason})
    return with_transfers(AlternativeResult(
        destination=destination, candidate_pool_id=envelope.payload.candidate_pool_id,
        execution_mode=envelope.execution_mode, provider=envelope.provider, captured_at=envelope.captured_at,
        availability="available" if pool else "unavailable", reason_code=reason or ("NO_COMPLETE_TOTAL" if not pool else None),
        budget_results=budgets, budgets_same_selection=same, budget_step=step,
        cost_discovery=discovery,
        informational_quotes=informational, evidence_refs=envelope.evidence_refs,
    ), request.stay_areas.get(destination))


def for_dates(request: ConfirmedTripRequest, outbound: date, returning: date) -> ConfirmedTripRequest:
    """The request as a fixed-date trip on one checked window of a flexible range.

    Every money and coverage rule then runs unchanged against those exact dates.
    """
    return request.model_copy(update={"outbound_date": outbound, "return_date": returning,
                                      "nights": None, "weekend_only": False})


def date_option(request: ConfirmedTripRequest, destination: str, outbound: date, returning: date,
                envelope: ToolEnvelope) -> DateOption:
    """The lowest complete total for one checked window, from the same pool rules as a fixed trip."""
    if envelope.payload is None or not envelope.payload.flights or not envelope.payload.lodging:
        reason = (envelope.error_code or "RETRIEVAL_FAILED") if envelope.payload is None else "REQUIRED_EVIDENCE_MISSING"
        return DateOption(outbound_date=outbound, return_date=returning, status="unavailable", reason_code=reason)
    combinations, _ = complete_combinations(for_dates(request, outbound, returning), destination, envelope)
    pool = strongest_tier(combinations)
    if not pool:
        return DateOption(outbound_date=outbound, return_date=returning, status="unavailable",
                          reason_code="NO_COMPLETE_TOTAL")
    # Dates are compared on standard stays: a hostel or motel must not make a date look cheapest.
    # A date with only non-standard stays still shows, flagged.
    standard = [item for item in pool if not stay_flags(item.lodging)]
    lowest = min(standard or pool, key=lambda item: (item.total, item.ids))
    return DateOption(outbound_date=outbound, return_date=returning, status="available",
                      lowest_total=money(lowest.total, lowest.basis), total_kind=lowest.kind,
                      stay_flags=stay_flags(lowest.lodging))


def choose_date(options: list[DateOption]) -> int:
    """Index of the window with the lowest compared total.

    Verified totals win over estimates, then standard stays over flagged ones, then the lower
    total, then the earlier date. With no complete total on any date, the first checked date is
    shown with its reason.
    """
    priced = [(index, item) for index, item in enumerate(options) if item.lowest_total is not None]
    if not priced:
        return 0
    return min(priced, key=lambda pair: (pair[1].total_kind != "verified", bool(pair[1].stay_flags),
                                         pair[1].lowest_total.amount, pair[1].outbound_date))[0]


def headline(alternative: AlternativeResult) -> Selection | None:
    """The lowest complete total in a destination's pool, used to compare destinations."""
    if alternative.cost_discovery is not None:
        return alternative.cost_discovery.lowest
    picks = [result.selection for result in alternative.budget_results if result.selection]
    return min(picks, key=lambda item: item.total.amount) if picks else None


def shown_picks(alternative: AlternativeResult) -> list[Selection]:
    picks = [result.selection for result in alternative.budget_results]
    picks += [other.selection for result in alternative.budget_results for other in result.other_options]
    found = alternative.cost_discovery
    if found is not None:
        picks += [found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport]
    return [pick for pick in picks if pick is not None]


def standard_headline(alternative: AlternativeResult) -> Selection | None:
    """The lowest shown total with a standard stay (no hostel, motel, rental, one-star, or unrated flag)."""
    standard = [pick for pick in shown_picks(alternative) if not pick.stay_flags]
    return min(standard, key=lambda pick: pick.total.amount) if standard else None


def compare_destinations(alternatives: list[AlternativeResult]) -> DestinationComparison | None:
    """Compare like with like: standard stays when both destinations have one, otherwise any stay."""
    if len(alternatives) != 2:
        return None
    first, second = (standard_headline(item) for item in alternatives)
    basis = "standard_stay"
    if first is None or second is None:
        first, second = (headline(item) for item in alternatives)
        basis = "any_stay"
    if first is None or second is None:
        return DestinationComparison(status="not_ranked", reason_code="COVERAGE_INCOMPLETE",
                                     lower_destination=None, difference=None, uses_estimate=False)
    uses_estimate = "estimated" in (first.total_kind, second.total_kind)
    difference = abs(first.total.amount - second.total.amount)
    lower = None
    if first.total.amount != second.total.amount:
        lower = alternatives[0].destination if first.total.amount < second.total.amount else alternatives[1].destination
    lower_pick = first if lower == alternatives[0].destination else second if lower else None
    return DestinationComparison(status="ranked", reason_code=None if lower else "SAME_TOTAL",
                                 lower_destination=lower, difference=money(difference, first.total.price_basis),
                                 uses_estimate=uses_estimate, basis=basis,
                                 lower_uses_flagged_stay=bool(lower_pick and lower_pick.stay_flags))


def display_label(alternatives: list[AlternativeResult]) -> str:
    if all(item.execution_mode == "live" for item in alternatives):
        return "Live provider prices — they can change before booking"
    if all(item.provider is None for item in alternatives):
        return "Synthetic fixture demonstration — not live offers"
    return "Sample prices (synthetic) — not current offers"


def build_plan(request: ConfirmedTripRequest, trace_id: str, plan_version_id: str,
               alternatives: list[AlternativeResult], warnings: list[str],
               weather: dict[str, WeatherContext] | None = None,
               date_options: list[DateOption] | None = None) -> PlanResult:
    """Weather attaches to its destination as context; it is never read by money, budget, or ranking code."""
    # Annual events and holidays follow the dates actually planned: the chosen window for a date range.
    chosen = next((item for item in date_options or [] if item.chosen), None)
    outbound, returning = (chosen.outbound_date, chosen.return_date) if chosen else (request.outbound_date,
                                                                                       request.return_date)
    alternatives = [item.model_copy(update={"weather": (weather or {}).get(item.destination, item.weather),
                                            "local_context": local_context(item.destination, outbound, returning)})
                    for item in alternatives]
    captured = [item.captured_at for item in alternatives if item.captured_at is not None]
    captured += [item.weather.evidence_ref.captured_at for item in alternatives if item.weather.status == "available"]
    modes = {item.execution_mode for item in alternatives}
    return PlanResult(
        schema_version=2, plan_version_id=plan_version_id, request_id=request.request_id, trace_id=trace_id,
        execution_mode="live" if modes == {"live"} else "fixture", display_label=display_label(alternatives),
        oldest_provider_capture_time=min(captured) if captured else None,
        outcome="partially_delivered" if any(item.availability == "unavailable" for item in alternatives)
        else "delivered", alternatives=alternatives,
        comparison=compare_destinations(alternatives), explanation=None,
        warnings=[*warnings, *(limit_note(item) for item in request.unsupported_items)],
        preference_order=list(request.preference_order),
        date_options=date_options or [],
        requested_hotel=hotel[0] if (hotel := named_hotel(request.unsupported_items)) else None,
        requested_hotel_match=hotel[1] if hotel else None,
        requested_hotel_can_price_alone=bool(hotel and hotel[1] == "prefer" and hotel_key(hotel[0]) not in CHAIN_BRANDS),
    )


def computed_amounts(plan: PlanResult) -> set[Decimal]:
    """Every amount an explanation may cite: totals, component prices, budgets, remainders, differences."""
    amounts = plan_level_amounts(plan)
    for alternative in plan.alternatives:
        amounts |= alternative_amounts(alternative)
    return amounts


def plan_level_amounts(plan: PlanResult) -> set[Decimal]:
    """Amounts that belong to no single destination: budgets, the comparison, and checked dates."""
    amounts = {result.budget for alternative in plan.alternatives for result in alternative.budget_results}
    if plan.comparison is not None and plan.comparison.difference is not None:
        amounts.add(plan.comparison.difference.amount)
    # Flexible dates: each checked date's compared total and its difference from the chosen date.
    chosen = next((item for item in plan.date_options if item.chosen and item.lowest_total), None)
    for item in plan.date_options:
        if item.lowest_total is not None:
            amounts.add(item.lowest_total.amount)
            if chosen is not None and item is not chosen:
                amounts.add(abs(item.lowest_total.amount - chosen.lowest_total.amount))
    return amounts


def alternative_amounts(alternative: AlternativeResult) -> set[Decimal]:
    """One destination's amounts: its totals, prices, remainders, and the differences between its options."""
    amounts: set[Decimal] = set()
    selections = []
    for result in alternative.budget_results:
        if result.remaining is not None:
            amounts.add(result.remaining.amount)
        if result.selection is not None:
            selections.append(result.selection)
        for other in result.other_options:
            amounts.add(other.remaining.amount)
            selections.append(other.selection)
    if alternative.cost_discovery is not None:
        found = alternative.cost_discovery
        selections += [item for item in (found.lowest, found.preferred, found.lowest_standard,
                                         found.lowest_near_airport) if item is not None]
    for selection in selections:
        amounts |= {selection.total.amount, selection.flight.money.amount, selection.lodging.money.amount}
    totals = sorted({item.total.amount for item in selections})
    amounts |= {abs(a - b) for a in totals for b in totals if a != b}
    return amounts


def uses_estimate(plan: PlanResult) -> bool:
    if any(item.total_kind == "estimated" for item in plan.date_options):
        return True
    for alternative in plan.alternatives:
        for result in alternative.budget_results:
            if result.estimated_total is not None:
                return True
            if any(other.selection.total_kind == "estimated" for other in result.other_options):
                return True
        if alternative.cost_discovery is not None:
            found = alternative.cost_discovery
            for item in (found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport):
                if item is not None and item.total_kind == "estimated":
                    return True
    return False

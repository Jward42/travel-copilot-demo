"""Grounded explanations: compose, check every amount, recompose once, else template.

The model sees only computed plan facts, never raw provider responses or traveler
text. Code checks the prose: every money amount must equal a computed amount, and
any estimated total must be called an estimate. Explanation problems never fail a run.
"""
import asyncio
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Awaitable, Callable

from services.common.contracts import DateOption, Explanation, PlanResult, Selection
from services.planner.app.domain import (
    STAY_FLAG_LABELS, UNVERIFIED_LABELS, alternative_amounts, computed_amounts, plan_level_amounts, uses_estimate,
)
from services.planner.app.trace import tokens_of, tracer
from services.tools.app.airports import CITIES

# Abbreviated amounts such as "$1.6k" match first and always count as violations.
MONEY = re.compile(
    r"(?:US\$|USD|\$)\s?\d[\d,]*(?:\.\d+)?\s?(?:k|K|m|M)\b"
    r"|(?:US\$|USD|\$)\s?(\d[\d,]*(?:\.\d+)?)"
    r"|(\d[\d,]*(?:\.\d+)?)\s?(?:USD|US dollars|dollars)\b")
Explainer = Callable[..., Awaitable[Any]]
UNSUPPORTED_BUDGET_COMPARISON = re.compile(
    r"\b(?:both budgets|(?:higher|bigger|larger|second) budget|no better match)\b", re.I)
UNSUPPORTED_ASSURANCE = re.compile(
    r"\b(?:safe|safety guaranteed|visa[- ]free|visa (?:is )?(?:not )?required|"
    r"refund(?:able|s? (?:are )?(?:included|guaranteed))|"
    r"(?:checked )?bags? (?:are |is )?(?:included|free|guaranteed))\b", re.I)
CITYWIDE_HOTEL_CLAIM = re.compile(
    r"\b(?:cheapest|least expensive|lowest[- ]priced|best[- ]value|best[- ]rated|top[- ]rated)\s+"
    r"(?:hotel|stay|place to stay|option)s?\s+(?:in|near|around)\b|\b(?:than|over)\s+(?:other|the other)\s+hotels\b",
    re.I)
UNAVAILABLE_REASONS = {
    "PROVIDER_ERROR": "the flight or hotel search did not respond",
    "PROVIDER_NO_RESULTS": "no flight and hotel option was found for the checked dates",
    "FIXTURE_NOT_AVAILABLE": "recorded sample prices do not cover this trip",
    "ARRIVAL_DATE_UNAVAILABLE": "the flight landing date could not be verified",
    "NO_COMPLETE_TOTAL": "a complete flight and hotel total could not be verified",
}
# A slow model never holds up a computed plan: past this budget the template is delivered instead.
ATTEMPT_BUDGET_SECONDS = float(os.environ.get("EXPLANATION_BUDGET_SECONDS", 15))


def usd(amount: Decimal) -> str:
    return f"USD {amount:,.2f}"


def check_explanation(text: str, plan: PlanResult) -> list[str]:
    allowed = computed_amounts(plan)
    violations = []
    if UNSUPPORTED_ASSURANCE.search(text):
        violations.append("unsupported safety, visa, refund, or baggage assurance")
    if plan.requested_hotel_match == "only" and CITYWIDE_HOTEL_CLAIM.search(text):
        # Only the named hotel was searched, so no claim about the city's other hotels holds.
        violations.append("compares the named hotel with hotels that were not searched")
    for match in MONEY.finditer(text):
        raw = match.group(1) or match.group(2)
        try:
            amount = Decimal(raw.replace(",", "")) if raw else None
        except InvalidOperation:
            amount = None
        if amount is None or amount not in allowed:
            violations.append(f"amount not in the plan: {match.group(0).strip()}")
    if uses_estimate(plan) and "estimat" not in text.lower():
        violations.append("an estimated total is not called an estimate")
    if not any(len(alternative.budget_results) == 2 for alternative in plan.alternatives) \
            and UNSUPPORTED_BUDGET_COMPARISON.search(text):
        violations.append("a budget comparison is claimed without two budgets")
    flags, names = flagged_stays(plan)
    # A name such as "Green Tortoise Hostel" does not count: the text must say what the stay is.
    unnamed = text.lower()
    for name in sorted(names, key=len, reverse=True):
        unnamed = unnamed.replace(name.lower(), " ")
    for flag in sorted(flags):
        if STAY_FLAG_WORDS[flag] not in unnamed:
            violations.append(f"a selected stay is {STAY_FLAG_LABELS[flag]} but the text does not say so")
    for transfer in far_transfers(plan):
        # A far arrival airport is flagged, never re-ranked, so the traveler must be told.
        if not re.search(rf"\b{transfer.airport}\b", text) or not DRIVE_WORDS.search(text) \
                or not re.search(rf"\b{transfer.typical_drive_minutes}\b", text):
            violations.append(f"a selected flight lands at {transfer.airport}, a typical "
                              f"{transfer.typical_drive_minutes}-minute drive to {transfer.stay_area}, "
                              "but the text does not say so")
    violations += attribution_violations(text, plan)
    if plan.date_options and not states_dates_checked(text, len(plan.date_options)):
        violations.append(f"the text does not say that {len(plan.date_options)} start dates were checked")
    hotel_nights = {pick.hotel_nights for pick in shown_selections(plan) if pick.hotel_nights is not None}
    for match in re.finditer(r"\b(?:hotel|lodging)\b[^.!?]{0,70}?\b(\d+)\s+nights?\b", text, re.I):
        if int(match.group(1)) not in hotel_nights:
            violations.append("hotel nights are not supported by the selected stay")
    shown_codes = sorted({code for code in INTERNAL_CODES if re.search(rf"\b{code}\b", text)})
    if shown_codes:
        violations.append(f"internal codes shown to the traveler: {', '.join(shown_codes)}")
    if not text.strip():
        violations.append("empty explanation")
    return violations


SENTENCE = re.compile(r"(?<=[.!?])\s+")
CHEAPER = re.compile(r"\b(?:cheaper|less expensive|lower|less)\b", re.I)
PRICIER = re.compile(r"\b(?:more expensive|pricier|higher|costs? more)\b", re.I)


def destination_names(alternative) -> list[str]:
    """Ways a text may name a destination: its code, its city, and its stay area."""
    names = {alternative.destination, CITIES.get(alternative.destination, "").split(",")[0]}
    place = place_name(alternative)
    if place != alternative.destination:
        names.add(place.split(" (")[0])
    return [name for name in names if name]


def _mentions(sentence: str, alternative) -> list[int]:
    return sorted(match.start() for name in destination_names(alternative)
                  for match in re.finditer(rf"\b{re.escape(name)}\b", sentence, re.I))


def _first_mention(sentence: str, alternative) -> int | None:
    found = _mentions(sentence, alternative)
    return found[0] if found else None


def attribution_violations(text: str, plan: PlanResult) -> list[str]:
    """With two destinations, an amount must belong to the destination its sentence names.

    The plain amount check accepts any amount found anywhere in the plan, so swapping Seattle's and
    Portland's totals passed it. A sentence that names one destination may cite only that
    destination's amounts or plan-wide ones (budgets, the comparison, checked dates). A comparison
    sentence that names both must put the cheaper one first when it says cheaper, or the pricier one
    first when it says more expensive. In a sentence that names both, each amount belongs to the
    destination named most recently before it ("Seattle's is USD 862 and Portland's USD 1,071").
    """
    if len(plan.alternatives) != 2:
        return []
    shared = plan_level_amounts(plan)
    own = {item.destination: alternative_amounts(item) for item in plan.alternatives}
    comparison = plan.comparison
    violations = []
    for sentence in SENTENCE.split(text):
        mentions = {item.destination: _first_mention(sentence, item) for item in plan.alternatives}
        named = [code for code, index in mentions.items() if index is not None]
        amounts = [amount for amount in _amounts(sentence) if amount is not None]
        if len(named) == 1:
            stray = [amount for amount in amounts if amount not in own[named[0]] | shared]
            violations += [f"amount {usd(amount)} is attributed to {named[0]} but is not one of its amounts"
                           for amount in stray]
        if len(named) == 2:
            positions = {code: _mentions(sentence, item) for item in plan.alternatives
                         for code in [item.destination]}
            for match in MONEY.finditer(sentence):
                amount = _amounts(match.group(0))[0] if _amounts(match.group(0)) else None
                before = [(index, code) for code, found in positions.items() for index in found
                          if index < match.start()]
                if amount is None or not before or amount in shared:
                    continue
                code = max(before)[1]
                if amount not in own[code]:
                    violations.append(f"amount {usd(amount)} is attributed to {code} but is not one of its amounts")
        if (len(named) == 2 and comparison is not None and comparison.lower_destination
              and comparison.difference is not None and comparison.difference.amount in amounts):
            first = min(named, key=lambda code: mentions[code])
            cheaper, pricier = bool(CHEAPER.search(sentence)), bool(PRICIER.search(sentence))
            if cheaper != pricier and (first == comparison.lower_destination) != cheaper:
                violations.append(f"the comparison names the wrong destination as cheaper: "
                                  f"{comparison.lower_destination} is lower")
    return violations


def _amounts(sentence: str) -> list[Decimal | None]:
    found = []
    for match in MONEY.finditer(sentence):
        raw = match.group(1) or match.group(2)
        try:
            found.append(Decimal(raw.replace(",", "")) if raw else None)
        except InvalidOperation:
            found.append(None)
    return found


DRIVE_WORDS = re.compile(r"\b(?:drive|driving|minutes?|far|farther|further)\b", re.I)


def shown_selections(plan: PlanResult) -> list[Selection]:
    picks = []
    for alternative in plan.alternatives:
        for result in alternative.budget_results:
            picks += [result.selection, *(other.selection for other in result.other_options)]
        if alternative.cost_discovery is not None:
            found = alternative.cost_discovery
            picks += [found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport]
    return [pick for pick in picks if pick is not None]


def place_name(alternative) -> str:
    """"Irvine (SNA)" for a destination with a stay area, else its code."""
    for result in alternative.budget_results:
        for pick in [result.selection, *(other.selection for other in result.other_options)]:
            if pick is not None and pick.arrival_transfer is not None:
                return f"{pick.arrival_transfer.stay_area.split(',')[0]} ({alternative.destination})"
    found = alternative.cost_discovery
    for pick in ([found.lowest, found.preferred, found.lowest_standard] if found else []):
        if pick is not None and pick.arrival_transfer is not None:
            return f"{pick.arrival_transfer.stay_area.split(',')[0]} ({alternative.destination})"
    return alternative.destination


def far_transfers(plan: PlanResult) -> list:
    """Distinct far arrival airports among the shown selections."""
    seen, found = set(), []
    for pick in shown_selections(plan):
        transfer = pick.arrival_transfer
        if transfer is not None and transfer.far and transfer.airport not in seen:
            seen.add(transfer.airport)
            found.append(transfer)
    return found


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def states_dates_checked(text: str, count: int) -> bool:
    """A flexible-date result is the lowest among the dates checked, so the text must say how many."""
    number = rf"(?:{count}|{NUMBER_WORDS.get(count, count)})"
    return re.search(rf"\b{number}\b(?:\W+\w+){{0,2}}?\W+dates?\b", text, re.I) is not None


def _day(option: DateOption) -> str:
    return f"{option.outbound_date:%B} {option.outbound_date.day}"


def _dates_sentence(plan: PlanResult) -> str | None:
    """Which checked dates won and by how much; unchecked dates are never described."""
    options = plan.date_options
    chosen = next((item for item in options if item.chosen and item.lowest_total), None)
    if chosen is None:
        return (f"None of the {len(options)} start dates checked has a complete total." if options else None)
    kind = "" if not chosen.stay_flags else f" (the stay is {' and '.join(STAY_FLAG_LABELS[f] for f in chosen.stay_flags)})"
    estimate = ", an estimated total" if chosen.total_kind == "estimated" else ""
    basis = "with a standard hotel " if not chosen.stay_flags else ""
    sentence = (f"Of the {len(options)} start dates checked, {_day(chosen)} to "
                f"{chosen.return_date:%B} {chosen.return_date.day} has the lowest total {basis}at "
                f"{usd(chosen.lowest_total.amount)}{kind}{estimate}.")
    others = sorted(item.lowest_total.amount - chosen.lowest_total.amount for item in options
                    if item.lowest_total is not None and item is not chosen)
    if others:
        sentence += (f" The other dates checked cost {usd(others[0])} more"
                     if len(others) == 1 or others[0] == others[-1]
                     else f" The other dates checked cost {usd(others[0])} to {usd(others[-1])} more")
        sentence += "; dates in your range that were not checked may differ."
    return sentence


OTHER_OPTION_LEADS = {"LOWEST_WITHIN_BUDGET": "Also within that budget, the lowest total is",
                      "STANDARD_STAY_WITHIN_BUDGET": "Also within that budget, with a standard hotel:",
                      "NEAR_AIRPORT_WITHIN_BUDGET": "Also within that budget, landing at a nearer airport:"}

# Machine codes from the plan facts; the traveler sees their meanings instead.
OTHER_OPTION_MEANINGS = {"LOWEST_WITHIN_BUDGET": "the lowest total within this budget",
                         "STANDARD_STAY_WITHIN_BUDGET": "the best option within this budget with a standard hotel",
                         "NEAR_AIRPORT_WITHIN_BUDGET": "the best option within this budget landing at a nearer airport"}
INTERNAL_CODES = {*UNVERIFIED_LABELS, *STAY_FLAG_LABELS, *OTHER_OPTION_MEANINGS}

# The word a traveler must see for each flag; a flagged stay is never presented as an ordinary hotel.
STAY_FLAG_WORDS = {"HOSTEL": "hostel", "MOTEL": "motel", "VACATION_RENTAL": "vacation rental",
                   "ONE_STAR": "one-star", "UNRATED": "unrated"}


def flagged_stays(plan: PlanResult) -> tuple[set[str], set[str]]:
    """Flags of every shown selection, and every shown stay name."""
    flags, names = set(), set()
    for alternative in plan.alternatives:
        picks = [result.selection for result in alternative.budget_results]
        picks += [other.selection for result in alternative.budget_results for other in result.other_options]
        if alternative.cost_discovery is not None:
            found = alternative.cost_discovery
            picks += [found.lowest, found.preferred, found.lowest_standard, found.lowest_near_airport]
        for pick in picks:
            if pick is not None:
                flags.update(pick.stay_flags)
                names.add(pick.lodging.label)
    return flags, names


def _selection_line(selection: Selection) -> str:
    line = (f"{selection.flight.label} ({usd(selection.flight.money.amount)}) and {selection.lodging.label} "
            f"({usd(selection.lodging.money.amount)}) for {usd(selection.total.amount)}")
    if selection.arrival_date and selection.check_in and selection.check_out and selection.hotel_nights is not None:
        line += (f" (flight lands {selection.arrival_date:%B} {selection.arrival_date.day}; hotel "
                 f"{selection.check_in:%B} {selection.check_in.day}–{selection.check_out:%B} "
                 f"{selection.check_out.day}, {selection.hotel_nights} nights)")
    transfer = selection.arrival_transfer
    if transfer is not None and transfer.far:
        line += (f" (the flight lands at {transfer.airport}, a typical {transfer.typical_drive_minutes}-minute "
                 f"drive to {transfer.stay_area.split(',')[0]}, against about {transfer.closest_drive_minutes} "
                 f"minutes from {transfer.closest_airport})")
    elif transfer is not None:
        line += (f" (lands at {transfer.airport}, about {transfer.typical_drive_minutes} minutes' drive to "
                 f"{transfer.stay_area.split(',')[0]})")
    if selection.stay_flags:
        line += f" (the stay is {' and '.join(STAY_FLAG_LABELS[flag] for flag in selection.stay_flags)})"
    if selection.total_kind == "estimated":
        # The page explains unconfirmed items once per plan; the sentence only labels the estimate.
        line += ", an estimated total"
    return line


def _step_changes(step) -> str:
    changes = [f"the flight changes ({step.flight_change})" if step.flight_change else "the flight is unchanged",
               f"the stay changes ({step.stay_change})" if step.stay_change else "the stay is unchanged"]
    return "; ".join(changes)


def template_explanation(plan: PlanResult) -> str:
    """Deterministic text from plan fields; it always passes `check_explanation`."""
    sentences = [line for line in [_dates_sentence(plan)] if line]
    for alternative in plan.alternatives:
        place = place_name(alternative)
        if alternative.availability == "unavailable":
            if alternative.reason_code == "PROVIDER_CURRENCY_MISMATCH":
                sentences.append(f"For {place}, the provider returned prices in another currency, "
                                 "so I did not use them for a trip total.")
            else:
                reason = UNAVAILABLE_REASONS.get(
                    alternative.reason_code, "a complete flight and hotel total could not be verified")
                sentences.append(f"For {place}, a complete trip total is unavailable: {reason}.")
            continue
        if alternative.cost_discovery is not None:
            found = alternative.cost_discovery
            if found.lowest is None:
                sentences.append(f"For {place}, no complete flight-and-lodging total could be formed from "
                                 "the retrieved options.")
            else:
                sentences.append(f"For {place}, the lowest complete option is {_selection_line(found.lowest)}.")
                if found.preferred is not None:
                    step = found.preferred_step
                    sentences.append(f"Following your preferences instead: {_selection_line(found.preferred)}"
                                     + (f"; it costs {usd(step.extra.amount)} more: {_step_changes(step)}"
                                        if step is not None and step.costs_more else "") + ".")
                if found.lowest_standard is not None:
                    sentences.append(f"With a standard hotel, the lowest is {_selection_line(found.lowest_standard)}.")
                if found.lowest_near_airport is not None:
                    sentences.append(f"Landing at a nearer airport, the lowest is "
                                     f"{_selection_line(found.lowest_near_airport)}.")
        for result in alternative.budget_results:
            budget = usd(result.budget)
            if result.selection is None:
                reason = ("no complete total is available" if result.status == "unavailable"
                          else "the cheapest complete option costs more")
                sentences.append(f"For {place} with a {budget} budget, nothing fits: {reason}.")
            else:
                left = usd(result.remaining.amount)
                left_label = "an estimated " + left if result.remaining_is_estimate else left
                sentences.append(f"For {place} with a {budget} budget: {_selection_line(result.selection)}, "
                                 f"leaving {left_label}.")
                for other in result.other_options:
                    sentences.append(f"{OTHER_OPTION_LEADS[other.reason]} {_selection_line(other.selection)}.")
        if alternative.budget_step is not None:
            sentences.append(f"The higher budget spends {usd(alternative.budget_step.extra.amount)} more: "
                             f"{_step_changes(alternative.budget_step)}.")
        if alternative.budgets_same_selection:
            sentences.append(f"Both budgets pick the same option for {place}: the retrieved options contain "
                             "no better match for your preferences at the higher budget.")
    line = comparison_sentence(plan)
    if line:
        sentences.append(line)
    return " ".join(sentences)


def comparison_sentence(plan: PlanResult) -> str | None:
    """The destination comparison, written by code; the model quotes it rather than composing one."""
    comparison = plan.comparison
    if comparison is None:
        return None
    if comparison.status == "not_ranked":
        return "The destinations are not ranked because one has no complete total."
    if comparison.lower_destination is None:
        return "Both destinations have the same lowest total."
    estimate = " (using an estimate)" if comparison.uses_estimate else ""
    basis = " comparing standard hotels" if comparison.basis == "standard_stay" else ""
    flagged = " (its lower total uses a hostel or similar stay)" if comparison.lower_uses_flagged_stay else ""
    return (f"{comparison.lower_destination} is lower by {usd(comparison.difference.amount)}"
            f"{basis}{flagged}{estimate}.")


def explanation_facts(plan: PlanResult) -> dict:
    """The only plan data a model sees: computed outcomes and short sanitized labels."""
    # Weather is shown beside each destination, not narrated: nothing checks a model's weather claims yet.
    hidden = {"evidence_refs", "informational_quotes", "candidate_pool_id", "captured_at", "provider", "weather",
              "local_context"}

    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key not in hidden}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    facts = strip(plan.model_dump(mode="json", include={"alternatives", "comparison", "date_options"}))
    facts["preference_order"] = plan.preference_order
    facts["hotel_night_rule"] = ("Hotel check-in uses the flight's destination-local arrival date when provided, "
                                 "or the outbound date when it is missing. Checkout is the return departure date.")
    if comparison_sentence(plan):
        facts["comparison_sentence"] = comparison_sentence(plan)
    if plan.date_options:
        facts["dates_checked"] = len(plan.date_options)
    names = {item.destination: place_name(item) for item in plan.alternatives if place_name(item) != item.destination}
    if names:
        facts["destination_names"] = names
    facts["unverified_item_meanings"] = UNVERIFIED_LABELS
    facts["stay_flag_meanings"] = STAY_FLAG_LABELS
    facts["other_option_meanings"] = OTHER_OPTION_MEANINGS
    if far_transfers(plan):
        facts["arrival_transfer_meaning"] = (
            "Typical drive in minutes from the arrival airport to the stay area, without heavy traffic; not live "
            "traffic and not in any total. far is true when it is 30 or more minutes beyond the closest airport.")
    return facts


async def explain(plan: PlanResult, explainer: Explainer | None, config: dict | None = None,
                  on_event: Callable[[str, dict], None] | None = None) -> Explanation:
    log = on_event or (lambda *_: None)
    trace = tracer()
    if explainer is None:
        async with trace.step("explain", "template_explanation", "code", "Use the code-written explanation") as step:
            step.output = {"reason": "no model is configured for explanations"}
            return Explanation(text=template_explanation(plan), source="template", attempts=0, violations=[])
    facts = explanation_facts(plan)
    violations: list[str] = []
    attempts = 0
    for attempt in (1, 2):
        attempts = attempt
        title = "Rewrite the explanation with the failed checks listed" if violations else "Phrase the computed facts"
        try:
            async with trace.step("explain", "write_explanation", "llm", title,
                                  {"attempt": attempt, "violations_to_fix": violations}) as step:
                answer = await asyncio.wait_for(explainer(facts=facts, violations=violations, config=config),
                                                ATTEMPT_BUDGET_SECONDS)
                step.tokens = tokens_of(answer)
                step.output = {"model": getattr(answer, "model", None),
                               "text": str(getattr(answer, "text", answer)).strip()}
        except Exception as exc:
            log("explanation_model_error", {"attempt": attempt, "error_type": type(exc).__name__})
            break
        text = str(getattr(answer, "text", answer)).strip()
        if hasattr(answer, "model"):
            log("model_call", {"purpose": "explain", "model": answer.model, "prompt_version": answer.prompt_version,
                               "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens,
                               "latency_ms": answer.latency_ms, "reserve_ms": getattr(answer, "reserve_ms", 0),
                               "prompt_ms": getattr(answer, "prompt_ms", 0), "outcome": "ok"})
        async with trace.step("check", "check_explanation", "code",
                              "Check every amount, label, and attribution against computed values",
                              {"attempt": attempt}) as step:
            found = check_explanation(text, plan)
            if found:
                step.status = "blocked"
                for violation in found:
                    step.check("explanation_matches_computed_values", False, violation)
            else:
                step.check("explanation_matches_computed_values", True, "every amount is a computed amount")
            step.output = {"violations": len(found), "next": "show it" if not found else
                           "ask for one rewrite" if attempt == 1 else "use the code-written template"}
        log("explanation_check", {"attempt": attempt, "violations": found})
        if not found:
            return Explanation(text=text, source="model", attempts=attempt, violations=violations)
        violations = found
    log("explanation_fallback", {"violations": violations})
    async with trace.step("explain", "template_explanation", "code", "Use the code-written explanation") as step:
        text = template_explanation(plan)
        step.output = {"reason": "the model's explanation did not pass the checks" if violations
                       else "the model was unavailable"}
    return Explanation(text=text, source="template", attempts=attempts, violations=violations)

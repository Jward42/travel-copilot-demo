"""Deterministic intake rules: merge extracted fields, find blocking issues, and hand off.

The model only proposes field values. This module decides what is missing or
conflicting, which questions to ask, and whether a confirmed draft can be planned.
"""
import re
from calendar import month_name
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, Field

from services.common.contracts import (
    GROUP_TRAVEL_MESSAGE, MAX_DATE_WINDOW_DAYS, MAX_TRAVELERS, DestinationSuggestion, DraftFields, TripDraft,
)
from services.planner.app.airport_catalog import (
    airport_named, airports, cities_named, city_of, countries_named, country_code_name, country_of, is_airport, is_country,
    major_airports, region_name, region_of, regions_named,
)
from services.planner.app.airport_groups import CITY_CODES, PLACES, destination_named, place_for
from services.planner.app.casual_dates import (
    fixed_span_dates, holiday_window, month_part_window, states_fixed_span, this_weekend,
)
from services.planner.app.place_aliases import english_place, with_english_places
from services.planner.app.regions import ChoicePlace, choice_place, island_named, region_place
from services.planner.app.date_windows import MAX_CHECKED_DATES, start_dates
from services.planner.app.unsupported import ExtractedUnsupportedItem, LIMITS, blocking_questions, disclosure_notes, merge_items
from services.tools.app.airports import CITIES

MAX_CLARIFICATION_ROUNDS = 3  # consecutive turns without progress before the stalled message
MAX_INTAKE_TURNS = 8  # total clarification turns for one request, against runaway loops
MAX_ALTERNATIVES = 2
DEFAULT_PREFERENCES = ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price", "stable_option_id"]
AIRPORT_CODE = re.compile(r"^[A-Z]{3}$")
GROUP_ORDER = ("unsupported", "route", "dates", "party", "budget")
ISSUE_LABELS = {
    "origin_missing": "departure airport", "origin_ambiguous": "departure airport",
    "origin_invalid": "departure airport",
    "destination_missing": "destination", "destination_ambiguous": "destination airport",
    "destination_invalid": "destination airport", "destination_is_origin": "a destination different from your departure airport",
    "too_many_destinations": "one or two destinations", "duplicate_destinations": "distinct destinations",
    "dates_missing": "departure and return dates", "dates_conflict": "departure and return dates",
    "dates_past": "upcoming travel dates", "date_unclear": "the corrected travel date",
    "nights_missing": "how many nights the trip should be", "nights_invalid": "a trip length that fits the dates",
    "date_range_too_long": "a date range of two months or less",
    "flexible_dates_two_destinations": "one destination for flexible dates, or fixed dates",
    "no_weekend_in_range": "a date range that includes a weekend",
    "party_missing": "number of adults and rooms", "party_invalid": "number of adults and rooms",
    "party_conflict": "number of adults and rooms", "adults_missing": "number of adults",
    "rooms_unsupported": "one hotel room (prices cover one room for now)",
    "rooms_missing": "number of rooms",
    "party_too_large": "a party of up to 6 travelers",
    "budget_missing": "a budget or a request for a cost estimate", "budget_invalid": "budget in US dollars",
    "budget_meaning_unclear": "a total trip budget",
    "budget_currency_unsupported": "a budget in US dollars",
    "budget_currency_conflict": "one currency for the budget",
    "one_way_unsupported": "a return date (round trips only)",
    "too_many_budgets": "one or two budgets", "duplicate_budgets": "distinct budget amounts",
}


# The simplest way to answer each open question, for a conversation that has stopped making progress.
ISSUE_HINTS = {
    "origin_ambiguous": "tell me the departure airport code, like SFO",
    "origin_missing": "tell me the departure city or airport code, like SFO",
    "origin_invalid": "tell me the departure airport code, like SFO",
    "destination_ambiguous": "tell me the airport code, like HNL for Honolulu",
    "destination_missing": "name a city or airport code, like Seattle or SEA",
    "destination_invalid": "tell me the airport code, like SEA",
    "too_many_destinations": "name the two places to compare",
    "dates_missing": "give both dates, like May 14 to 17",
    "dates_conflict": "give both dates in order, like May 14 to 17",
    "dates_past": "give upcoming dates, like May 14 to 17",
    "date_unclear": "write the dates with month names, like May 14 to 17",
    "nights_missing": "say how many nights, like 3 nights",
    "nights_invalid": "give the exact dates, like December 24 to 29, or a shorter trip length",
    "flexible_dates_two_destinations": "name one destination, or give fixed dates",
    "party_missing": "say the numbers, like 2 adults, 1 room",
    "adults_missing": "say the number of adults, like 2 adults",
    "rooms_missing": "say 1 room",
    "rooms_unsupported": "say that one room is fine",
    "budget_missing": "say a total in US dollars, or 'estimate the cost'",
    "budget_meaning_unclear": "say one total in US dollars for the whole trip",
    "budget_invalid": "say a total in US dollars, like $3,000",
    "budget_currency_unsupported": "say the total in US dollars",
}


def _limit_labels(codes: list[str]) -> str:
    if any(code.startswith("unsupported_") for code in codes):
        limits = [LIMITS[code.removeprefix("unsupported_")][0] for code in codes
                  if code.removeprefix("unsupported_") in LIMITS]
        return " ".join(dict.fromkeys(limits))
    labels = list(dict.fromkeys(ISSUE_LABELS.get(code, "trip details") for code in codes)) or ["trip details"]
    return "I still need these details to plan your trip: " + "; ".join(labels) + "."


def _hint(codes: list[str]) -> str:
    hint = next((ISSUE_HINTS[code] for code in codes if code in ISSUE_HINTS), None)
    return f" The quickest way: {hint}." if hint else ""


def stalled_message(codes: list[str]) -> str:
    """Shown when several turns in a row settled nothing. The draft stays, and the conversation stays open."""
    if any(code.startswith("unsupported_") for code in codes):
        return _limit_labels(codes) + " Say yes to continue with the supported comparison, or tell me what to change."
    return "We've gone back and forth without settling this. " + _limit_labels(codes) + _hint(codes)


def clarification_limit_message(codes: list[str]) -> str:
    """The kind ending at the hard turn cap or the model-call cap: the draft stays visible, nothing is discarded."""
    if any(code.startswith("unsupported_") for code in codes):
        return (_limit_labels(codes) + " This request has reached its limit of replies; please open a fresh one "
                "if you'd like the supported comparison.")
    hint = next((ISSUE_HINTS[code] for code in codes if code in ISSUE_HINTS), None)
    return ("This request has reached its limit of replies. " + _limit_labels(codes)
            + " Your details above are kept; please open a fresh request that includes them"
            + (f", and {hint}." if hint else "."))


class ExtractionResult(BaseModel):
    """Fields a model may propose from one traveler message; empty means not stated."""

    origin: str | None = Field(None, description="3-letter IATA code of the departure airport")
    origin_ambiguous: str | None = Field(None, description="Departure place with several major airports")
    destinations: list[str] = Field(default_factory=list, description="IATA codes of all destinations after this message")
    destinations_ambiguous: list[str] = Field(default_factory=list, description="Destination places with several major airports")
    outbound_date: str | None = Field(None, description="Departure date, YYYY-MM-DD")
    return_date: str | None = Field(None, description="Return date, YYYY-MM-DD")
    window_start: str | None = Field(None, description="Earliest possible departure, YYYY-MM-DD, when the traveler gives a range of possible dates instead of fixed dates")
    window_end: str | None = Field(None, description="Latest possible return, YYYY-MM-DD, for a range of possible dates")
    nights: int | None = Field(None, description="Trip length in nights when the dates are a range")
    weekend_only: bool = Field(False, description="True if the traveler wants a weekend trip within the date range")
    adults: int | None = Field(None, description="Number of adult travelers")
    rooms: int | None = Field(None, description="Number of hotel rooms")
    budgets: list[str] = Field(default_factory=list, description="Budget amounts as stated, as decimal strings; do not multiply a per-person amount. Use budget_basis for its meaning.")
    budget_basis: Literal["total", "per_person"] | None = Field(None, description="Set per_person when each traveler has this budget; otherwise total for an explicitly total trip budget. Empty if no basis is stated.")
    budget_issue: Literal["hotel_per_night", "separate_caps", "range", "points", "implausible"] | None = Field(
        None, description="Flag a hotel per-night cap, separate flight and hotel caps, a budget range, points or miles, or a budget that looks implausible for the stated trip. Never compute or change an amount.")
    cost_discovery: bool = Field(False, description="True only if the traveler asks what the trip would cost or has no budget")
    suggestions_requested: bool = Field(False, description="True if the traveler explicitly asks for destination ideas")
    top_priority: Literal["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price"] | None = Field(
        None, description="What the traveler says matters most: nonstop flights, a better-rated hotel, or the lowest "
                          "total price. Empty unless the traveler states a priority.")
    interests: list[str] = Field(default_factory=list, description="Up to five short trip interests the traveler "
                                 "states, such as hiking, food, museums, or no beaches. Empty unless stated.")
    children: int | None = Field(None, description="Number of children or infants traveling, when stated; they are "
                                 "not counted in adults")
    one_way: bool = Field(False, description="True if the traveler asks for a one-way trip with no return")
    multi_city: bool = Field(False, description="True if the traveler wants to visit several destinations in one "
                             "trip (for example Tokyo, then Kyoto), rather than compare them as alternatives")
    budget_currency: str | None = Field(None, description="3-letter currency code when the traveler states the budget "
                                        "in a currency other than US dollars, such as EUR or CAD; empty for US dollars")
    unsupported_items: list[ExtractedUnsupportedItem] = Field(default_factory=list, description=(
        "Every request this app cannot price or verify. Give its fixed kind, required/preferred/unclear strength, "
        "and a short exact phrase from the latest message. Include named hotels, cabin, airline, bags, car, "
        "activities, hotel requirements, partial stays, multiple trips/origins, safety, visa, and accessibility."))
    accepts_alternative: bool = Field(False, description=(
        "True only when this reply accepts a previously offered supported alternative, such as economy seats "
        "or comparing without a required car. Do not set for a new request or an answer with a new requirement."))


class SuggestionProposal(BaseModel):
    place: str = Field(description="A real destination city or a specifically named airport")
    airport_code: str | None = Field(None, description="Known 3-letter destination airport code, if unambiguous")
    reason: str = Field(description="One short reason to consider this place, without prices or amounts")


class SuggestionResult(BaseModel):
    suggestions: list[SuggestionProposal] = Field(default_factory=list)


@dataclass(frozen=True)
class Issue:
    code: str
    group: str
    question: str


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _code(value: str | None) -> str | None:
    return value.strip().upper() if value and value.strip() else None


# Cities with several major airports. An airport here counts as chosen only when the traveler's
# message names its code or one of its names; otherwise the place is ambiguous.
METRO_AIRPORTS = {
    "New York": {"NYC": (), "JFK": ("kennedy",), "LGA": ("laguardia", "la guardia"), "EWR": ("newark",)},
    "Chicago": {"CHI": (), "ORD": ("o'hare", "ohare"), "MDW": ("midway",)},
    "Dallas": {"DFW": ("fort worth",), "DAL": ("love field",)},
    "Houston": {"IAH": ("intercontinental", "bush"), "HOU": ("hobby",)},
    "Washington DC": {"WAS": (), "IAD": ("dulles",), "DCA": ("reagan", "national"), "BWI": ("baltimore",)},
    "London": {"LON": (), "LHR": ("heathrow",), "LGW": ("gatwick",), "STN": ("stansted",), "LTN": ("luton",),
               "LCY": ("london city",)},
    "Paris": {"PAR": (), "CDG": ("charles de gaulle", "de gaulle"), "ORY": ("orly",)},
    "Tokyo": {"TYO": (), "NRT": ("narita",), "HND": ("haneda",)},
    "Milan": {"MIL": (), "MXP": ("malpensa",), "LIN": ("linate",)},
    # Curated nearby-airport groups: an unnamed airport here becomes its group, not a question.
    "Los Angeles": {"LAX": (), "BUR": ("burbank",), "LGB": ("long beach",), "SNA": ("john wayne", "santa ana")},
    "Bay Area": {"SFO": ("san francisco",), "SJC": ("san jose",)},
}
METRO_OF = {code: (metro, names) for metro, airports in METRO_AIRPORTS.items() for code, names in airports.items()}
# Cities with one major commercial airport. A model that marks one of these ambiguous is overruled,
# so the traveler is not asked a question with only one sensible answer.
SINGLE_AIRPORT_CITIES = {
    "sapporo": "CTS", "guam": "GUM", "frankfurt": "FRA", "seattle": "SEA", "portland": "PDX", "denver": "DEN", "austin": "AUS", "atlanta": "ATL", "boston": "BOS",
    "phoenix": "PHX", "las vegas": "LAS", "vegas": "LAS", "san diego": "SAN", "nashville": "BNA",
    "new orleans": "MSY", "philadelphia": "PHL", "charlotte": "CLT", "salt lake city": "SLC",
    "minneapolis": "MSP", "honolulu": "HNL", "orlando": "MCO", "detroit": "DTW", "st. louis": "STL",
    "tampa": "TPA", "san antonio": "SAT", "sacramento": "SMF", "vancouver": "YVR", "san francisco": "SFO",
    "anchorage": "ANC", "boise": "BOI", "maui": "OGG", "kahului": "OGG", "kona": "KOA", "kauai": "LIH",
    "lihue": "LIH", "sydney": "SYD",
    # Hawaiian islands with one airport; the Big Island (Kona or Hilo) asks (regions.py).
    "oahu": "HNL", "hilo": "ITO", "kailua-kona": "KOA", "molokai": "MKK", "lanai": "LNY",
    # Neighborhoods and landmarks travelers name as the destination.
    "waikiki": "HNL", "san jose": "SJC", "las vegas strip": "LAS", "vegas strip": "LAS", "the strip": "LAS",
    "downtown seattle": "SEA",
}

IDEA_INTENT = re.compile(r"\b(?:suggest|recommend|ideas?|where (?:should|could|can) (?:we|i) go|anywhere|no destination|don't know where|not sure where)\b", re.I)
AMOUNT = re.compile(r"(?:[$€£¥]|\b(?:USD|EUR|GBP|CAD)\b|\d)", re.I)
NEXT_WEEKEND = re.compile(r"\bnext weekend\b", re.I)
USD_STATED = re.compile(r"(?<![A-Za-z])\$|\bUSD\b|\bU\.?S\.? dollars?\b", re.I)
NUMBER = r"\d[\d,]*(?:\.\d+)?"
EXPLICIT_CURRENCY_WORDS = {
    "USD": (r"U\.?S\.? dollars?",),
    "CAD": ("Canadian dollars?",),
    "AUD": ("Australian dollars?",),
    "NZD": ("NZ", "New Zealand dollars?"),
    "MXN": ("MX", "Mexican pesos?"),
    "HKD": ("HK", "Hong Kong dollars?"),
    "SGD": ("S", "Singapore dollars?"),
    "EUR": ("euros?",),
    "GBP": ("British pounds?", "pounds?"),
    "JPY": ("Japanese yen", "yen"),
    "CNY": ("Chinese yuan", "yuan"),
    "INR": ("Indian rupees?", "rupees?"),
    "CHF": ("Swiss francs?", "francs?"),
    "KRW": ("Korean won", "won"),
}
# Currency names that are also everyday words or letters ("we won 500", "50 pounds of luggage",
# "it's 2000"): they name the budget's currency only when attached to one of its amounts.
EVERYDAY_CURRENCY_WORDS = {"pounds?", "won", "francs?", "S", "NZ", "MX", "HK"}
PREFIX_DOLLARS = {"USD": "US", "CAD": "(?:C|CA)", "AUD": "A", "NZD": "NZ",
                  "MXN": "MX", "HKD": "HK", "SGD": "S"}
EXPLICIT_CALENDAR_DATE = re.compile(
    r"\b20\d{2}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\b", re.I)
NUMERIC_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
ISO_DATE = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")
NAMED_DATE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})(?:,?\s+(20\d{2}))?\b", re.I)


def _numeric_date_order(message: str, locale: str | None) -> tuple[str | None, bool]:
    """Use an unambiguous date in this message before a browser language default."""
    orders = set()
    for match in NUMERIC_DATE.finditer(message):
        first, second = int(match[1]), int(match[2])
        if first > 12 and second <= 12:
            orders.add("day_first")
        elif second > 12 and first <= 12:
            orders.add("month_first")
    if len(orders) > 1:
        return None, True
    if orders:
        return orders.pop(), False
    return ("month_first" if locale and re.fullmatch(r"en-US(?:-[A-Za-z0-9]+)*", locale, re.I)
            else None), False


def _written_dates(message: str, current: DraftFields, today: date) -> list[tuple[int, int, int]]:
    """(year, month, day) for every ISO or month-name date the traveler wrote, valid or not."""
    candidates = [(int(y), int(m), int(d)) for y, m, d in (match.groups() for match in ISO_DATE.finditer(message))]
    for match in NAMED_DATE.finditer(message):
        month = next(index for index in range(1, 13) if month_name[index].lower().startswith(match[1][:3].lower()))
        year = int(match[3]) if match[3] else (current.outbound_date or current.return_date or today).year
        candidates.append((year, month, int(match[2])))
    return candidates


def _without_substituted_dates(update: ExtractionResult, message: str, current: DraftFields,
                               today: date) -> ExtractionResult:
    """Drop a date the model put in place of an impossible one ("February 29, 2027" -> February 28)."""
    written = _written_dates(message, current, today)
    invalid = [(year, month) for year, month, day in written if not _valid_calendar_date(year, month, day)]
    if not invalid:
        return update
    valid = {date(year, month, day) for year, month, day in written if _valid_calendar_date(year, month, day)}
    near = set()
    for year, month in invalid:
        near.add((year, month))
        near.add((year + 1, 1) if month == 12 else (year, month + 1))  # a roll-forward to the 1st
    cleared = {name: None for name in DATE_FIELDS
               if (parsed := _parse_date(getattr(update, name))) and parsed not in valid
               and (parsed.year, parsed.month) in near}
    return update.model_copy(update=cleared) if cleared else update


def date_attempt_issue(message: str, current: DraftFields, update: ExtractionResult, today: date,
                       locale: str | None = None) -> str | None:
    """Recognize dates code cannot safely apply, even when extraction returned no date."""
    order, conflicting_orders = _numeric_date_order(message, locale)
    if conflicting_orders:
        return "Those numeric dates use different month/day orders. Could you write them with month names?"
    for match in NUMERIC_DATE.finditer(message):
        first, second, year = map(int, match.groups())
        if order is None and 1 <= first <= 12 and 1 <= second <= 12 and first != second:
            return (f"{first:02d}/{second:02d}/{year} could mean {month_name[first]} {second} or "
                    f"{month_name[second]} {first}. Which date did you mean?")
        month, day = (first, second) if order != "day_first" else (second, first)
        if not _valid_calendar_date(year, month, day):
            if {first, second} == {2, 29}:
                return f"{year} has no February 29. Which date did you mean?"
            return f"That numeric date is not valid in {year}. Which date did you mean?"
    for year, month, day in _written_dates(message, current, today):
        try:
            date(year, month, day)
        except ValueError:
            if month == 2 and day == 29:
                return f"{year} has no February 29. Which date did you mean?"
            label = month_name[month] if 1 <= month <= 12 else f"month {month}"
            return f"{label} {day}, {year} is not a valid date. Which date did you mean?"
    if any(getattr(update, name) and not _parse_date(getattr(update, name)) for name in DATE_FIELDS):
        return "I couldn't read that date. Which departure or return date did you mean?"
    return None


def _valid_calendar_date(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def asks_for_ideas(message: str, update: ExtractionResult) -> bool:
    return update.suggestions_requested or bool(IDEA_INTENT.search(message))


def fixture_destinations(draft: DraftFields) -> set[str]:
    """Destinations with a captured or synthetic pool for these exact trip dimensions."""
    if not all((draft.origin, draft.outbound_date, draft.return_date, draft.adults, draft.rooms)):
        return set()
    from services.tools.app.retrieval import fixture_catalog

    scope = {"origin": draft.origin, "outbound_date": draft.outbound_date.isoformat(),
             "return_date": draft.return_date.isoformat(), "adults": draft.adults,
             "rooms": draft.rooms, "currency": "USD"}
    origin_group = draft.airport_groups.get(draft.origin, [])
    # A pool recorded for a nearby-airport group matches only that group; the badge stays exact.
    return {record["request_key"]["destination"] for record in fixture_catalog()
            if all(record["request_key"].get(field) == value for field, value in scope.items())
            and record["request_key"].get("origin_airports", []) == origin_group
            and not record["request_key"].get("destination_airports")}


def resolve_suggestions(result: SuggestionResult, origin: str | None,
                        fixture_covered: set[str] | None = None) -> list[DestinationSuggestion]:
    """Accept only catalogued places; never present model-generated prices as facts."""
    offered: list[DestinationSuggestion] = []
    seen: set[str] = set()
    for proposal in result.suggestions:
        place = " ".join(proposal.place.split()).strip()
        reason = " ".join(proposal.reason.split()).strip()
        if not place or not reason or AMOUNT.search(place + " " + reason):
            continue
        code = _code(proposal.airport_code)
        if code and code not in CITIES:
            continue
        metro = next((name for name in METRO_AIRPORTS if place.casefold() == name.casefold()), None)
        if metro:
            key, airport, label = f"metro:{metro}", None, metro
        else:
            code = code or _single_airport(place)
            if code is None and AIRPORT_CODE.match(place.upper()):
                code = place.upper()
            if code not in CITIES:
                continue
            catalog_place = CITIES[code]
            if "," in place and not _qualified_code_matches(place, code):
                continue
            # A model-supplied code must agree with the named place. Otherwise the user
            # might select a destination different from the city displayed to them.
            normalized = place.casefold().split(",", 1)[0]
            if normalized not in (code.casefold(), catalog_place.casefold().split(",", 1)[0]) \
                    and not _qualified_code_matches(place, code):
                continue
            if code in METRO_OF and place.upper() != code:
                city = METRO_OF[code][0]
                key, airport, label = f"metro:{city}", None, city
            else:
                key, airport, label = code, code, catalog_place if code not in METRO_OF else f"{catalog_place} ({code})"
        if key in seen or airport == origin or (origin in METRO_OF and key == f"metro:{METRO_OF[origin][0]}"):
            continue
        seen.add(key)
        offered.append(DestinationSuggestion(key=key, place=label, airport_code=airport,
                                             reason=reason[:140],
                                             fixture_price_available=airport in (fixture_covered or set())))
        if len(offered) == 3:
            break
    return offered


def _single_airport(place: str | None) -> str | None:
    if not place:
        return None
    if "," in place:
        city, qualifier = (part.strip() for part in place.split(",", 1))
        state = _us_state(qualifier)
        if state:
            if city.casefold() in MULTI_STATE_AIRPORTS:
                code = MULTI_STATE_AIRPORTS[city.casefold()].get(state)
                return code if is_airport(code) else None
            candidates = [code for code in major_airports(city) if country_of(code) == "United States"]
        else:
            country = next(iter(countries_named(qualifier)), None) if is_country(qualifier) else None
            candidates = [code for code in major_airports(city) if country_of(code) == country] if country else []
        return candidates[0] if len(candidates) == 1 else None
    name = re.sub(r"\s+(international|airport)$", "", place.strip().lower()).strip()
    if name in SINGLE_AIRPORT_CITIES:
        return SINGLE_AIRPORT_CITIES[name]
    # "downtown seattle", "the vegas strip": one known city or alias inside the place names its airport.
    inside = {code for city, code in SINGLE_AIRPORT_CITIES.items() if re.search(rf"(?<!\w){re.escape(city)}(?!\w)", name)}
    return inside.pop() if len(inside) == 1 else None


LIST_SEPARATOR = re.compile(r"\s*(?:/|,|&|\bor\b|\band\b)\s*", re.I)
CODE_LIST = re.compile(r"\b[A-Z]{3}(?:\s*(?:/|,|&|\s+or\s+|\s+and\s+)\s*[A-Z]{3})+\b")


def listed_airports(text: str | None) -> list[str] | None:
    """Codes for a place written as a list of airports ("SFO/SJC", "San Francisco or San Jose"), else None."""
    parts = [part.strip() for part in LIST_SEPARATOR.split(text or "") if part.strip()]
    if len(parts) < 2:
        return None
    codes = []
    for part in parts:
        code = part.upper() if is_airport(part.upper()) else _single_airport(part) or next(
            (code for code, (_, names) in METRO_OF.items() if part.casefold() in names), None)
        if not code:
            return None
        codes.append(code)
    return list(dict.fromkeys(codes))


METRO_LABELS = {"Bay Area", "New York", "Los Angeles"}


def listed_group(text: str | None) -> str | None:
    """The curated place label when every listed airport belongs to it ("SFO/SJC" -> "Bay Area"), else None."""
    codes = listed_airports(text)
    if not codes or len(codes) < 2:
        return None
    candidates = [place for place in PLACES.values() if set(codes) <= set(place.airports)]
    # The metro-level place with the fewest unlisted airports: "LAX/BUR/SNA" is Los Angeles, not Irvine.
    return min(candidates, key=lambda place: (len(place.airports) - len(codes), place.key != place.airports[0],
                                              place.label not in METRO_LABELS)).label if candidates else None


def phrase_group(phrase: str | None) -> str | None:
    """The curated group a model phrase names ("from SFO or SJC", "either SFO/SJC"), else None."""
    bare = re.sub(r"^\W*(?:(?:flying|departing|leaving)\s+)?(?:from|out of|either)\s+", "", phrase or "", flags=re.I)
    return listed_group(bare) or next((listed_group(found.group(0)) for found in CODE_LIST.finditer(phrase or "")
                                       if listed_group(found.group(0))), None)


def airport_list_groups(update: ExtractionResult, message: str) -> ExtractionResult:
    """A list of one curated group's airports is that group, searched together, not a question.

    "SFO/SJC" or "San Francisco or San Jose" as an ambiguous place, a model pick of one airport from
    "SFO or SJC" in the message, or two or three listed codes as destinations all become the group;
    `apply_airport_groups` then narrows it to the airports named. A list across groups still asks.
    """
    changes: dict = {}
    message_lists = [codes for codes in (listed_airports(found.group(0)) for found in CODE_LIST.finditer(message))
                     if codes and listed_group("/".join(codes))]
    origin = listed_group(update.origin_ambiguous) or listed_group(update.origin)
    if origin is None and _code(update.origin):
        origin = next((listed_group("/".join(codes)) for codes in message_lists if _code(update.origin) in codes), None)
    if origin:
        changes.update(origin=None, origin_ambiguous=origin)
    ambiguous = [listed_group(place) or place for place in update.destinations_ambiguous]
    destinations = list(update.destinations)
    for codes in message_lists:
        if sum(_code(item) in codes for item in destinations) >= 2:
            destinations = [item for item in destinations if _code(item) not in codes]
            ambiguous.append(listed_group("/".join(codes)))
    for code in list(destinations):
        if (group := listed_group(code)):
            destinations.remove(code)
            ambiguous.append(group)
    ambiguous = list(dict.fromkeys(ambiguous))
    if destinations != update.destinations or ambiguous != update.destinations_ambiguous:
        changes.update(destinations=destinations, destinations_ambiguous=ambiguous)
    return update.model_copy(update=changes) if changes else update


def _qualified_for_code(message: str, code: str | None) -> str | None:
    """Preserve a named qualifier when a model guessed an airport from the city alone."""
    city = city_of(code)
    if not city:
        return None
    qualifier = _city_qualifier(message, city)
    return f"{city}, {qualifier}" if qualifier else None


US_STATES = set("""alabama alaska arizona arkansas california colorado connecticut delaware florida georgia
hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts michigan minnesota
mississippi missouri montana nebraska nevada new-hampshire new-jersey new-mexico new-york north-carolina
north-dakota ohio oklahoma oregon pennsylvania rhode-island south-carolina south-dakota tennessee texas utah
vermont virginia washington west-virginia wisconsin wyoming""".split())
US_STATE_CODES = dict(zip(sorted(US_STATES), (
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV "
    "NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split()))
US_STATE_BY_CODE = {code: name for name, code in US_STATE_CODES.items()}
# The bundled airport list has no states. Only cities shared by several states need a curated match.
MULTI_STATE_AIRPORTS = {
    "portland": {"maine": "PWM", "oregon": "PDX"},
    "columbus": {"ohio": "CMH", "georgia": "CSG"},
    "charleston": {"south-carolina": "CHS", "west-virginia": "CRW"},
    "springfield": {"illinois": "SPI", "missouri": "SGF"},
    "rochester": {"new-york": "ROC", "minnesota": "RST"},
    "albany": {"new-york": "ALB", "georgia": "ABY"},
    "columbia": {"south-carolina": "CAE", "missouri": "COU"},
    "jacksonville": {"florida": "JAX", "north-carolina": "OAJ"},
    "wilmington": {"north-carolina": "ILM"},
    "kansas city": {"missouri": "MCI", "kansas": "MCI"},
}


def _us_state(qualifier: str) -> str | None:
    key = qualifier.strip().casefold().replace(" ", "-")
    return key if key in US_STATES else US_STATE_BY_CODE.get(qualifier.strip().upper())


def _qualified_code_matches(place: str, code: str | None) -> bool:
    """A model code can settle a stated place only when its location agrees."""
    if not code or "," not in place:
        return False
    city, qualifier = (part.strip() for part in place.split(",", 1))
    state = _us_state(qualifier)
    if state:
        if country_of(code) != "United States":
            return False
        known = MULTI_STATE_AIRPORTS.get(city.casefold())
        return known.get(state) == code if known is not None else (city_of(code) or "").casefold() == city.casefold()
    countries = countries_named(qualifier) if is_country(qualifier) else []
    return bool(countries and country_of(code) in countries and (city_of(code) or "").casefold() == city.casefold())


def _city_qualifier(message: str, city: str) -> str | None:
    match = re.search(rf"(?<!\w){re.escape(city)}\s*,\s*([A-Za-z]+(?:\s+[A-Za-z]+){{0,2}})", message, re.I)
    if not match:
        return None
    words = match.group(1).split()
    for count in range(min(3, len(words)), 0, -1):
        candidate = " ".join(words[:count])
        if _us_state(candidate):
            return candidate
        if is_country(candidate):
            return candidate
    return words[0] if len(words[0]) == 2 and words[0].isupper() else None


def _attached_amounts(token: str, message: str) -> list[Decimal]:
    """Amounts written right before or after a currency word."""
    # Letters and two-letter prefixes count only in capitals, and never after an apostrophe ("it's").
    flags = 0 if len(token) <= 2 else re.I
    pattern = (rf"(?<![\w'’])(?:{token})\s*(?:\$\s*)?({NUMBER})\b|\b({NUMBER})\s*(?:{token})\b")
    found = []
    for match in re.finditer(pattern, message, flags):
        try:
            found.append(Decimal((match[1] or match[2]).replace(",", "")))
        except InvalidOperation:
            continue
    return found


def stated_budget_currency(message: str, model_currency: str | None,
                           budgets: list[str] | None = None) -> tuple[str | None, bool]:
    """An explicit unit attached to a budget beats an unqualified dollar sign."""
    amounts = {Decimal(item) for item in budgets or [] if _valid_budget(item)}
    explicit = set()
    for code, words in EXPLICIT_CURRENCY_WORDS.items():
        for token in (code, *words):
            attached = _attached_amounts(token, message)
            if token in EVERYDAY_CURRENCY_WORDS:
                attached = [amount for amount in attached if amount in amounts]
            if attached:
                explicit.add(code)
                break
    for code, prefix in PREFIX_DOLLARS.items():
        if re.search(rf"(?<![A-Za-z])(?:{prefix})\$\s*{NUMBER}|\b{NUMBER}\s*(?:{prefix})\$", message, re.I):
            explicit.add(code)
    for code, adjective in (("CAD", "Canadian"), ("AUD", "Australian")):
        if re.search(rf"(?<![A-Za-z])\$\s*{NUMBER}\s+{adjective}\b", message, re.I):
            explicit.add(code)
    if re.search(rf"€\s*{NUMBER}", message):
        explicit.add("EUR")
    if re.search(rf"£\s*{NUMBER}", message):
        explicit.add("GBP")
    model_code = (model_currency or "").strip().upper()
    if model_code and model_code not in explicit and re.search(rf"\b{re.escape(model_code)}\b", message, re.I):
        explicit.add(model_code)
    if len(explicit) > 1:
        return None, True
    if explicit:
        return explicit.pop(), False
    if USD_STATED.search(message):
        return "USD", False
    return None, False


def _metro_if_unstated(code: str | None, message: str) -> str | None:
    """The metro name when `code` is one of several airports the traveler did not name."""
    if not code or code.upper() not in METRO_OF:
        return None
    metro, names = METRO_OF[code.upper()]
    text = message.lower()
    stated = re.search(rf"\b{code.lower()}\b", text) or any(name in text for name in names)
    return None if stated else metro


def unstated_metro_airports(update: ExtractionResult, message: str,
                            current: DraftFields | None = None) -> ExtractionResult:
    """Code decides airport ambiguity in both directions.

    A guessed airport in a multi-airport city becomes an ambiguous place, so clarification asks which
    one; a city with one major airport that the model marked ambiguous is resolved to that airport.
    Codes already in the draft were settled in an earlier turn and are not rechecked.
    """
    settled = {current.origin, *current.destinations} if current else set()
    changes: dict = {}
    origin_qualified = _qualified_for_code(message, _code(update.origin))
    if origin_qualified and _qualified_code_matches(origin_qualified, _code(update.origin)):
        origin_qualified = None
    origin_metro = None if _code(update.origin) in settled else _metro_if_unstated(update.origin, message)
    if origin_qualified:
        changes.update(origin=None, origin_ambiguous=origin_qualified)
    elif origin_metro:
        changes.update(origin=None, origin_ambiguous=origin_metro)
    single_origin = _single_airport(update.origin_ambiguous)
    if not origin_metro and not origin_qualified and single_origin:
        changes.update(origin=single_origin, origin_ambiguous=None)
    kept, ambiguous = [], []
    resolved = []
    for place in update.destinations_ambiguous:
        code = _single_airport(place)
        if code:
            resolved.append(code)
        else:
            ambiguous.append(place)
    for code in update.destinations:
        qualified = _qualified_for_code(message, _code(code))
        if qualified and not _qualified_code_matches(qualified, _code(code)):
            if qualified not in ambiguous:
                ambiguous.append(qualified)
            continue
        metro = None if _code(code) in settled else _metro_if_unstated(code, message)
        if metro is None:
            kept.append(code)
        elif metro not in ambiguous:
            ambiguous.append(metro)
    kept += [code for code in resolved if code not in kept]
    if kept != update.destinations or ambiguous != update.destinations_ambiguous:
        changes.update(destinations=kept, destinations_ambiguous=ambiguous)
    return update.model_copy(update=changes) if changes else update


NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10, "fourteen": 14}
COUNT = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|fourteen)"
NIGHTS_STATED = re.compile(rf"\b{COUNT}\s*-?\s*nights?\b", re.I)
# "6 days", "a 6-day trip"; not "in 6 days", "6 days ago", or "6 days before".
DAYS_STATED = re.compile(rf"(?<!\bin\s)(?<!\bwithin\s)\b{COUNT}\s*-?\s*days?\b(?!\s+(?:ago|before|after|earlier|later|from))", re.I)
WEEKS_STATED = re.compile(r"\b(a|an|one|two|three|four|\d)\s*-?\s*weeks?\b(?!\s+(?:ago|before|after|earlier|later|from))", re.I)


def _count(word: str) -> int:
    return int(word) if word.isdigit() else NUMBER_WORDS[word.casefold()]


def stated_trip_length(update: ExtractionResult, current: DraftFields, message: str) -> ExtractionResult:
    """Days are not nights, and a length that fills the whole range means those dates.

    "6 days" is five nights, "5 days 4 nights" is four, and "a week" is seven nights. "6 days between
    December 24 and 29" fills the six-day range, so the trip is fixed on those dates with no flexible
    search; the confirmation card shows the dates and the night count for the traveler to correct.
    """
    nights_said, days_said, weeks_said = NIGHTS_STATED.search(message), DAYS_STATED.search(message), WEEKS_STATED.search(message)
    if not (nights_said or days_said or weeks_said):
        return update
    window = (_parse_date(update.window_start), _parse_date(update.window_end))
    new_fixed = any(_parse_date(getattr(update, name)) for name in ("outbound_date", "return_date"))
    if not all(window) and current.flexible_dates and not new_fixed:
        window = (current.outbound_date, current.return_date)
    flexible = all(window) and window[1] > window[0]
    nights = update.nights
    if nights_said:
        nights = _count(nights_said[1])
    elif days_said and _count(days_said[1]) >= 2:
        nights = _count(days_said[1]) - 1
    elif weeks_said and nights is None:
        nights = 7 * _count(weeks_said[1])
    if flexible and days_said and not nights_said and _count(days_said[1]) == (window[1] - window[0]).days + 1:
        return update.model_copy(update={"outbound_date": window[0].isoformat(), "return_date": window[1].isoformat(),
                                         "window_start": None, "window_end": None, "nights": None})
    if nights != update.nights and (flexible or update.nights is not None):
        return update.model_copy(update={"nights": nights})
    return update


def casual_dates(update: ExtractionResult, current: DraftFields, message: str, today: date) -> ExtractionResult:
    """Correct the model's dates for phrases travelers type casually (casual_dates.py).

    "dec 12 to 16" is fixed dates even when the model answered with a range; "this weekend" is the
    coming Friday to Sunday; "Christmas week" or "New Year's" is a small range to search, not a guessed
    pair of dates; "early March" is March 1 to 10, not the whole month.
    """
    proposed = {name: _parse_date(getattr(update, name)) for name in DATE_FIELDS}
    explicit = EXPLICIT_CALENDAR_DATE.search(message) or NUMERIC_DATE.search(message)
    if states_fixed_span(message) and not proposed["outbound_date"] and not proposed["return_date"]:
        if proposed["window_start"] and proposed["window_end"]:
            return update.model_copy(update={"outbound_date": update.window_start, "return_date": update.window_end,
                                             "window_start": None, "window_end": None, "nights": None})
        span = fixed_span_dates(message, today, current.outbound_date)
        if span and not any(proposed.values()):  # the model returned no date at all for "dec 12 to 16"
            return update.model_copy(update={"outbound_date": span[0].isoformat(), "return_date": span[1].isoformat(),
                                             "nights": None})
    if explicit:
        return update
    weekend = this_weekend(message, today)
    if weekend:
        return update.model_copy(update={"outbound_date": weekend[0].isoformat(), "return_date": weekend[1].isoformat(),
                                         "window_start": None, "window_end": None, "nights": None, "weekend_only": False})
    holiday = holiday_window(message, today)
    if holiday and (any(proposed.values()) or not current.outbound_date):
        return update.model_copy(update={"outbound_date": None, "return_date": None,
                                         "window_start": holiday[0].isoformat(), "window_end": holiday[1].isoformat()})
    hint = proposed["window_start"] or proposed["outbound_date"] or current.outbound_date
    part = month_part_window(message, today, hint)
    if part and (any(proposed.values()) or not current.outbound_date):
        return update.model_copy(update={"outbound_date": None, "return_date": None,
                                         "window_start": part[0].isoformat(), "window_end": part[1].isoformat()})
    return update


POSITION_ANSWER = re.compile(r"\b(?:the\s+)?(?P<pos>first|1st|former|second|2nd|latter|third|3rd)(?:\s+one)?\b", re.I)
ANY_ANSWER = re.compile(r"\b(?:either|whichever|any\s+(?:of\s+them|one|is\s+fine)|doesn'?t\s+matter|don'?t\s+care|"
                        r"no\s+preference|up\s+to\s+you|you\s+(?:pick|choose|decide)|whatever\s+(?:works|is\s+fine))\b", re.I)


def _metro_named(place: str | None) -> str | None:
    return next((metro for metro in METRO_AIRPORTS if place and place.casefold() == metro.casefold()), None)


def _choices_for(place: str | None) -> list[str]:
    """The concrete airports a pending place question offered, in the order they were offered."""
    metro = _metro_named(place)
    if metro:
        return [code for code in METRO_AIRPORTS[metro] if is_airport(code)]
    return listed_airports(place) or []


def _picked(place: str | None, message: str) -> str | None:
    """The airport a reply picks for a pending place: by name ("heathrow"), by position ("the first one"),
    or by indifference ("either is fine", which takes the first offered), else None."""
    choices = _choices_for(place)
    if not choices:
        return None
    named = [code for code in choices if _stated(code, message)]
    if len(named) == 1:
        return named[0]
    if named:
        return None
    position = POSITION_ANSWER.search(message)
    if position:
        index = {"first": 0, "1st": 0, "former": 0, "second": 1, "2nd": 1, "latter": 1, "third": 2, "3rd": 2}[position["pos"].lower()]
        return choices[index] if index < len(choices) else None
    return choices[0] if ANY_ANSWER.search(message) else None


def _pending_cover(place: str | None):
    """A predicate for the airports that answer a pending country, region, island, metro, or vague place."""
    metro = _metro_named(place)
    if metro:
        return lambda code: code in METRO_AIRPORTS[metro]
    return _place_cover(place)


def answered_pending_places(current: DraftFields, update: ExtractionResult, message: str) -> ExtractionResult:
    """Settle a pending airport question from the traveler's words, whatever the model returned.

    "haneda is fine" answers the Tokyo question even when the model files HND as the origin or drops
    it; "the first one" and "either is fine" answer an SFO-or-OAK question by position. A settled
    origin is never overwritten by an airport that answers the destination question.
    """
    changes: dict = {}
    destinations, ambiguous = list(update.destinations), list(update.destinations_ambiguous)
    for place in current.destinations_ambiguous:
        code = _picked(place, message)
        if not code:
            continue
        destinations = [item for item in destinations if _code(item) != code] + [code]
        ambiguous = [item for item in ambiguous if item.casefold() != place.casefold()]
        if _code(update.origin) == code and not re.search(r"\bfrom\b", message, re.I):
            changes.update(origin=None)  # the model misfiled the answer as the origin
    if current.origin_ambiguous and not current.origin:
        code = _picked(current.origin_ambiguous, message)
        if code:
            changes.update(origin=code, origin_ambiguous=None)
            if code in [_code(item) for item in destinations] and code not in current.destinations:
                destinations = [item for item in destinations if _code(item) != code]
    if current.origin and current.destinations_ambiguous and not re.search(r"\bfrom\b", message, re.I):
        # "Tokyo Haneda" answering the Japan question is the destination, even when the model files HND or
        # "Tokyo" on the origin side; a settled origin is never overwritten by a destination answer.
        covers = [cover for cover in map(_pending_cover, current.destinations_ambiguous) if cover]
        origin_code = _code(changes.get("origin", update.origin))
        if origin_code and is_airport(origin_code) and origin_code != current.origin and any(cover(origin_code) for cover in covers):
            changes.update(origin=None)
            if origin_code not in [_code(item) for item in destinations]:
                destinations.append(origin_code)
        metro = _metro_named(update.origin_ambiguous)
        if metro and any(cover(code) for cover in covers for code in METRO_AIRPORTS[metro] if is_airport(code)):
            changes.update(origin_ambiguous=None)
            if not any(item.casefold() == metro.casefold() for item in ambiguous):
                ambiguous.append(metro)
    if destinations != list(update.destinations) or ambiguous != list(update.destinations_ambiguous):
        changes.update(destinations=destinations, destinations_ambiguous=ambiguous)
    return update.model_copy(update=changes) if changes else update


STATED_YEAR = re.compile(r"\b20\d{2}\b")
DATE_FIELDS = ("outbound_date", "return_date", "window_start", "window_end")


def _next_year(day: date) -> date:
    return day.replace(year=day.year + 1) if (day.month, day.day) != (2, 29) else day.replace(year=day.year + 1, day=28)


def roll_yearless_dates(update: ExtractionResult, message: str, today: date) -> ExtractionResult:
    """A date written without a year means its next occurrence after today.

    Models sometimes resolve "Sept 20" to this year's already-passed date. When the traveler
    named no year and the extracted dates start in the past, code moves them a year ahead together,
    so the trip keeps its length; dates the traveler gave with a year are left for clarification.
    """
    if STATED_YEAR.search(message):
        return update
    parsed = {name: _parse_date(getattr(update, name)) for name in DATE_FIELDS}
    present = [day for day in parsed.values() if day]
    if not present or min(present) >= today or _next_year(min(present)) < today:
        return update
    return update.model_copy(update={name: _next_year(day).isoformat() for name, day in parsed.items() if day})


def clean_interests(values: list[str]) -> list[str]:
    """At most five short interest labels; model text, so control characters and markup are dropped."""
    from services.tools.app.serpapi import clean_text

    cleaned = [clean_text(value, 30) for value in values if isinstance(value, str)]
    return list(dict.fromkeys(item.lower() for item in cleaned if item))[:5]


def preference_order(top_priority: str | None) -> list[str]:
    """The stated priority first, then the default order (preferences rank options within a budget)."""
    if top_priority is None:
        return list(DEFAULT_PREFERENCES)
    return [top_priority, *(item for item in DEFAULT_PREFERENCES if item != top_priority)]


PRIORITY_LABELS = {"nonstop_flights": "nonstop flights", "higher_hotel_guest_rating": "a better-rated hotel",
                   "lower_total_price": "the lowest total"}


def budget_meaning(message: str, update: ExtractionResult, current: DraftFields) -> str | None:
    """Keep explicit budget units from being treated as a total trip budget."""
    text = message.casefold()
    units = re.search(rf"\b{NUMBER}\s+(?:points?|miles?)\b", text)
    distance = bool(units and (re.search(r"\bwithin\s*$", text[max(0, units.start() - 12):units.start()])
                               or re.match(r"\s+(?:of|from)\b", text[units.end():])))
    if units and not distance and re.search(r"\b(?:budget|pay|use|spend|redeem)\b", text):
        return "points"
    if (re.search(r"\b(?:hotel|room|lodging|stay)\b", text)
            and re.search(rf"(?:[$€£¥]\s*{NUMBER}|\b{NUMBER}\s+dollars?)\s*(?:a|per|each|/)\s*night\b", text)):
        return "hotel_per_night"
    if _separate_category_caps(text) or (update.budget_issue == "separate_caps"
            and len(re.findall(rf"[$€£¥]\s*{NUMBER}", text)) >= 2
            and re.search(r"\b(?:flights?|airfare)\b", text)
            and re.search(r"\b(?:hotels?|lodging)\b", text)
            and not re.search(r"\b(?:total|whole)\s+(?:trip\s+)?budgets?\b", text)):
        return "separate_caps"
    if (re.search(rf"[$€£¥]\s*{NUMBER}\s*(?:-|–|—|to)\s*[$€£¥]?\s*{NUMBER}\s*k?\b", text)
            or re.search(rf"\b(?:between|range)\b[^.!?]*[$€£¥]\s*{NUMBER}[^.!?]*[$€£¥]\s*{NUMBER}", text)):
        return "range"
    if update.budget_issue == "hotel_per_night" and re.search(r"\b(?:hotel|room|lodging|stay)\b", text) \
            and re.search(r"\b(?:night|nightly)\b", text):
        return "hotel_per_night"
    if update.budget_issue == "points" and units and not distance:
        return "points"
    if (update.budget_issue == "range" and re.search(r"\b(?:budget|spend)\b", text)
            and re.search(r"\b(?:between|range)\b", text) and re.search(r"[$€£¥]", text)):
        return "range"
    if update.budget_issue == "implausible" and not _per_person_amounts(message):
        outbound = _parse_date(update.outbound_date) or current.outbound_date
        back = _parse_date(update.return_date) or current.return_date
        travelers = (update.adults or current.adults or 0) + (update.children or current.children or 0)
        amounts = [item for item in update.budgets if _valid_budget(item)]
        if outbound and back and travelers and amounts and (back - outbound).days >= 7:
            if min(Decimal(item) for item in amounts) < Decimal(50) * travelers * (back - outbound).days:
                return "implausible"
    return None


def _separate_category_caps(text: str) -> bool:
    prices = list(re.finditer(rf"[$€£¥]\s*{NUMBER}", text))
    if len(prices) < 2:
        return False
    words = [(match.start(), match.end(), "flight") for match in re.finditer(r"\b(?:flights?|airfare)\b", text)]
    words += [(match.start(), match.end(), "hotel") for match in re.finditer(r"\b(?:hotels?|lodging)\b", text)]
    categories = set()
    for price in prices:
        following = re.match(r"\s+(?:for|on)\s+(?:the\s+)?(flights?|airfare|hotels?|lodging)\b",
                             text[price.end():])
        if following:
            categories.add("flight" if following[1].startswith(("flight", "airfare")) else "hotel")
            continue
        distances = [(max(word_start - price.end(), price.start() - word_end, 0),
                      0 if word_start >= price.end() else 1, kind)
                     for word_start, word_end, kind in words]
        if distances:
            distance, direction = min((gap, side) for gap, side, _ in distances)
            nearest = {kind for gap, side, kind in distances if (gap, side) == (distance, direction)}
            if distance <= 15 and len(nearest) == 1:
                categories.update(nearest)
    return categories == {"flight", "hotel"}


def _per_person_amounts(message: str) -> list[str]:
    """Read only amounts attached to a person unit, never an 'each way' fare."""
    suffix = re.finditer(rf"(?:[$€£¥]\s*|\b)({NUMBER})\s*(?:USD|dollars?)?\s*(?:is\s+|was\s+)?"
                         r"(?:each(?!\s+way\b)|(?:for\s+)?each\s+of\s+us|"
                         r"(?:per|a)\s+(?:person|traveler|head)|/\s*person|pp)\b", message, re.I)
    prefix = re.finditer(rf"\b(?:per\s+(?:person|traveler|head)|each\s+of\s+us)\b"
                         rf"\s*(?:budget\s*)?[$€£¥]\s*({NUMBER})", message, re.I)
    shared = re.finditer(rf"\b(?:we\s+each|each\s+of\s+us)\s+(?:have|has|can\s+spend|can\s+use)\s*"
                         rf"(?:about\s*)?[$€£¥]\s*({NUMBER})", message, re.I)
    return list(dict.fromkeys(match[1].replace(",", "") for match in [*suffix, *prefix, *shared]))


PER_PERSON_CUE = re.compile(r"\b(?:per\s+(?:person|traveler|head)|a\s+(?:person|head)|"
                            r"(?:for\s+)?each\s+of\s+us|we\s+each)\b|\d\s*pp\b", re.I)
# Money only: a bare number beside the phrase may be a year or a date ("May 10-14 2027, we each ...").
CUE_AMOUNT = re.compile(rf"[$€£¥]\s*{NUMBER}|\b{NUMBER}\s*(?:k\b|USD\b|dollars?\b)", re.I)


def _per_person_cue(message: str, beside_amount: bool = False) -> bool:
    """A per-person phrase. To raise a new budget question it must sit beside an amount, so
    "we each want a window seat" is not one; an answer to the basis question ("per person") needs none."""
    for cue in PER_PERSON_CUE.finditer(message):
        near = message[max(0, cue.start() - 20):cue.end() + 20]
        if not beside_amount or CUE_AMOUNT.search(near) or cue.group(0)[0].isdigit():
            return True
    return False


def _budget_amount_written(message: str, amount: str) -> bool:
    """Ignore a model's echo of an earlier amount when this turn only changes the party."""
    if not _valid_budget(amount):
        return False
    target = Decimal(amount)
    for match in re.finditer(rf"(?<![\w/])({NUMBER})\s*(k)?\b", message, re.I):
        stated = Decimal(match[1].replace(",", "")) * (1000 if match[2] else 1)
        if stated == target:
            return True
    return False


def _each_way_fares(message: str) -> set[Decimal]:
    """A quoted one-way fare is context, not a total trip budget."""
    fares = {Decimal(match[1].replace(",", "")) for match in re.finditer(
        rf"[$€£¥]\s*({NUMBER})\s+each\s+way\b", message, re.I)}
    named_budgets = {Decimal(match[1].replace(",", "")) for match in re.finditer(
        rf"\bbudget\s+[$€£¥]\s*({NUMBER})", message, re.I)}
    return fares - named_budgets


def _person_totals(amounts: list[str], travelers: int) -> list[str]:
    return [f"{Decimal(amount) * travelers:.2f}" for amount in amounts] if travelers and all(
        _valid_budget(amount) for amount in amounts) else []


def _budget_amount_label(value: str | None) -> str | None:
    if not value or not _valid_budget(value):
        return None
    amount = Decimal(value)
    return f"${amount:,.0f}" if amount == amount.to_integral_value() else f"${amount:,.2f}"


def budget_facts(draft: DraftFields) -> list[str]:
    """Code-written amounts and derivations that a clarification reply may repeat."""
    if draft.budget_basis != "per_person" or not draft.budget_per_person:
        return [f"{_budget_amount_label(item)} total trip budget" for item in draft.budgets
                if _budget_amount_label(item)]
    travelers = (draft.adults or 0) + (draft.children or 0)
    facts = []
    for original, total in zip(draft.budget_per_person, draft.budgets):
        if _budget_amount_label(original) and _budget_amount_label(total):
            facts.append(f"{_budget_amount_label(original)} per person × {travelers} travelers = "
                         f"{_budget_amount_label(total)} total")
    return facts


def _budget_issue_question(draft: DraftFields) -> str:
    amount = _budget_amount_label(draft.budget_issue_amount)
    match draft.budget_issue:
        case "hotel_per_night":
            detail = f"Is {amount} a night your hotel limit?" if amount else "Is that your hotel limit per night?"
            return (f"I compare total trip budgets. {detail} "
                    "What total should I use for the trip?")
        case "separate_caps":
            return "I compare one total trip budget for flights and hotel together. What total should I use?"
        case "range":
            return "I compare exact total trip budgets. Which one or two amounts in US dollars should I use?"
        case "points":
            return "I cannot price trips with points or miles yet. What cash total in US dollars should I use?"
        case "amount_mismatch":
            return "I could not verify the per-person amount. What budget does each traveler have in US dollars?"
        case "basis_unclear":
            return f"Is {amount or 'that budget'} per person or for the whole trip?"
        case _:
            return (f"Before I use {amount or 'that amount'} as the total trip budget, "
                    "is it per person or for the whole trip?")


def merge(current: DraftFields, update: ExtractionResult, message: str = "") -> DraftFields:
    """Apply only what the latest message addressed, so settled fields do not drift."""
    fields = current.model_dump()
    # A real airport code is never ambiguous, wherever the model put it ("SFO" as an ambiguous origin).
    origin = _code(update.origin) or (_code(update.origin_ambiguous) if is_airport(_code(update.origin_ambiguous))
                                      else None)
    if origin:
        fields.update(origin=origin, origin_ambiguous=None)
    elif update.origin_ambiguous:
        fields.update(origin=None, origin_ambiguous=update.origin_ambiguous.strip())
    destinations = [code for code in (_code(item) for item in update.destinations) if code]
    ambiguous = [item.strip() for item in update.destinations_ambiguous if item.strip()]
    destinations += [code for code in (_code(item) for item in ambiguous) if is_airport(code) and code not in destinations]
    ambiguous = [item for item in ambiguous if not is_airport(_code(item))]
    resolved_metros = {METRO_OF[code][0].casefold() for code in destinations if code in METRO_OF}
    if resolved_metros and current.destinations_ambiguous and not re.search(r"\b(?:only|instead|replace)\b", message, re.I):
        # Answering "JFK" resolves the offered New York idea; it should not
        # erase another destination already selected alongside that city.
        destinations = list(dict.fromkeys([*current.destinations, *destinations]))
        ambiguous = [place for place in current.destinations_ambiguous
                     if place.casefold() not in resolved_metros] + [place for place in ambiguous
                                                                    if place.casefold() not in resolved_metros]
    if destinations or ambiguous:
        fields.update(destinations=destinations, destinations_ambiguous=ambiguous)
    if not (NEXT_WEEKEND.search(message) and not EXPLICIT_CALENDAR_DATE.search(message)):
        fixed = {name: _parse_date(getattr(update, name)) for name in ("outbound_date", "return_date")}
        window = (_parse_date(update.window_start), _parse_date(update.window_end))
        if any(fixed.values()):
            # Fixed dates replace a flexible range; the range's trip length no longer applies.
            fields.update({name: value for name, value in fixed.items() if value})
            fields.update(flexible_dates=False, nights=None, weekend_only=False)
        elif all(window):
            fields.update(outbound_date=window[0], return_date=window[1], flexible_dates=True,
                          weekend_only=update.weekend_only)
    if update.nights is not None and fields["flexible_dates"]:
        fields["nights"] = update.nights
    # An ambiguous weekend cannot supply new dates, but previously settled
    # dates remain intact when the phrase refers to something else.
    for name in ("adults", "rooms"):
        if getattr(update, name) is not None:
            fields[name] = getattr(update, name)
    if update.top_priority is not None:
        fields["top_priority"] = update.top_priority
    interests = clean_interests(update.interests)
    if interests:
        fields["interests"] = interests
    budgets = [item.strip() for item in update.budgets if item.strip()]
    fares = _each_way_fares(message)
    budgets = [item for item in budgets if not _valid_budget(item) or Decimal(item) not in fares]
    if current.budget_basis == "per_person" or current.budget_issue:
        budgets = [item for item in budgets if _budget_amount_written(message, item)]
    stated_per_person = _per_person_amounts(message)
    travelers = (fields["adults"] or 0) + (update.children if update.children is not None
                                       else fields["children"] or 0)
    amount_mismatch = False
    if stated_per_person:
        sources = [Decimal(item) for item in stated_per_person]
        amount_mismatch = any(not _valid_budget(item) or not any(
            Decimal(item) == source or (travelers and Decimal(item) == source * travelers)
            for source in sources) for item in budgets)
        budgets = [] if amount_mismatch else stated_per_person
    issue = budget_meaning(message, update, current)
    if amount_mismatch and not issue:
        issue = "amount_mismatch"
    explicit_total_after_fare = bool(fares and re.search(rf"\bbudget\s+[$€£¥]\s*{NUMBER}", message, re.I))
    settling_basis = (current.budget_issue in {"implausible", "basis_unclear"} and not budgets
                      and (_per_person_cue(message) or re.search(r"\b(?:total|whole\s+trip)\b", message, re.I)))
    if not issue and not stated_per_person and not explicit_total_after_fare and not settling_basis \
            and (update.budget_basis == "per_person" or _per_person_cue(message, beside_amount=True)):
        issue = "basis_unclear"
        budgets = []
        fields.update(budgets=[], budget_per_person=[], budget_basis="total", cost_discovery=False)
    if issue:
        amount = budgets[0] if budgets else None
        if not amount:
            match = re.search(rf"[$€£¥]\s*({NUMBER})", message)
            amount = match[1].replace(",", "") if match else None
        fields.update(budget_issue=issue, budget_issue_amount=amount)
    if budgets:
        currency, conflict = stated_budget_currency(message, update.budget_currency, budgets)
        if not issue or issue == "implausible":
            basis = "per_person" if stated_per_person else "total"
            fields.update(budget_basis=basis, budget_per_person=budgets if basis == "per_person" else [],
                          budgets=budgets if basis == "total" else [], cost_discovery=False,
                          budget_currency=currency if currency and currency != "USD" else None,
                          budget_currency_conflict=conflict)
            if not issue:
                fields.update(budget_issue=None, budget_issue_amount=None)
    elif (fields["budget_issue"] == "implausible" and fields["budgets"]
          and (update.budget_basis == "per_person" or re.search(r"\bper\s+(?:person|traveler)\b", message, re.I))):
        fields.update(budget_basis="per_person", budget_per_person=list(fields["budgets"]), budgets=[],
                      budget_issue=None, budget_issue_amount=None)
    elif (fields["budget_issue"] == "implausible" and fields["budgets"]
          and (update.budget_basis == "total" or re.search(r"\b(?:whole|total)\s+trip\b", message, re.I))):
        fields.update(budget_issue=None, budget_issue_amount=None)
    elif current.budget_issue == "basis_unclear" and _valid_budget(current.budget_issue_amount or ""):
        source = current.budget_issue_amount
        if _per_person_cue(message):
            fields.update(budget_basis="per_person", budget_per_person=[source], budgets=[],
                          budget_issue=None, budget_issue_amount=None)
        elif re.search(r"\b(?:total|whole\s+trip)\b", message, re.I):
            fields.update(budget_basis="total", budget_per_person=[], budgets=[source],
                          budget_issue=None, budget_issue_amount=None)
    elif update.cost_discovery:
        fields.update(budgets=[], budget_basis="total", budget_per_person=[], cost_discovery=True,
                      budget_currency=None, budget_currency_conflict=False,
                      budget_issue=None, budget_issue_amount=None)
    if update.children is not None:
        fields["children"] = update.children or None
    if update.one_way and not update.return_date:
        fields["one_way"] = True
    elif update.return_date or update.window_end:
        fields["one_way"] = False  # a return date answers the round-trip question
    if update.destinations or update.destinations_ambiguous:
        fields["multi_city"] = update.multi_city
    if fields["budget_basis"] == "per_person":
        travelers = (fields["adults"] or 0) + (fields["children"] or 0)
        fields["budgets"] = _person_totals(fields["budget_per_person"], travelers)
    return DraftFields.model_validate(fields)


def _stated(code: str, message: str) -> bool:
    names = METRO_OF.get(code, (None, ()))[1]
    text = message.lower()
    return bool(re.search(rf"\b{code.lower()}\b", text)) or any(name in text for name in names)


def several_airports(place: str) -> bool:
    """True only when the place really has several: a known multi-airport city, or one in the airport list."""
    return any(place.casefold() == metro.casefold() for metro in METRO_AIRPORTS) or len(major_airports(place)) > 1


def known_code(code: str | None) -> bool:
    """A real airport, or a multi-airport city code that intake turns into a question."""
    return bool(code) and (is_airport(code) or code in METRO_OF or code in CITY_CODES)


def _named_country_city(message: str) -> list[tuple[str, list[str]]]:
    """Include curated metros whose airport catalog municipality differs (Milan, Narita)."""
    cities = dict(cities_named(message))
    for city, code in SINGLE_AIRPORT_CITIES.items():
        if re.search(rf"(?<!\w){re.escape(city)}(?!\w)", message, re.I):
            cities[city] = [code]
    for city, codes in METRO_AIRPORTS.items():
        if re.search(rf"(?<!\w){re.escape(city)}(?!\w)", message, re.I):
            cities[city.casefold()] = [code for code in codes if is_airport(code)]
    return list(cities.items())


def country_code_questions(update: ExtractionResult, message: str) -> ExtractionResult:
    """A named country overrides a model airport in an unstated country, including ISO-3 collisions."""
    countries = countries_named(message)
    if not countries:
        return update
    stated_codes = {code for _, codes in _named_country_city(message) for code in codes}
    stated_codes.update(code for code in re.findall(r"\b[A-Z]{3}\b", message) if is_airport(code))
    # Curated airport names also establish the country without a city ("Haneda to France").
    stated_codes.update(code for code in METRO_OF if _stated(code, message))
    stated_countries = {country_of(code) for code in stated_codes}

    def country(code: str | None) -> str | None:
        if not code:
            return None
        iso = country_code_name(code)
        # A code that spells a named country means that country unless the traveler named its own
        # city or airport: "Boston to Australia" asks; "Austin to Sydney, Australia" keeps AUS.
        if iso in countries and code not in stated_codes:
            return iso
        actual = country_of(code)
        candidates = [name for name in countries if name != actual and name not in stated_countries]
        return candidates[0] if actual and actual not in stated_countries and len(candidates) == 1 else None

    changes = {}
    origin = country(_code(update.origin))
    if origin:
        changes.update(origin=None, origin_ambiguous=origin)
    kept, ambiguous = [], list(update.destinations_ambiguous)
    for code in update.destinations:
        name = country(_code(code))
        if name:
            if name not in ambiguous:
                ambiguous.append(name)
        else:
            kept.append(code)
    # A model can answer "Japan" with a list of that country's airports (KIX, ITM, NGO, plus an invented
    # "Tokyo"). Several unstated airports in one named country are that country, asked about once.
    for name in countries:
        guessed = [code for code in kept if country_of(_code(code)) == name and _code(code) not in stated_codes]
        if len(guessed) < 2:
            continue
        kept = [code for code in kept if code not in guessed]
        ambiguous = [place for place in ambiguous if place.casefold() in message.casefold()
                     or not any(country_of(code) == name for code in major_airports(place))]
        if name not in ambiguous:
            ambiguous.append(name)
    changes.update(destinations=kept, destinations_ambiguous=ambiguous)
    return update.model_copy(update=changes)


def _stated_codes(message: str) -> set[str]:
    """Airports the message names by city, airport name, curated alias, or code."""
    stated = {code for _, codes in _named_country_city(message) for code in codes}
    stated.update(code for code in re.findall(r"\b[A-Z]{3}\b", message) if is_airport(code))
    stated.update(code for code in METRO_OF if _stated(code, message))
    return stated


def _city_named(code: str, message: str) -> bool:
    """The message names this airport's city ("Portland, Maine" names PWM's Portland), whatever its size."""
    city = (city_of(code) or "").split(" (")[0].split(",")[0].strip()
    return len(city) >= 4 and re.search(rf"(?<!\w){re.escape(city)}(?!\w)", message, re.I) is not None


def region_code_questions(update: ExtractionResult, message: str) -> ExtractionResult:
    """A named state or island group overrides a model airport inside it that the traveler did not name.

    "SFO to Hawaii" with a guessed HNL asks which island, with the airports as choices; "Honolulu,
    Hawaii" keeps HNL. Several guessed airports in one region ("Hawaii" -> HNL, OGG) are that region,
    asked about once. The same holds for the Big Island, whose two airports are a question.
    """
    places: list[ChoicePlace] = [region_place(code) for code in regions_named(message)]
    places += [place for _, place in island_named(message)]
    if not places:
        return update
    stated_codes = _stated_codes(message)

    def covering(code: str | None) -> ChoicePlace | None:
        if not code or code in stated_codes or _city_named(code, message):
            return None
        return next((place for place in places if place.covers(code)), None)

    def present(place: ChoicePlace, names: list[str]) -> bool:
        return any(name.casefold() == place.label.casefold() or choice_place(name) == place for name in names)

    changes = {}
    origin = covering(_code(update.origin))
    if origin:
        changes.update(origin=None, origin_ambiguous=origin.label)
    kept, ambiguous = [], list(update.destinations_ambiguous)
    for code in update.destinations:
        place = covering(_code(code))
        if place is None:
            kept.append(code)
        elif not present(place, ambiguous):
            ambiguous.append(place.label)
    changes.update(destinations=kept, destinations_ambiguous=ambiguous)
    return update.model_copy(update=changes)


def _vague_place(place: str | None) -> bool:
    """A place no rule knows ("Europe", "the Caribbean"): any city the traveler names answers it."""
    return bool(place) and not (is_country(place) or choice_place(place) or _metro_named(place)
                                or several_airports(place) or major_airports(place) or airport_named(place)
                                or listed_airports(place))


def _place_cover(place: str | None):
    """A predicate for the airports that answer a pending country, region, island, or vague-place question."""
    if is_country(place):
        country = countries_named(place)[0]
        return lambda code: country_of(code) == country
    choice = choice_place(place)
    if choice:
        return choice.covers
    return (lambda code: True) if _vague_place(place) else None


def answered_countries(current: DraftFields, draft: DraftFields, message: str) -> DraftFields:
    """Replace a pending country or region with the traveler's city, independently of the model response."""
    fields = draft.model_dump()
    cities = _named_country_city(message)

    def answer(place: str | None) -> tuple[str | None, str | None] | None:
        cover = _place_cover(place)
        if cover is None:
            return None
        matches = [(city, [code for code in codes if cover(code)]) for city, codes in cities]
        matches = [(city, codes) for city, codes in matches if codes]
        if len(matches) != 1:
            return None
        city, codes = matches[0]
        chosen = [code for code in codes if _stated(code, message)]
        if len(chosen) == 1:
            return chosen[0], None
        if len(codes) == 1:
            return codes[0], None
        return None, next((name for name in METRO_AIRPORTS if name.casefold() == city), airports()[codes[0]]["city"])

    origin = answer(current.origin_ambiguous)
    if origin:
        fields.update(origin=origin[0], origin_ambiguous=origin[1])
    answers = {place: result for place in current.destinations_ambiguous if (result := answer(place))}
    if answers:
        # Code decides the answered place's airport; a model guess there is dropped, while a destination
        # elsewhere that the same message added ("Osaka, and add Seattle") is kept.
        covers = [_place_cover(place) for place in answers]

        def answered(code: str) -> bool:
            return any(cover(code) for cover in covers)

        # A city name that answers the country (Florence, Italy) never also adds its homonym (Florence, SC).
        stated = {code for _, codes in cities if not any(answered(item) for item in codes)
                  for code in codes} | set(re.findall(r"\b[A-Z]{3}\b", message))
        others = [code for code in draft.destinations if not answered(code) and code in stated]
        fields['destinations'] = list(dict.fromkeys([*current.destinations, *others,
                                                     *(code for code, _ in answers.values() if code)]))
        fields['destinations_ambiguous'] = [place for place in current.destinations_ambiguous if place not in answers]
        fields['destinations_ambiguous'] += [place for _, place in answers.values() if place]
        settled = {place.casefold() for place in fields['destinations_ambiguous']}
        settled |= {(city_of(code) or "").casefold() for code in fields['destinations']}
        settled |= {city.casefold() for city, _ in cities}
        fields['destinations_ambiguous'] += [
            place for place in draft.destinations_ambiguous
            if place.casefold() not in settled and place not in answers
            # A model guess inside the answered place ("Tokyo" from a guessed NRT) or the echoed
            # country or region itself ("Hawaii" beside HNL) is not the traveler's.
            and not any(answered(code) for code in major_airports(place))
            and not _same_place(place, answers)]
    return DraftFields.model_validate(fields)


def _same_place(place: str, answers: dict) -> bool:
    """The model's echo of an answered country or region, under any spelling."""
    for answered in answers:
        if is_country(answered) and is_country(place) and countries_named(answered) == countries_named(place):
            return True
        if choice_place(answered) is not None and choice_place(answered) == choice_place(place):
            return True
    return False


def country_places(draft: DraftFields, message: str) -> DraftFields:
    """A code that is no airport becomes the city or country the message names, or a question about it.

    The model sometimes writes a city-area or country code ("Toronto" -> YTO, "Italy" -> ITA).
    A city named in the message with one major airport resolves to it (YTO -> YYZ); a city with
    several (Osaka) or a country is asked about like a multi-airport city, before confirmation.
    The origin is resolved first, and a place already used by the trip is not taken again
    ("Boston to Italy" asks about Italy, not the United States).
    """
    fields = draft.model_dump()
    unknown = [code for code in [fields["origin"], *fields["destinations"]] if code and not known_code(code)]
    if not unknown or not message:
        return draft
    known = [code for code in [fields["origin"], *fields["destinations"]] if code and known_code(code)]
    used_cities = {(city_of(code) or "").casefold() for code in known}
    used_countries = {country_of(code) for code in known}
    cities = [(city, codes) for city, codes in cities_named(message) if city not in used_cities]
    used_regions = {region_of(code) for code in known}
    regions = [region_name(code) for code in regions_named(message) if code not in used_regions]
    countries = [name for name in countries_named(message) if name not in used_countries]

    def place() -> tuple[str | None, str | None]:
        """The next unused place the message names: (a resolved code, or a place to ask about)."""
        if cities:
            city, codes = cities.pop(0)
            qualifier = _city_qualifier(message, city)
            if qualifier:
                place_name = f"{city.title()}, {qualifier}"
                code = _single_airport(place_name)
                return (code, None) if code else (None, place_name)
            used_countries.update(country_of(code) for code in codes)
            if len(codes) == 1:
                return codes[0], None
            return None, airports()[codes[0]]["city"]
        if regions:
            return None, regions.pop(0)
        while countries:
            name = countries.pop(0)
            if name not in used_countries:
                return None, name
        return None, None

    if fields["origin"] in unknown:
        code, ask = place()
        if code:
            fields["origin"] = code
        elif ask:
            fields.update(origin=None, origin_ambiguous=ask)
    for unknown_code in [code for code in fields["destinations"] if code in unknown]:
        code, ask = place()
        if code or ask:
            fields["destinations"] = [item for item in fields["destinations"] if item != unknown_code]
        if code and code not in fields["destinations"]:
            fields["destinations"] = [*fields["destinations"], code]
        elif ask and ask.casefold() not in {item.casefold() for item in fields["destinations_ambiguous"]}:
            # The model can write a country both as a code (JPN) and as a place; ask about it once.
            fields["destinations_ambiguous"] = [*fields["destinations_ambiguous"], ask]
    return DraftFields.model_validate(fields)


def settle_places(draft: DraftFields) -> DraftFields:
    """Close place questions that the trip already answers, and resolve airports named by their name.

    The model can repeat a question's place after the traveler answered it ("Tokyo Haneda" comes back
    as HND plus "Japan"). A destination in that country or city settles it. A place that is no city,
    city area, or country but names exactly one major airport ("Kansai") becomes that airport.
    """
    fields = draft.model_dump()

    def settled(place: str) -> bool:
        countries = countries_named(place) if is_country(place) else []
        choice = choice_place(place)
        if choice is not None and choice.region and any(
                other is not None and other != choice and all(choice.covers(code) for code in other.airports)
                for other in map(choice_place, fields["destinations_ambiguous"])):
            return True  # "Hawaii" is answered by the pending Big Island question inside it
        return any((city_of(code) or "").casefold() == place.casefold() or country_of(code) in countries
                   or (choice is not None and choice.covers(code))
                   for code in fields["destinations"])

    still = []
    for place in fields["destinations_ambiguous"]:
        named = None if (is_country(place) or choice_place(place) or several_airports(place)
                         or major_airports(place)) else airport_named(place)
        # A place with exactly one major airport ("Bali", "Rome") is that airport, not a question; cities
        # shared by several states and names inside a curated metro ("Washington") still ask.
        codes = major_airports(place)
        if (not named and len(codes) == 1 and not several_airports(place) and not choice_place(place)
                and place.casefold() not in MULTI_STATE_AIRPORTS
                and not any(place.casefold() in metro.casefold() for metro in METRO_AIRPORTS)):
            named = codes[0]
        if (not named and not codes and "," not in place and not is_country(place) and not choice_place(place)
                and not several_airports(place)):
            # "downtown Seattle": a vague place that names exactly one city, which has one major airport.
            # "Washington DC" is a curated multi-airport metro and keeps its question.
            inside = cities_named(place)
            if (len(inside) == 1 and len(inside[0][1]) == 1 and inside[0][0] not in MULTI_STATE_AIRPORTS
                    and not any(inside[0][0] in metro.casefold() for metro in METRO_AIRPORTS)):
                named = inside[0][1][0]
        if named:
            if named not in fields["destinations"]:
                fields["destinations"] = [*fields["destinations"], named]
        elif not settled(place):
            still.append(place)
    fields["destinations_ambiguous"] = still
    return DraftFields.model_validate(fields)


def post_extraction(current: DraftFields, update: ExtractionResult, message: str, today: date,
                    locale: str | None = None) -> DraftFields:
    """One production and eval path for all code-owned intake transformations."""
    # Chinese place names: the English names the rules know are appended to the message and used for places.
    message = with_english_places(message)
    update = update.model_copy(update={"origin_ambiguous": english_place(update.origin_ambiguous),
                                       "destinations_ambiguous": [english_place(item) for item in update.destinations_ambiguous]})
    date_words = re.search(r"\b(?:today|tomorrow|yesterday)\b|"
                           r"\b(?:next|this|coming)\s+(?:day|week|weekend|month|year|monday|tuesday|"
                           r"wednesday|thursday|friday|saturday|sunday)\b|"
                           r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
                           r"may\b(?!\s+(?:i|we|you)\b)|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
                           r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
                           message, re.I)
    if (current.flexible_dates and not EXPLICIT_CALENDAR_DATE.search(message) and not date_words
            and _parse_date(update.outbound_date) == current.outbound_date
            and _parse_date(update.return_date) == current.return_date):
        update = update.model_copy(update={"outbound_date": None, "return_date": None})
    date_question = date_attempt_issue(message, current, update, today, locale)
    if date_question:
        update = _without_substituted_dates(update, message, current, today)
    order, conflicting_orders = _numeric_date_order(message, locale)
    ambiguous = set()
    corrected = {}
    chosen_dates = set()
    for match in NUMERIC_DATE.finditer(message):
        first, second, year = map(int, match.groups())
        if 1 <= first <= 12 and 1 <= second <= 12 and first != second:
            month_first, day_first = date(year, first, second), date(year, second, first)
            if order is None or conflicting_orders:
                ambiguous.update((month_first, day_first))
            else:
                chosen = month_first if order == "month_first" else day_first
                other = day_first if order == "month_first" else month_first
                corrected[other] = chosen
                chosen_dates.add(chosen)
    if ambiguous:
        update = update.model_copy(update={name: None for name in DATE_FIELDS
                                          if _parse_date(getattr(update, name)) in ambiguous})
    corrected = {other: chosen for other, chosen in corrected.items() if other not in chosen_dates}
    if corrected and not date_question:
        update = update.model_copy(update={name: corrected[_parse_date(getattr(update, name))].isoformat()
                                          for name in DATE_FIELDS if _parse_date(getattr(update, name)) in corrected})
    update = country_code_questions(update, message)
    update = region_code_questions(update, message)
    update = airport_list_groups(update, message)
    update = unstated_metro_airports(update, message, current)
    update = answered_pending_places(current, update, message)
    update = roll_yearless_dates(update, message, today)
    update = casual_dates(update, current, message, today)
    if current.destinations_ambiguous and not update.destinations:
        place = message.strip()
        named_airport = None if (is_country(place) or choice_place(place) or several_airports(place)
                                 or major_airports(place)) else airport_named(place)
        if named_airport:
            update = update.model_copy(update={"destinations": [named_airport], "destinations_ambiguous": []})
    stated_nights = re.search(r"\bfor\s+(\d{1,2})\s+nights?\b", message, re.I)
    if (stated_nights and _parse_date(update.outbound_date) and not _parse_date(update.return_date)
            and not (update.window_start and update.window_end)):
        # "April 12 for 4 nights" is a fixed trip; the model sometimes gives the length without the return.
        update = update.model_copy(update={"return_date": (
            _parse_date(update.outbound_date) + timedelta(days=int(stated_nights[1]))).isoformat()})
    if update.nights is None and (current.flexible_dates or (update.window_start and update.window_end)):
        duration = re.search(r"\bfor\s+(one|two|three|four|\d{1,2})\s+weeks?\b", message, re.I)
        if duration:
            weeks = {"one": 1, "two": 2, "three": 3, "four": 4}.get(duration[1].casefold())
            update = update.model_copy(update={"nights": 7 * (weeks or int(duration[1]))})
        elif re.search(r"\ba\s+(?:long\s+)?weekend\b", message, re.I) and update.weekend_only:
            # "A weekend in March" is Friday to Sunday, two nights; a long weekend is three.
            update = update.model_copy(update={"nights": 3 if re.search(r"\blong\s+weekend\b", message, re.I) else 2})
    update = stated_trip_length(update, current, message)
    merged = answered_countries(current, merge(current, update, message), message)
    merged = apply_airport_groups(merged, message)
    if date_question:
        merged = merged.model_copy(update={"date_question": date_question})
    elif any(_parse_date(getattr(update, name)) for name in DATE_FIELDS):
        merged = merged.model_copy(update={"date_question": None})
    # An origin written as a list of airports is the group (same group) or the code's own choice question
    # (across groups); the model's several-origins flag on it would only add a second, redundant question.
    asked_as_list = bool(merged.origin_ambiguous and listed_airports(merged.origin_ambiguous))
    items = [item for item in update.unsupported_items
             if not (item.kind == "several_origins" and (phrase_group(item.phrase) or asked_as_list))]
    return merge_items(settle_places(country_places(merged, message)), items, message, update.accepts_alternative)


def apply_airport_groups(draft: DraftFields, message: str = "") -> DraftFields:
    """Code turns a curated multi-airport place into a group of airports searched together.

    "Bay Area", "New York", "Los Angeles", or "Irvine" becomes its main code plus a group, so no
    clarification question is needed; other multi-airport cities still ask. When a message names
    some of a group's airports ("only SJC"), the group narrows to them. Groups of codes that left
    the trip are dropped.
    """
    fields = draft.model_dump()
    groups, areas = dict(fields["airport_groups"]), dict(fields["stay_areas"])
    if fields["origin"] in CITY_CODES:
        fields.update(origin=None, origin_ambiguous=CITY_CODES[fields["origin"]].label)
    fields["destinations_ambiguous"] = [*fields["destinations_ambiguous"],
                                        *(CITY_CODES[code].label for code in fields["destinations"] if code in CITY_CODES)]
    fields["destinations"] = [code for code in fields["destinations"] if code not in CITY_CODES]
    origin_place = place_for(fields["origin_ambiguous"], message)
    if origin_place:
        fields.update(origin=origin_place.key, origin_ambiguous=None)
        groups[origin_place.key] = list(origin_place.airports)
    still_ambiguous = []
    for name in fields["destinations_ambiguous"]:
        place = place_for(name, message)
        if place is None:
            still_ambiguous.append(name)
            continue
        if place.key not in fields["destinations"]:
            fields["destinations"] = [*fields["destinations"], place.key]
        groups[place.key] = list(place.airports)
        if place.stay_area:
            areas[place.key] = place.stay_area
    fields["destinations_ambiguous"] = still_ambiguous
    named_place = destination_named(message) if not fields["destinations"] and not still_ambiguous else None
    if named_place and named_place.key not in groups.get(fields["origin"] or "", [fields["origin"]]):
        fields["destinations"] = [named_place.key]
        groups[named_place.key] = list(named_place.airports)
        if named_place.stay_area:
            areas[named_place.key] = named_place.stay_area
    trip_codes = [fields["origin"], *fields["destinations"]]
    for code in trip_codes:
        group = groups.get(code)
        # An airport that is the other end of the trip ("Bay Area to San Jose") does not narrow a group.
        excluded = {item for item in group or [] if re.search(rf"\b(?:not|except|exclude)\s+{item}\b", message, re.I)}
        named = [item for item in group or [] if item not in excluded and _stated(item, message)
                 and (item == code or item not in trip_codes)]
        if excluded and not named:
            named = [item for item in group or [] if item not in excluded]
        if group and named and len(named) < len(group):
            # The traveler picked airports within the group: search only those, keyed by the first.
            key = named[0]
            if code == fields["origin"]:
                fields["origin"] = key
            else:
                fields["destinations"] = [key if item == code else item for item in fields["destinations"]]
                if code in areas:
                    areas[key] = areas.pop(code)
            groups.pop(code)
            if len(named) > 1:
                groups[key] = named
    if message and any(code in groups for code in fields["destinations"]):
        # "Bay Area to Irvine": a model's extra airport (ONT) beside the curated place's group is a guess
        # unless the message names that airport or its city.
        fields["destinations"] = [code for code in fields["destinations"]
                                  if code in groups or _stated(code, message) or _city_named(code, message)]
    present = {fields["origin"], *fields["destinations"]}
    fields["airport_groups"] = {code: airports for code, airports in groups.items()
                                if code in present and len(airports) > 1}
    fields["stay_areas"] = {code: area for code, area in areas.items() if code in fields["destinations"]}
    return DraftFields.model_validate(fields)


def _valid_budget(value: str) -> bool:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return False
    return amount.is_finite() and amount > 0 and amount.as_tuple().exponent >= -2


def find_issues(draft: DraftFields, today: date) -> list[Issue]:
    """Return blocking issues grouped for one clarification batch; empty means ready to confirm."""
    issues: list[Issue] = []
    issues.extend(Issue(code, "unsupported", question) for code, question in blocking_questions(draft))
    if draft.origin_ambiguous and is_country(draft.origin_ambiguous):
        issues.append(Issue("origin_ambiguous", "route",
                            f"{draft.origin_ambiguous} is a country, and I search one airport. "
                            f"Which city or airport in {draft.origin_ambiguous} are you leaving from?"))
    elif draft.origin_ambiguous and (choice := choice_place(draft.origin_ambiguous, origin=True)):
        issues.append(Issue("origin_ambiguous", "route", choice.question))
    elif draft.origin_ambiguous and (codes := listed_airports(draft.origin_ambiguous)):
        issues.append(Issue("origin_ambiguous", "route",
                            f"I search one departure airport at a time. Which one should I use: {' or '.join(codes)}?"))
    elif draft.origin_ambiguous:
        issues.append(Issue("origin_ambiguous", "route",
                            f"{draft.origin_ambiguous} has more than one major airport. Which one are you leaving from?"))
    elif not draft.origin:
        issues.append(Issue("origin_missing", "route", "Where are you flying from? A city or airport code works."))
    elif not AIRPORT_CODE.match(draft.origin):
        issues.append(Issue("origin_invalid", "route", f"I couldn't read {draft.origin} as an airport. Which airport do you mean?"))
    elif not known_code(draft.origin):
        issues.append(Issue("origin_invalid", "route",
                            f"I couldn't find an airport with the code {draft.origin}. Which city or airport are you leaving from?"))
    for place in draft.destinations_ambiguous:
        choice = choice_place(place)
        issues.append(Issue("destination_ambiguous", "route",
                            f"{place} is a country, and I search one airport per destination. "
                            f"Which city or airport in {place} should I search?" if is_country(place) else
                            choice.question if choice else
                            f"I search one airport per destination. Which one should I use: {' or '.join(codes)}?"
                            if (codes := listed_airports(place)) else
                            f"{place} has more than one major airport. Which one should I search?"
                            if several_airports(place) else
                            f"I search one airport per destination. Which city or airport should I use for {place}?"))
    if not draft.destinations and not draft.destinations_ambiguous:
        issues.append(Issue("destination_missing", "route",
                            "Where would you like to go? You can name up to two destinations to compare."))
    if len(draft.destinations) + len(draft.destinations_ambiguous) > MAX_ALTERNATIVES:
        issues.append(Issue("too_many_destinations", "route", "I can compare at most two destinations. Which two?"))
    for code in draft.destinations:
        if not AIRPORT_CODE.match(code):
            issues.append(Issue("destination_invalid", "route", f"I couldn't read {code} as an airport. Which airport do you mean?"))
        elif not known_code(code):
            issues.append(Issue("destination_invalid", "route",
                                f"I couldn't find an airport with the code {code}. Which city or airport do you mean?"))
        elif code == draft.origin or set(draft.airport_groups.get(code, [code])) & set(
                draft.airport_groups.get(draft.origin or "", [draft.origin])):
            issues.append(Issue("destination_is_origin", "route", f"{code} is also your origin. Where would you like to go instead?"))
    if len(set(draft.destinations)) != len(draft.destinations):
        issues.append(Issue("duplicate_destinations", "route", "You named the same destination twice. Which places should I compare?"))

    if draft.one_way and not draft.return_date:
        issues.append(Issue("one_way_unsupported", "dates",
                            "I can only price round trips for now. When would you fly back?" if draft.outbound_date else
                            "I can only price round trips for now. When would you leave, and when would you fly back?"))
    elif (not draft.outbound_date or not draft.return_date) and not draft.date_question:
        missing = " and ".join(name for name, value in (("departure", draft.outbound_date), ("return", draft.return_date)) if not value)
        issues.append(Issue("dates_missing", "dates", f"What {missing} date should I use?"))
    elif (not draft.date_question and draft.outbound_date and draft.return_date
          and draft.return_date <= draft.outbound_date):
        issues.append(Issue("dates_conflict", "dates", "The return date is not after the departure date. Which dates are right?"))
    if not draft.date_question and draft.outbound_date and draft.outbound_date < today:
        issues.append(Issue("dates_past", "dates", "That departure date is in the past. Which upcoming date should I use?"))
    if draft.date_question:
        issues.append(Issue("date_unclear", "dates", draft.date_question))
    if draft.flexible_dates:
        issues += _flexible_date_issues(draft)

    if draft.adults is None and draft.rooms is None:
        issues.append(Issue("party_missing", "party", "How many adults are traveling, and how many hotel rooms do you need?"))
    elif draft.adults is None:
        issues.append(Issue("adults_missing", "party", "How many adults are traveling?"))
    elif draft.rooms is None:
        issues.append(Issue("rooms_missing", "party", "How many hotel rooms do you need?"))
    if (draft.adults is not None and draft.adults < 1) or (draft.rooms is not None and draft.rooms < 1):
        issues.append(Issue("party_invalid", "party", "Travelers and rooms must each be at least one. How many of each?"))
    elif draft.adults is not None and draft.rooms is not None and draft.rooms > draft.adults:
        issues.append(Issue("party_conflict", "party", "There are more rooms than adults. How many rooms do you need?"))
    elif draft.rooms is not None and draft.rooms > 1:
        # Hotel searches carry no room count, so a 2-room request would be priced as one .
        issues.append(Issue("rooms_unsupported", "party",
                            "Prices cover one hotel room for now. Can everyone stay in one room?"))
    if draft.adults is not None and draft.adults + (draft.children or 0) > MAX_TRAVELERS:
        issues.append(Issue("party_too_large", "party", GROUP_TRAVEL_MESSAGE))

    if not draft.budgets and not draft.cost_discovery and not draft.budget_per_person and not draft.budget_issue:
        issues.append(Issue("budget_missing", "budget",
                            "Do you have a total budget in USD, or should I estimate what the trip would cost?"))
    original_budgets = draft.budget_per_person if draft.budget_basis == "per_person" else draft.budgets
    if len(original_budgets) > MAX_ALTERNATIVES:
        issues.append(Issue("too_many_budgets", "budget", "I can compare at most two budgets. Which two?"))
    if any(not _valid_budget(item) for item in original_budgets):
        issues.append(Issue("budget_invalid", "budget", "What total budget in US dollars should I use?"))
    elif len({Decimal(item) for item in original_budgets}) != len(original_budgets):
        issues.append(Issue("duplicate_budgets", "budget", "Those budgets are the same amount. Which budgets should I compare?"))
    elif original_budgets and draft.budget_currency_conflict:
        issues.append(Issue("budget_currency_conflict", "budget",
                            "I found two currencies for this budget. Which amount in US dollars should I use?"))
    elif original_budgets and draft.budget_currency:
        issues.append(Issue("budget_currency_unsupported", "budget",
                            f"I work in US dollars only, so I can't use a budget in {draft.budget_currency}. "
                            "What is your budget in US dollars?"))
    if draft.budget_issue:
        issues.append(Issue("budget_meaning_unclear", "budget", _budget_issue_question(draft)))
    return sorted(issues, key=lambda issue: GROUP_ORDER.index(issue.group))


def _flexible_date_issues(draft: DraftFields) -> list[Issue]:
    """A date range needs a trip length that fits, a bounded span, and one destination."""
    issues = []
    if len(draft.destinations) + len(draft.destinations_ambiguous) > 1:
        issues.append(Issue("flexible_dates_two_destinations", "dates",
                            "Flexible dates work with one destination at a time. Which destination should I search, "
                            "or which fixed dates should I use for both?"))
    if not draft.outbound_date or not draft.return_date or draft.return_date <= draft.outbound_date:
        return issues
    span = (draft.return_date - draft.outbound_date).days
    if span > MAX_DATE_WINDOW_DAYS:
        issues.append(Issue("date_range_too_long", "dates",
                            "That date range is longer than two months. Which two months or less should I search?"))
    elif draft.nights is None:
        issues.append(Issue("nights_missing", "dates", "How many nights should the trip be?"))
    elif draft.nights < 1 or draft.nights > span:
        issues.append(Issue("nights_invalid", "dates",
                            f"A {draft.nights}-night trip does not fit between {draft.outbound_date.isoformat()} and "
                            f"{draft.return_date.isoformat()}. How many nights, or which dates?"))
    elif not start_dates(draft.outbound_date, draft.return_date, draft.nights, draft.weekend_only):
        issues.append(Issue("no_weekend_in_range", "dates",
                            "No Thursday or Friday departure fits in that range. Which dates should I search?"))
    return issues


def boundary_notes(draft: DraftFields) -> list[str]:
    """Limits the traveler should hear before confirming, though nothing needs answering."""
    notes = []
    if draft.children:
        total = (draft.adults or 0) + draft.children
        notes.append(f"Children's fares aren't supported, so every traveler is priced as an adult"
                     f"{f' ({total} travelers)' if draft.adults else ''}.")
    if draft.multi_city and len(draft.destinations) + len(draft.destinations_ambiguous) > 1:
        notes.append("I compare two places as separate round trips; one trip that visits both isn't supported yet.")
    return notes


def confirmation_notes(draft: DraftFields | None = None, today: date | None = None) -> list[str]:
    """Defaults shown before confirmation; Only displayed defaults are allowed."""
    order = preference_order(draft.top_priority if draft is not None else None)
    stated = "as you said" if draft is not None and draft.top_priority else "default"
    notes = [*(boundary_notes(draft) if draft is not None else []),
             *(disclosure_notes(draft, today) if draft is not None else []),
             *([recorded_coverage_note(draft)] if draft is not None else []),
        "Hotel nights start on the day your flight lands when its landing time is available.",
        "Currency: USD, the only supported currency.",
        f"Preference order ({stated}): " + ", then ".join(PRIORITY_LABELS[item] for item in order
                                                          if item in PRIORITY_LABELS) + ".",
    ]
    if draft is not None and draft.budget_basis == "per_person":
        notes[:0] = budget_facts(draft)
    if draft is not None and draft.flexible_dates and draft.nights and draft.outbound_date and draft.return_date:
        count = min(MAX_CHECKED_DATES, len(start_dates(draft.outbound_date, draft.return_date, draft.nights,
                                                       draft.weekend_only)))
        notes.insert(0, f"Flexible dates: up to {count} start dates in this range are checked, each with one flight "
                        f"and up to one hotel search; the result is the lowest among the dates checked, not every date.")
    return notes


RECORDED_TRIPS = ("SFO to Seattle or Portland, May 14 to 17 2027, 2 adults, 1 room; the Bay Area to New York or "
                  "Irvine on the same dates; and SFO to Seattle, 3 nights between May 2 and May 17 2027")


def recorded_coverage_note(draft: DraftFields) -> str:
    """Whether recorded prices cover this exact trip, using the Tool Service's own fixture lookup."""
    from services.tools.app.retrieval import fixture_envelope

    try:
        trip = to_trip_draft(draft)
    except Exception:
        return f"Recorded prices cover only: {RECORDED_TRIPS}."
    from datetime import datetime, timezone

    from services.common.contracts import ConfirmedTripRequest
    from services.planner.app.graph import build_tool_query, search_windows
    from services.planner.app.domain import for_dates

    request = ConfirmedTripRequest(**trip.model_dump(), request_id="coverage", confirmed_at=datetime.now(timezone.utc))
    covered = all(fixture_envelope(build_tool_query(for_dates(request, outbound, back), destination, "coverage",
                                                    "coverage", "coverage"), "complete").payload is not None
                  for destination in request.destinations for outbound, back in search_windows(request))
    if covered:
        return "Recorded prices cover this trip. Live prices need the access code."
    return (f"Recorded prices do not cover this exact trip, so without live access the result will have no "
            f"prices. Recorded trips: {RECORDED_TRIPS}.")


def to_trip_draft(draft: DraftFields) -> TripDraft:
    """The confirmed planning request: one or two destinations, and budgets or cost discovery."""
    return TripDraft(
        schema_version=2, origin=draft.origin, destinations=draft.destinations,
        outbound_date=draft.outbound_date, return_date=draft.return_date,
        # Children are priced as adults (no child fares); the confirmation notes say so.
        adults=(draft.adults or 0) + (draft.children or 0), rooms=draft.rooms, currency="USD",
        budgets=[] if draft.cost_discovery else [f"{Decimal(item):.2f}" for item in draft.budgets],
        budget_basis=draft.budget_basis, budget_per_person=draft.budget_per_person,
        preference_order=preference_order(draft.top_priority),
        nights=draft.nights if draft.flexible_dates else None,
        weekend_only=draft.weekend_only if draft.flexible_dates else False,
        airport_groups=draft.airport_groups, stay_areas=draft.stay_areas,
        unsupported_items=draft.unsupported_items,
    )

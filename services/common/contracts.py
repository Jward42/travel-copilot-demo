import re
import unicodedata
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Literal

from pydantic import UUID4, BaseModel, ConfigDict, Field, field_validator, model_validator
from services.common.traveler_time import validate_timezone


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequestError(Contract):
    detail: str | list[str]


def decimal_string(value: object) -> Decimal:
    if not isinstance(value, str):
        raise ValueError("amount must be a decimal string")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal amount") from exc
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2:
        raise ValueError("amount must be finite, nonnegative, and have at most two decimals")
    return amount


class PriceBasis(StrEnum):
    TOTAL = "TOTAL_WITH_TAXES_AND_FEES"
    BASE = "BASE_ONLY"
    UNKNOWN = "UNKNOWN"


class Money(Contract):
    amount: Decimal
    currency: Literal["USD"]
    price_basis: PriceBasis

    @field_validator("amount", mode="before")
    @classmethod
    def parse_amount(cls, value: object) -> Decimal:
        return decimal_string(value)


Preference = Literal["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price", "stable_option_id"]
ExecutionMode = Literal["fixture", "live"]


MAX_DATE_WINDOW_DAYS = 62
MAX_TRAVELERS = 6
GROUP_TRAVEL_MESSAGE = "I can plan for up to 6 travelers. For a larger party, please contact a group-travel service."


UnsupportedKind = Literal[
    "premium_cabin", "rental_car", "activities", "hotel_area_amenities", "minimum_hotel_class",
    "specific_hotel", "specific_airline", "bags_refundable", "flights_only_hotel_only",
    "several_origins", "pets_accessibility", "nonstop_both_ways", "arrival_home_deadline",
    "partial_lodging", "two_trips", "safety_visa_advisory", "other",
]


class UnsupportedItem(Contract):
    kind: UnsupportedKind
    strength: Literal["required", "preferred", "unclear"]
    accepted: bool = False
    name: str | None = Field(default=None, max_length=80)
    material: bool | None = None

    @model_validator(mode="after")
    def name_only_for_hotel(self):
        if self.name is not None and self.kind != "specific_hotel":
            raise ValueError("a name belongs only to a specific hotel")
        return self


MATERIAL_UNSUPPORTED_KINDS = frozenset({
    "premium_cabin", "specific_hotel", "flights_only_hotel_only", "pets_accessibility",
    "nonstop_both_ways", "two_trips",
})


# Brands with many properties per city: "only the Hilton" names no single hotel to price.
CHAIN_BRANDS = frozenset({
    "hilton", "marriott", "hyatt", "sheraton", "westin", "holiday inn", "holiday inn express", "hampton inn",
    "hampton", "best western", "courtyard", "doubletree", "embassy suites", "radisson", "wyndham", "la quinta",
    "motel 6", "comfort inn", "ibis", "novotel", "intercontinental", "ihg", "accor", "hilton garden inn",
    "residence inn", "fairfield inn", "springhill suites", "homewood suites", "candlewood suites", "days inn",
    "super 8", "quality inn", "kimpton", "aloft", "renaissance", "crowne plaza",
})


def hotel_key(name: str) -> str:
    """Casefolded words without accents, punctuation, or a leading "the"."""
    folded = "".join(c for c in unicodedata.normalize("NFD", name.casefold()) if not unicodedata.combining(c))
    words = re.sub(r"[^a-z0-9]+", " ", folded).split()
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def named_hotel(items: list[UnsupportedItem]) -> tuple[str, Literal["only", "prefer"]] | None:
    """The hotel the traveler asked for and how strictly; None when hotels are compared as usual."""
    for item in items:
        if item.kind == "specific_hotel" and item.name and not item.accepted:
            if item.strength != "required":
                return item.name, "prefer"
            if hotel_key(item.name) not in CHAIN_BRANDS:
                return item.name, "only"
    return None


def blocks_search(item: UnsupportedItem) -> bool:
    material = item.material if item.material is not None else item.kind in MATERIAL_UNSUPPORTED_KINDS
    if item.kind == "specific_hotel" and item.name and hotel_key(item.name) not in CHAIN_BRANDS:
        return False  # A named property is searched by name (PR 7).
    return material and item.strength != "preferred" and not item.accepted


class TripFields(Contract):
    """One origin, one or two alternative destinations, and zero to two budgets.

    No budget means cost discovery. Budgets are evaluation inputs only and never
    enter a provider query.

    With `nights` set, the dates are flexible: `outbound_date` is the earliest
    departure and `return_date` the latest return, and the planner checks a bounded
    sample of start dates for a trip of that many nights. Without it, the dates are fixed.
    """

    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destinations: list[str] = Field(min_length=1, max_length=2)
    outbound_date: date
    return_date: date
    adults: int = Field(ge=1, le=MAX_TRAVELERS)
    rooms: int = Field(ge=1)
    currency: Literal["USD"]
    budgets: list[str] = Field(max_length=2)
    budget_basis: Literal["total", "per_person"] = "total"
    budget_per_person: list[str] = Field(default_factory=list, max_length=2)
    preference_order: list[Preference]
    nights: int | None = Field(default=None, ge=1)
    weekend_only: bool = False
    # Nearby airports: the airports searched for an origin or destination code (the code first),
    # and where hotels are searched for a destination. Empty means the code alone.
    airport_groups: dict[str, list[str]] = Field(default_factory=dict)
    stay_areas: dict[str, str] = Field(default_factory=dict)
    unsupported_items: list[UnsupportedItem] = Field(default_factory=list)

    def airports_for(self, code: str) -> list[str]:
        return self.airport_groups.get(code) or [code]

    @property
    def flexible_dates(self) -> bool:
        return self.nights is not None

    @field_validator("budgets", mode="before")
    @classmethod
    def parse_budgets(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("budgets must be a list")
        for item in value:
            decimal_string(item)
        return value

    @field_validator("budget_per_person", mode="before")
    @classmethod
    def parse_person_budgets(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("per-person budgets must be a list")
        for item in value:
            decimal_string(item)
        return value

    @model_validator(mode="before")
    @classmethod
    def derive_person_budgets(cls, value: object) -> object:
        if isinstance(value, dict) and value.get("budget_basis") == "per_person" and not value.get("budgets"):
            amounts, travelers = value.get("budget_per_person"), value.get("adults")
            if isinstance(amounts, list) and isinstance(travelers, int):
                return {**value, "budgets": [f"{decimal_string(item) * travelers:.2f}" for item in amounts]}
        return value

    @model_validator(mode="after")
    def validate_trip(self):
        if any(blocks_search(item) for item in self.unsupported_items):
            raise ValueError("unsupported requirements must be resolved before searching")
        if any(not re.fullmatch(r"[A-Z]{3}", code) for code in self.destinations):
            raise ValueError("destinations must be IATA airport codes")
        if self.origin in self.destinations or len(set(self.destinations)) != len(self.destinations):
            raise ValueError("destinations must be distinct and differ from the origin")
        if self.outbound_date >= self.return_date:
            raise ValueError("the return date must follow the outbound date")
        if len({decimal_string(item) for item in self.budgets}) != len(self.budgets):
            raise ValueError("budgets must be distinct")
        if self.budget_basis == "per_person":
            if (not self.budget_per_person or len(self.budget_per_person) != len(self.budgets)
                    or any(decimal_string(original) * self.adults != decimal_string(total)
                           for original, total in zip(self.budget_per_person, self.budgets))):
                raise ValueError("per-person budgets must match the traveler count and total budgets")
        elif self.budget_per_person:
            raise ValueError("total budgets cannot include per-person source amounts")
        if not self.preference_order or len(set(self.preference_order)) != len(self.preference_order):
            raise ValueError("preferences must be a nonempty ordered set")
        if self.nights is not None:
            span = (self.return_date - self.outbound_date).days
            if span > MAX_DATE_WINDOW_DAYS:
                raise ValueError("a flexible date range can span at most 62 days")
            if self.nights > span:
                raise ValueError("the trip length must fit inside the date range")
            if len(self.destinations) != 1:
                raise ValueError("flexible dates are searched for one destination at a time")
        elif self.weekend_only:
            raise ValueError("weekend-only applies to flexible dates")
        places = {self.origin, *self.destinations}
        for code, airports in self.airport_groups.items():
            if code not in places or not airports or airports[0] != code or len(set(airports)) != len(airports) \
                    or len(airports) > 4 or any(not re.fullmatch(r"[A-Z]{3}", item) for item in airports):
                raise ValueError("an airport group lists distinct codes, starting with its trip code")
        origin_airports = set(self.airports_for(self.origin))
        if any(origin_airports & set(self.airports_for(code)) for code in self.destinations):
            raise ValueError("a destination airport is also a departure airport")
        if any(code not in self.destinations or not area.strip() or len(area) > 60
               for code, area in self.stay_areas.items()):
            raise ValueError("stay areas belong to destinations")
        return self

    @property
    def cost_discovery(self) -> bool:
        return not self.budgets


class TripDraft(TripFields):
    schema_version: Literal[2]


class TripRevision(Contract):
    """Only explicitly supplied fields replace facts from an immutable saved plan."""

    origin: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    destinations: list[str] | None = Field(default=None, min_length=1, max_length=2)
    outbound_date: date | None = None
    return_date: date | None = None
    adults: int | None = Field(default=None, ge=1, le=MAX_TRAVELERS)
    rooms: int | None = Field(default=None, ge=1)
    budgets: list[str] | None = Field(default=None, max_length=2)
    budget_basis: Literal["total", "per_person"] | None = None
    budget_per_person: list[str] | None = Field(default=None, max_length=2)
    preference_order: list[Preference] | None = None
    # null turns a flexible-date plan into a fixed-date one (for example, "take the other dates").
    nights: int | None = Field(default=None, ge=1)
    weekend_only: bool | None = None
    airport_groups: dict[str, list[str]] | None = None
    stay_areas: dict[str, str] | None = None
    # Compare all hotels instead of the named one the plan searched.
    any_hotel: bool = False
    # Price only the preferred named hotel, searched by its name.
    only_named_hotel: bool = False
    rerun: bool = False
    timezone: str | None = None

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, value: str | None) -> str | None:
        return validate_timezone(value) if value is not None else None


class ConfirmedTripRequest(TripFields):
    schema_version: Literal[2]
    request_id: str = Field(min_length=1)
    confirmed_at: datetime

    @model_validator(mode="after")
    def validate_confirmation(self):
        if self.confirmed_at.tzinfo is None or self.confirmed_at.utcoffset() is None:
            raise ValueError("confirmed_at must include a timezone")
        return self


class DraftResponse(Contract):
    schema_version: Literal[2]
    request_id: str
    draft: TripDraft
    status: Literal["awaiting_confirmation"]


class ConfirmationResponse(Contract):
    schema_version: Literal[1]
    request_id: str
    confirmed_at: datetime
    execution_mode: ExecutionMode
    status: Literal["planning"]


class LiveAccess(Contract):
    """Whether a live-mode access code is valid and live prices are available right now."""

    status: Literal["ready", "paused", "refused"]
    reason: str | None = None
    message: str


class DraftFields(Contract):
    """Partially known trip facts gathered during clarification; code validates them."""

    origin: str | None = None
    origin_ambiguous: str | None = None
    destinations: list[str] = Field(default_factory=list)
    destinations_ambiguous: list[str] = Field(default_factory=list)
    outbound_date: date | None = None
    return_date: date | None = None
    date_question: str | None = None
    adults: int | None = None
    rooms: int | None = None
    budgets: list[str] = Field(default_factory=list)
    budget_basis: Literal["total", "per_person"] = "total"
    budget_per_person: list[str] = Field(default_factory=list)
    budget_issue: Literal["hotel_per_night", "separate_caps", "range", "points", "implausible", "amount_mismatch", "basis_unclear"] | None = None
    budget_issue_amount: str | None = None
    cost_discovery: bool = False
    # Flexible dates: outbound_date and return_date bound the range; nights is the trip length.
    flexible_dates: bool = False
    nights: int | None = None
    weekend_only: bool = False
    airport_groups: dict[str, list[str]] = Field(default_factory=dict)
    stay_areas: dict[str, str] = Field(default_factory=dict)
    # What the traveler said matters most (first in the preference order), and short trip interests
    # that destination ideas may use. Empty means not stated: the default order applies.
    top_priority: Literal["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price"] | None = None
    interests: list[str] = Field(default_factory=list, max_length=5)
    # Requests beyond what the app prices: children (priced as adults), several cities in one trip,
    # a one-way flight, or a budget in another currency. Intake explains each before confirmation.
    children: int | None = Field(default=None, ge=0)
    multi_city: bool = False
    one_way: bool = False
    budget_currency: str | None = None
    budget_currency_conflict: bool = False
    unsupported_items: list[UnsupportedItem] = Field(default_factory=list)


class ConversationMessage(Contract):
    message: str = Field(min_length=1, max_length=2000)
    timezone: str | None = None
    locale: str | None = Field(default=None, max_length=64)
    # A new conversation may bring its own ID, so the browser can open the trace stream before the first reply.
    request_id: UUID4 | None = None

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, value: str | None) -> str | None:
        return validate_timezone(value) if value is not None else None


class DestinationSuggestion(Contract):
    key: str
    place: str
    airport_code: str | None = None
    reason: str
    price_status: Literal["unpriced"] = "unpriced"
    fixture_price_available: bool = False


class DestinationSelection(Contract):
    keys: list[str] = Field(min_length=1, max_length=2)


class ConversationState(Contract):
    schema_version: Literal[2]
    request_id: str
    status: Literal[
        "clarification_needed", "suggestions_offered", "awaiting_confirmation", "planning",
        "failed",
    ]
    draft: DraftFields
    draft_version: str
    questions: list[str]
    notes: list[str]
    suggestions: list[DestinationSuggestion] = Field(default_factory=list)
    message: str
    # True when `message` is a checked reply that already asks every question in `questions`.
    questions_in_message: bool = False


class ConfirmationIntent(Contract):
    draft_version: str = Field(min_length=1)


class ToolTripQuery(Contract):
    """One budget-free search for one destination; a second destination is a second query."""

    schema_version: Literal[2]
    request_id: str
    trace_id: str
    tool_call_id: str
    execution_mode: ExecutionMode
    origin: str
    destination: str
    outbound_date: date
    return_date: date
    adults: int = Field(ge=1, le=MAX_TRAVELERS)
    rooms: int
    currency: Literal["USD"]
    # Nearby airports: searched together in one flight search; empty means the code alone.
    origin_airports: list[str] = Field(default_factory=list)
    destination_airports: list[str] = Field(default_factory=list)
    stay_area: str | None = None
    # A named hotel (PR 7): "only" searches that property by name; "prefer" ranks it first when listed.
    hotel_name: str | None = Field(default=None, max_length=80)
    hotel_match: Literal["only", "prefer"] | None = None


class LodgingSearchScope(Contract):
    """The stay priced after a flight's destination-local arrival is known."""

    destination: str
    check_in: date
    check_out: date
    adults: int = Field(ge=1, le=MAX_TRAVELERS)
    rooms: int
    currency: Literal["USD"]
    stay_area: str | None = None
    hotel_name: str | None = Field(default=None, max_length=80)
    hotel_match: Literal["only", "prefer"] | None = None


class EvidenceRef(Contract):
    evidence_id: str
    origin: Literal["synthetic", "provider"]
    provider: str | None = None
    captured_at: datetime | None = None
    sanitizer_version: str
    sanitized_payload_key: str


class FlightQuote(Contract):
    money: Money
    amount_scope: Literal["full_party", "per_traveler", "unknown"]
    # "inferred": the provider does not label the passenger unit; observed responses support whole-party.
    scope_evidence: Literal["stated", "inferred"] = "stated"
    queried_adults: int
    itinerary_kind: Literal["round_trip"]
    outbound_date: date
    return_date: date
    mandatory_fee_status: Literal["included", "excluded", "unknown"]


class LodgingQuote(Contract):
    money: Money
    amount_scope: Literal["full_stay", "per_night", "unknown"]
    quoted_guests: int
    quoted_rooms: int | None
    room_capacity: int | None
    check_in: date
    check_out: date
    nights: int
    mandatory_fee_status: Literal["included", "excluded", "unknown"]


class FlightOption(Contract):
    candidate_id: str
    origin: str
    destination: str
    airlines: list[str] = Field(default_factory=list, max_length=4)
    stops_each_way: int
    stops_basis: Literal["both_directions", "outbound_only"] = "both_directions"
    # Destination-local date from the final outbound segment, when the provider supplies it.
    arrival_date: date | None = None
    quote: FlightQuote
    evidence_refs: list[str] = Field(min_length=1)


class LodgingOption(Contract):
    candidate_id: str
    name: str = Field(max_length=120)
    property_type: str | None = Field(default=None, max_length=40)
    guest_rating: Decimal | None
    # Provider star class (1–5) when the listing states it; None when unknown.
    hotel_class: int | None = Field(default=None, ge=1, le=5)
    quote: LodgingQuote
    evidence_refs: list[str] = Field(min_length=1)
    # True when this property is the hotel the traveler named.
    requested: bool = False


class CandidatePool(Contract):
    candidate_pool_id: str
    flights: list[FlightOption]
    lodging: list[LodgingOption]


class ProviderUsage(Contract):
    provider_calls: int = 0
    cache_hits: int = 0
    estimated_cost_usd: Decimal = Decimal("0")


class ToolEnvelope(Contract):
    schema_version: Literal[2]
    status: Literal["ok", "partial", "error"]
    execution_mode: ExecutionMode
    provider: str | None = None
    captured_at: datetime | None = None
    payload: CandidatePool | None
    evidence_refs: list[EvidenceRef]
    warnings: list[str]
    usage: ProviderUsage = Field(default_factory=ProviderUsage)
    error_code: Literal["FIXTURE_NOT_AVAILABLE", "PROVIDER_LIMIT_REACHED", "PROVIDER_ERROR",
                        "PROVIDER_CURRENCY_MISMATCH",
                        "PROVIDER_NO_RESULTS", "PARTY_UNSUPPORTED"] | None = None


class InformationalQuote(Contract):
    candidate_id: str
    money: Money
    evidence_refs: list[str]
    reason_code: str


TotalKind = Literal["verified", "estimated"]
UnverifiedItem = Literal[
    "FLIGHT_MANDATORY_FEES", "FLIGHT_PARTY_COVERAGE", "LODGING_MANDATORY_FEES",
    "LODGING_ROOM_CAPACITY", "LODGING_ROOM_COUNT",
]
# A stay a traveler expecting a standard hotel should be told about before choosing it.
StayFlag = Literal["HOSTEL", "MOTEL", "VACATION_RENTAL", "ONE_STAR", "UNRATED"]


class ArrivalTransfer(Contract):
    """Typical drive from the arrival airport to where the traveler stays; context only, not in the total."""

    airport: str
    stay_area: str
    typical_drive_minutes: int
    closest_airport: str
    closest_drive_minutes: int
    far: bool


class SelectedOption(Contract):
    candidate_id: str
    kind: Literal["flight", "lodging"]
    label: str
    detail: str
    money: Money
    evidence_refs: list[str]
    # Flights only: the departure and arrival airports, which can differ within a nearby-airport group.
    route: list[str] = Field(default_factory=list, max_length=2)
    # Lodging only: this is the hotel the traveler named.
    requested: bool = False


class Selection(Contract):
    """A flight and a full stay with a complete total; `total_kind` is the weaker of the two."""

    flight: SelectedOption
    lodging: SelectedOption
    total: Money
    total_kind: TotalKind
    unverified_items: list[UnverifiedItem]
    # Nullable for saved plans made before arrival-aware hotel pricing.
    arrival_date: date | None = None
    check_in: date | None = None
    check_out: date | None = None
    hotel_nights: int | None = None
    stay_flags: list[StayFlag] = Field(default_factory=list)
    arrival_transfer: ArrivalTransfer | None = None

    @model_validator(mode="after")
    def check_stay_dates(self):
        stay = (self.check_in, self.check_out, self.hotel_nights)
        if self.arrival_date is None and all(value is None for value in stay):
            return self  # persisted plans from before arrival-aware pricing
        if any(value is None for value in stay) or not ((self.arrival_date is None or self.arrival_date == self.check_in)
                and self.check_in < self.check_out
                and self.hotel_nights == (self.check_out - self.check_in).days):
            raise ValueError("selected hotel dates must match the flight arrival and stay length")
        return self


class SelectionStep(Contract):
    """What changes from one shown option to another, computed in code.

    The explanation phrases these facts ("USD 250 more buys a nonstop flight; the hotel is
    unchanged") instead of working out differences itself.
    """

    extra: Money  # the absolute difference between the two totals
    costs_more: bool
    flight_change: str | None = None
    stay_change: str | None = None


class OtherOption(Contract):
    """Another complete option within the same budget, shown beside the recommendation."""

    reason: Literal["LOWEST_WITHIN_BUDGET", "STANDARD_STAY_WITHIN_BUDGET", "NEAR_AIRPORT_WITHIN_BUDGET"]
    selection: Selection
    remaining: Money
    step: SelectionStep | None = None  # from the recommendation to this option


class BudgetResult(Contract):
    budget: Decimal
    status: Literal["feasible", "infeasible", "unavailable"]
    reason_code: str | None
    selection: Selection | None
    # Verified totals only; an estimate is never placed in this field.
    hard_total: Money | None
    estimated_total: Money | None
    remaining: Money | None
    remaining_is_estimate: bool
    # The recommendation follows the preference order; these let the traveler choose differently:
    # the lowest total within the budget, and a standard stay when the recommendation's stay is flagged.
    other_options: list[OtherOption] = Field(default_factory=list, max_length=3)


class CostDiscovery(Contract):
    status: Literal["available", "unavailable"]
    reason_code: str | None
    lowest: Selection | None
    preferred: Selection | None
    # When the lowest option's stay is flagged (a hostel, for example), the lowest with a standard stay.
    lowest_standard: Selection | None = None
    # When the lowest option lands at a far airport of a nearby-airport group, the lowest landing nearer.
    lowest_near_airport: Selection | None = None
    preferred_step: SelectionStep | None = None  # from the lowest option to the preferred one


class WeatherQuery(Contract):
    """Weather for one destination over the trip dates; it never carries a budget or traveler text."""

    schema_version: Literal[2]
    request_id: str
    trace_id: str
    tool_call_id: str
    execution_mode: ExecutionMode
    destination: str
    outbound_date: date
    return_date: date


class WeatherDay(Contract):
    date: date
    high_c: float
    low_c: float
    precipitation_probability_pct: int | None = Field(default=None, ge=0, le=100)


WeatherReason = Literal[
    "WEATHER_NOT_CONFIGURED", "WEATHER_SOURCE_FAILED", "WEATHER_OUTSIDE_FORECAST", "WEATHER_LIVE_ONLY",
    "WEATHER_LOCATION_UNKNOWN",
]


class WeatherContext(Contract):
    """Enriching context only: it never enters a total, a budget check, or a ranking."""

    status: Literal["available", "unavailable"]
    summary: str | None = None
    reason_code: WeatherReason | None = None
    provider: str | None = None
    days: list[WeatherDay] = Field(default_factory=list)
    # Trip dates the forecast does not reach yet; the summary says so instead of filling them in.
    missing_dates: list[date] = Field(default_factory=list)
    evidence_ref: EvidenceRef | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.status == "available" and (not self.summary or not self.days or not self.evidence_ref
                                           or not self.evidence_ref.captured_at):
            raise ValueError("available weather requires a summary, forecast days, and captured evidence")
        if self.status == "unavailable" and (self.summary is not None or self.days or not self.reason_code):
            raise ValueError("unavailable weather carries a reason and no forecast")
        return self


def weather_not_configured() -> WeatherContext:
    return WeatherContext(status="unavailable", reason_code="WEATHER_NOT_CONFIGURED")


class AnnualEventNote(Contract):
    """A major annual event usually held in the trip's months, from a curated, cited list."""

    name: str
    timing: str
    source_url: str


class HolidayNote(Contract):
    name: str
    date: date


class LocalContext(Contract):
    """Context only, like weather: never in a total, a budget check, a ranking, or the explanation."""

    annual_events: list[AnnualEventNote] = Field(default_factory=list)
    holidays: list[HolidayNote] = Field(default_factory=list)


class AlternativeResult(Contract):
    destination: str
    candidate_pool_id: str | None
    execution_mode: ExecutionMode
    provider: str | None
    captured_at: datetime | None
    availability: Literal["available", "unavailable"] = "available"
    reason_code: str | None = None
    budget_results: list[BudgetResult] = Field(max_length=2)
    budgets_same_selection: bool | None
    # Two budgets with different picks: what the higher budget's pick changes, from the lower budget's.
    budget_step: SelectionStep | None = None
    cost_discovery: CostDiscovery | None
    informational_quotes: list[InformationalQuote]
    evidence_refs: list[EvidenceRef]
    weather: WeatherContext = Field(default_factory=weather_not_configured)
    local_context: LocalContext = Field(default_factory=LocalContext)


class DestinationComparison(Contract):
    status: Literal["ranked", "not_ranked"]
    reason_code: str | None
    lower_destination: str | None
    difference: Money | None
    uses_estimate: bool
    # standard_stay: both totals use a standard hotel. any_stay: one destination has none, so the lower
    # total may use a flagged stay (lower_uses_flagged_stay), which the page and explanation must say.
    basis: Literal["standard_stay", "any_stay"] = "any_stay"
    lower_uses_flagged_stay: bool = False


class DateOption(Contract):
    """One checked start date of a flexible-date plan and the total its dates are compared on.

    That total is the lowest complete total with a standard stay; only when a date has no standard
    stay is it the lowest total overall, and `stay_flags` then says what the stay is.
    """

    outbound_date: date
    return_date: date
    status: Literal["available", "unavailable"]
    reason_code: str | None = None
    lowest_total: Money | None = None
    total_kind: TotalKind | None = None
    stay_flags: list[StayFlag] = Field(default_factory=list)
    chosen: bool = False


class Explanation(Contract):
    text: str
    source: Literal["model", "template"]
    attempts: int
    violations: list[str]


class PlanResult(Contract):
    schema_version: Literal[2]
    plan_version_id: str
    request_id: str
    trace_id: str
    execution_mode: ExecutionMode
    display_label: str
    oldest_provider_capture_time: datetime | None = None
    outcome: Literal["delivered", "partially_delivered"] = "delivered"
    alternatives: list[AlternativeResult] = Field(min_length=1, max_length=2)
    comparison: DestinationComparison | None
    explanation: Explanation | None
    warnings: list[str]
    # The confirmed ranking order, so the explanation can say why a pick fits the traveler.
    preference_order: list[Preference] = Field(default_factory=list)
    # Flexible-date plans only: every checked start date, with the chosen one marked.
    date_options: list[DateOption] = Field(default_factory=list, max_length=4)
    # The hotel the traveler named, and whether only it was priced ("only") or ranked first ("prefer").
    requested_hotel: str | None = None
    requested_hotel_match: Literal["only", "prefer"] | None = None
    # A preferred hotel that names one property can be priced alone, by name, in a confirmed revision.
    requested_hotel_can_price_alone: bool = False

    @model_validator(mode="before")
    @classmethod
    def drop_plan_level_weather(cls, data):
        """Plans saved before M3.2 carried one plan-level weather field that was never available.

        Weather now belongs to each destination; dropping the old field loses nothing and keeps
        those saved versions readable.
        """
        if isinstance(data, dict) and "weather" in data:
            data = {key: value for key, value in data.items() if key != "weather"}
        return data


class ProgressEvent(Contract):
    schema_version: Literal[2]
    request_id: str
    sequence: int = Field(ge=1)
    kind: Literal["stage", "result", "error"]
    stage: Literal["awaiting_confirmation", "retrieving", "evaluating", "composing"] | None
    status: Literal["pending", "running", "completed", "failed"]
    message: str
    result: PlanResult | None = None
    error_code: Literal["PLANNING_FAILED", "PLANNING_INTERRUPTED", "LIVE_LIMIT_REACHED",
                        "REQUIRED_EVIDENCE_MISSING"] | None = None


class TraceGuardrail(Contract):
    """One deterministic check a step ran, and whether it passed."""
    name: str
    passed: bool
    detail: str = ""


class TraceTokens(Contract):
    input: int | None = None
    output: int | None = None


class TraceEvent(Contract):
    """What one step of a request is doing or did; the same record in recorded and live runs.

    A step emits `running` when it starts and one closing event with the same `step_id`.
    `node` is the box in the system diagram; `step` names the specific piece of work.
    """
    schema_version: Literal[1]
    request_id: str
    sequence: int = Field(ge=1)
    step_id: str
    node: Literal["extract", "validate", "clarify", "confirm", "retrieve", "rank", "explain", "check", "save"]
    step: str
    kind: Literal["llm", "code", "api", "human"]
    status: Literal["running", "waiting", "ok", "blocked", "retry", "error"]
    title: str
    started_at: datetime
    duration_ms: int | None = None
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    guardrails: list[TraceGuardrail] = Field(default_factory=list)
    tokens: TraceTokens | None = None
    mode: Literal["replay", "fixture", "live"]


class SavedPlan(Contract):
    """An immutable plan version reopened by its identifier."""

    schema_version: Literal[2]
    plan_version_id: str
    request_id: str
    version_number: int = Field(ge=1)
    created_at: datetime
    parent_plan_version_id: str | None = None
    fresh_until: datetime | None = None
    is_stale: bool
    request: ConfirmedTripRequest
    result: PlanResult


def complete_money(amount: Decimal) -> Money:
    return Money(amount=f"{amount:.2f}", currency="USD", price_basis=PriceBasis.TOTAL)


class PlanFeedback(Contract):
    """A traveler's rating of a delivered plan; no account data."""

    helpful: bool
    note: str | None = Field(default=None, max_length=500)


class FeedbackReceipt(Contract):
    plan_version_id: str
    recorded: bool

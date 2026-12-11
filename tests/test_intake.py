from datetime import date

from services.common.contracts import DraftFields
from services.planner.app.intake import (
    ExtractionResult, clarification_limit_message, country_places, find_issues, merge, to_trip_draft,
)

TODAY = date(2026, 10, 1)
COMPLETE = DraftFields(origin="SFO", destinations=["SEA"], outbound_date=date(2027, 4, 12),
                       return_date=date(2027, 4, 16), adults=2, rooms=1, budgets=["1800"])


def codes(draft: DraftFields) -> list[str]:
    return [issue.code for issue in find_issues(draft, TODAY)]


def test_merge_keeps_fields_the_message_did_not_address():
    merged = merge(COMPLETE, ExtractionResult(rooms=2))
    assert merged.rooms == 2
    assert merged.origin == "SFO" and merged.destinations == ["SEA"] and merged.budgets == ["1800"]


def test_merge_resolves_an_ambiguous_origin_with_a_code():
    ambiguous = merge(DraftFields(), ExtractionResult(origin_ambiguous="New York"))
    assert ambiguous.origin is None and ambiguous.origin_ambiguous == "New York"
    resolved = merge(ambiguous, ExtractionResult(origin="jfk"))
    assert resolved.origin == "JFK" and resolved.origin_ambiguous is None


def test_merge_switches_between_budget_and_cost_discovery():
    discovery = merge(COMPLETE, ExtractionResult(cost_discovery=True))
    assert discovery.cost_discovery and discovery.budgets == []
    budgeted = merge(discovery, ExtractionResult(budgets=["2500.00"]))
    assert not budgeted.cost_discovery and budgeted.budgets == ["2500.00"]


def test_merge_ignores_unparseable_dates():
    assert merge(COMPLETE, ExtractionResult(outbound_date="next spring")).outbound_date == date(2027, 4, 12)


def test_next_weekend_without_calendar_dates_requires_clarification_even_if_model_guesses():
    guessed = ExtractionResult(outbound_date="2026-10-09", return_date="2026-10-11")
    draft = merge(DraftFields(), guessed, "Actually, sometime next weekend")
    assert draft.outbound_date is None and draft.return_date is None
    assert "dates_missing" in codes(draft)
    explicit = merge(COMPLETE, guessed, "Next weekend, Oct 9-11")
    assert explicit.outbound_date == date(2026, 10, 9)


def test_unrelated_next_weekend_does_not_erase_settled_dates():
    update = ExtractionResult(outbound_date="2026-10-09", return_date="2026-10-11", budgets=["1500"])
    draft = merge(COMPLETE, update, "I will tell my partner next weekend; budget is $1,500")
    assert (draft.outbound_date, draft.return_date) == (COMPLETE.outbound_date, COMPLETE.return_date)
    assert draft.budgets == ["1500"]


def test_round_limit_summary_deduplicates_fields_and_hides_unknown_codes():
    message = clarification_limit_message(["dates_missing", "dates_conflict", "unknown_internal_code"])
    assert message.count("departure and return dates") == 1
    assert "trip details" in message and "unknown_internal_code" not in message


def test_complete_draft_has_no_issues_and_hands_off():
    assert codes(COMPLETE) == []
    trip = to_trip_draft(COMPLETE)
    assert trip.destinations == ["SEA"] and trip.budgets == ["1800.00"]


def test_empty_draft_asks_one_question_per_group_in_order():
    assert codes(DraftFields()) == ["origin_missing", "destination_missing", "dates_missing",
                                    "party_missing", "budget_missing"]


def test_cost_discovery_needs_no_budget_question():
    assert codes(COMPLETE.model_copy(update={"budgets": [], "cost_discovery": True})) == []


def test_conflicts_are_blocking():
    conflicted = COMPLETE.model_copy(update={"return_date": date(2027, 4, 10), "rooms": 3,
                                             "destinations": ["SFO"]})
    assert codes(conflicted) == ["destination_is_origin", "dates_conflict", "party_conflict"]


def test_past_dates_and_limits_are_blocking():
    draft = COMPLETE.model_copy(update={"outbound_date": date(2026, 9, 1), "return_date": date(2026, 9, 5),
                                        "destinations": ["SEA", "PDX", "LAX"], "budgets": ["1", "2", "3"]})
    assert codes(draft) == ["too_many_destinations", "dates_past", "too_many_budgets"]


def test_ambiguous_places_and_invalid_budget_are_questions():
    draft = COMPLETE.model_copy(update={"origin": None, "origin_ambiguous": "Bay Area",
                                        "destinations_ambiguous": ["London"], "budgets": ["two grand"]})
    assert codes(draft) == ["origin_ambiguous", "destination_ambiguous", "budget_invalid"]


def test_every_confirmed_shape_is_handed_off():
    two = to_trip_draft(COMPLETE.model_copy(update={"destinations": ["SEA", "PDX"]}))
    assert two.destinations == ["SEA", "PDX"]
    discovery = to_trip_draft(COMPLETE.model_copy(update={"budgets": [], "cost_discovery": True}))
    assert discovery.budgets == [] and discovery.cost_discovery
    assert to_trip_draft(COMPLETE.model_copy(update={"budgets": ["1800", "2600"]})).budgets == ["1800.00", "2600.00"]




def test_an_unnamed_airport_in_a_multi_airport_city_becomes_a_question():
    from services.planner.app.intake import unstated_metro_airports

    guessed = ExtractionResult(origin="ORD", destinations=["LON", "AUS"])
    update = unstated_metro_airports(guessed, "Flying out of Chicago to London or Austin")
    assert update.origin is None and update.origin_ambiguous == "Chicago"
    assert update.destinations == ["AUS"] and update.destinations_ambiguous == ["London"]


def test_a_named_airport_or_code_is_kept():
    from services.planner.app.intake import unstated_metro_airports

    named = ExtractionResult(origin="MDW", destinations=["JFK", "LHR"])
    assert unstated_metro_airports(named, "Chicago Midway to jfk, then Heathrow") == named


def test_an_airport_settled_in_an_earlier_turn_is_not_rechecked():
    from services.planner.app.intake import unstated_metro_airports

    repeated = ExtractionResult(destinations=["JFK"], outbound_date="2026-12-02")
    settled = DraftFields(origin="SFO", destinations=["JFK"])
    assert unstated_metro_airports(repeated, "December 2 to 5", settled) == repeated


def test_a_city_with_one_major_airport_is_resolved_instead_of_asked():
    from services.planner.app.intake import unstated_metro_airports

    over_cautious = ExtractionResult(origin_ambiguous="San Francisco International",
                                     destinations_ambiguous=["Seattle", "Portland", "London"])
    update = unstated_metro_airports(over_cautious, "SF to Seattle, Portland, or London")
    assert update.origin == "SFO" and update.origin_ambiguous is None
    assert update.destinations == ["SEA", "PDX"] and update.destinations_ambiguous == ["London"]
    assert unstated_metro_airports(ExtractionResult(origin_ambiguous="Bay Area"), "Bay Area").origin_ambiguous == "Bay Area"


def test_a_yearless_date_already_past_moves_to_next_year_in_code():
    from services.planner.app.intake import roll_yearless_dates

    past = ExtractionResult(outbound_date="2026-09-20", return_date="2026-09-24")
    rolled = roll_yearless_dates(past, "Seattle to Denver, Sept 20-24", TODAY)
    assert (rolled.outbound_date, rolled.return_date) == ("2027-09-20", "2027-09-24")
    assert roll_yearless_dates(past, "Sept 20-24 2026", TODAY) == past  # a stated year is the traveler's
    window = ExtractionResult(window_start="2026-06-01", window_end="2026-06-30", nights=3)
    assert roll_yearless_dates(window, "a long weekend in June", TODAY).window_start == "2027-06-01"
    future = ExtractionResult(outbound_date="2026-12-01", return_date="2026-12-05")
    assert roll_yearless_dates(future, "Dec 1-5", TODAY) == future


def country_trip_draft(**changes) -> DraftFields:
    base = dict(origin="BOS", destinations=["ITA"], outbound_date=date(2027, 3, 1), return_date=date(2027, 3, 15),
                adults=2, rooms=1, budgets=["10000.00"])
    return DraftFields.model_validate({**base, **changes})


def test_a_country_written_as_a_code_becomes_a_question_before_any_search():
    draft = country_places(country_trip_draft(), "Two of us from Boston to Italy in March, about $8,000")
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Italy"]
    [issue] = find_issues(draft, TODAY)
    assert issue.code == "destination_ambiguous" and "Which city or airport in Italy" in issue.question


def test_the_origins_country_is_not_taken_for_the_destination():
    draft = country_places(country_trip_draft(), "From the United States to Italy, two of us")
    assert draft.origin == "BOS" and draft.destinations_ambiguous == ["Italy"]


def test_a_code_that_is_no_airport_is_asked_about_and_real_codes_pass():
    assert codes(country_trip_draft(destinations=["QQQ"])) == ["destination_invalid"]
    assert codes(country_trip_draft(origin="QQQ", destinations=["FCO"])) == ["origin_invalid"]
    assert codes(country_trip_draft(destinations=["FCO"])) == []
    assert country_places(country_trip_draft(destinations=["FCO"]), "to Italy").destinations == ["FCO"]


def test_a_city_area_code_resolves_to_the_citys_one_major_airport_or_asks():
    toronto = country_places(country_trip_draft(origin="YTO", destinations=["SFO"]), "From Toronto to San Francisco")
    assert toronto.origin == "YYZ" and toronto.destinations == ["SFO"]
    osaka = country_places(country_trip_draft(destinations=["OSA"]), "From Boston to Osaka")
    assert osaka.destinations == [] and osaka.destinations_ambiguous == ["Osaka"]
    assert codes(osaka) == ["destination_ambiguous"]


def test_a_country_written_both_as_a_code_and_a_place_is_asked_about_once():
    draft = country_places(country_trip_draft(destinations_ambiguous=["Italy"], flexible_dates=True, nights=14,
                                              outbound_date=date(2027, 3, 1), return_date=date(2027, 3, 31)),
                           "Two of us from Boston to Italy for two weeks in March")
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Italy"]
    assert codes(draft) == ["destination_ambiguous"]  # not "flexible dates with two destinations"


def test_a_real_airport_code_marked_ambiguous_is_taken_as_the_airport():
    update = ExtractionResult(origin_ambiguous="SFO", destinations_ambiguous=["HNL", "Tokyo"])
    draft = merge(DraftFields(), update)
    assert draft.origin == "SFO" and draft.origin_ambiguous is None
    assert draft.destinations == ["HNL"] and draft.destinations_ambiguous == ["Tokyo"]


def test_hawaiian_islands_named_as_places_resolve_to_their_airports():
    from services.planner.app.intake import unstated_metro_airports

    update = unstated_metro_airports(ExtractionResult(destinations_ambiguous=["Honolulu", "Maui", "Kona"]),
                                     "From PDX, compare Honolulu, Maui, and Kona", DraftFields())
    draft = merge(DraftFields(), update)
    assert sorted(draft.destinations) == ["HNL", "KOA", "OGG"] and draft.destinations_ambiguous == []


def test_an_answer_settles_its_question_and_an_airport_can_be_named_by_its_name():
    from services.planner.app.intake import settle_places

    assert settle_places(DraftFields(destinations=["HND"], destinations_ambiguous=["Japan"])).destinations_ambiguous == []
    assert settle_places(DraftFields(destinations_ambiguous=["Kansai"])).destinations == ["KIX"]
    assert settle_places(DraftFields(destinations=["HND"], destinations_ambiguous=["Osaka"])).destinations_ambiguous == ["Osaka"]
    assert settle_places(DraftFields(destinations_ambiguous=["New York"])).destinations == []  # a city area stays a question


def test_a_dollar_sign_in_the_message_settles_the_budget_currency():
    current = DraftFields(budgets=["4000"], budget_currency="EUR")
    assert merge(current, ExtractionResult(budgets=["4400"], budget_currency="EUR"), "About $4,400 then").budget_currency is None
    assert merge(current, ExtractionResult(budgets=["5000"], budget_currency="CAD"), "5000 C$").budget_currency == "CAD"

"""Ambiguous places, lists, and lengths settle in code against the message, and never dead-end.

Regression tests for two failure patterns that ended at the round limit: a state named as the
destination, with the island question repeated after every answer, and "6 days between two dates"
read as six nights. The phrasings here are synthetic.
"""
from datetime import date

import pytest

from services.common.contracts import DraftFields
from services.planner.app.airport_catalog import region_airports, region_of, regions_named
from services.planner.app.clarify import mentions_place, reply_violations
from services.planner.app.intake import (
    ExtractionResult, Issue, find_issues, listed_airports, listed_group, post_extraction,
)

TODAY = date(2026, 11, 1)
TRIP = dict(outbound_date="2026-12-24", return_date="2026-12-28", adults=2, rooms=1, budgets=["3000"])


def codes(draft: DraftFields) -> list[str]:
    return [issue.code for issue in find_issues(draft, TODAY)]


def questions(draft: DraftFields) -> list[str]:
    return [issue.question for issue in find_issues(draft, TODAY)]


# --- D1: a state or island group is settled by an airport inside it ---

def test_the_catalog_carries_the_region_of_each_airport():
    assert region_of("HNL") == "US-HI" and region_of("OGG") == "US-HI" and region_of("MCO") == "US-FL"
    assert region_of("ZZZ") is None
    assert set(region_airports("US-HI")) == {"HNL", "OGG", "KOA", "LIH"}
    assert regions_named("SFO to Hawaii over Christmas") == ["US-HI"]
    # Only full names: "Kansas City" and "Virginia Beach" are cities, "Georgia" stays a country, "CA" is nothing.
    assert regions_named("SFO to Kansas City, then Virginia Beach, Georgia, or CA") == []


@pytest.mark.parametrize("update", [
    ExtractionResult(origin="SFO", destinations_ambiguous=["Hawaii"], **TRIP),
    ExtractionResult(origin="SFO", destinations=["HNL"], **TRIP),  # a guessed island
    ExtractionResult(origin="SFO", destinations=["HNL", "OGG"], **TRIP),  # several guessed islands
])
def test_hawaii_asks_which_island_with_the_airports_as_choices(update):
    draft = post_extraction(DraftFields(), update, "SFO to Hawaii, December 24 to 28 2026, two adults, one room, $3,000", TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Hawaii"]
    assert codes(draft) == ["destination_ambiguous"]
    question = questions(draft)[0]
    assert "islands" in question and all(code in question for code in ("HNL", "OGG", "KOA", "ITO", "LIH"))
    assert "Oahu" in question and "Maui" in question and "Big Island" in question and "Kauai" in question


HAWAII = DraftFields(origin="SFO", destinations_ambiguous=["Hawaii"], outbound_date=date(2026, 12, 24),
                     return_date=date(2026, 12, 28), adults=2, rooms=1, budgets=["3000"])


@pytest.mark.parametrize("answer,update,expected", [
    ("Honolulu", ExtractionResult(destinations=["HNL"], destinations_ambiguous=["Hawaii"]), "HNL"),
    ("Oahu", ExtractionResult(destinations=["HNL"], destinations_ambiguous=["Hawaii"]), "HNL"),
    ("Oahu", ExtractionResult(destinations_ambiguous=["Hawaii", "Oahu"]), "HNL"),
    ("Oahu please", ExtractionResult(), "HNL"),
    ("HNL", ExtractionResult(destinations=["HNL"], destinations_ambiguous=["Hawaii"]), "HNL"),
    ("Maui", ExtractionResult(destinations_ambiguous=["Hawaii", "Maui"]), "OGG"),
    ("Maui", ExtractionResult(destinations=["OGG"]), "OGG"),
    ("Kona", ExtractionResult(destinations=["KOA"], destinations_ambiguous=["Hawaii"]), "KOA"),
    ("Molokai", ExtractionResult(destinations_ambiguous=["Hawaii", "Molokai"]), "MKK"),
    ("Lanai", ExtractionResult(destinations_ambiguous=["Lanai"]), "LNY"),
])
def test_an_island_or_airport_answer_settles_hawaii_even_when_the_model_echoes_it(answer, update, expected):
    draft = post_extraction(HAWAII, update, answer, TODAY)
    assert draft.destinations == [expected] and draft.destinations_ambiguous == []
    assert codes(draft) == []


def test_the_big_island_asks_kona_or_hilo_and_an_answer_settles_both_places():
    draft = post_extraction(HAWAII, ExtractionResult(destinations=["KOA"], destinations_ambiguous=["Hawaii"]),
                            "the Big Island", TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["the Big Island"]
    assert codes(draft) == ["destination_ambiguous"] and "Kona (KOA) or Hilo (ITO)" in questions(draft)[0]
    settled = post_extraction(draft, ExtractionResult(destinations=["ITO"], destinations_ambiguous=["Big Island"]),
                              "Hilo", TODAY)
    assert settled.destinations == ["ITO"] and settled.destinations_ambiguous == [] and codes(settled) == []


def test_an_echoed_region_is_not_a_second_destination_for_flexible_dates():
    first = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="Bay Area", destinations_ambiguous=["Hawaii"],
                                                            window_start="2026-12-24", window_end="2026-12-29", adults=2),
                            "Bay Area to Hawaii sometime between December 24 and 29 2026, two adults", TODAY)
    assert first.origin == "SFO" and first.airport_groups == {"SFO": ["SFO", "SJC"]}
    second = post_extraction(first, ExtractionResult(origin="SFO", destinations=["HNL"], destinations_ambiguous=["Hawaii"]),
                             "Oahu", TODAY)
    assert second.destinations == ["HNL"] and second.destinations_ambiguous == []
    assert "flexible_dates_two_destinations" not in codes(second) and "destination_ambiguous" not in codes(second)


def test_florida_asks_among_its_major_airports_and_orlando_settles_it():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="BOS", destinations=["MIA"]), "Boston to Florida", TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Florida"]
    question = questions(draft)[0]
    assert question.startswith("Florida has several airports") and "Orlando (MCO)" in question and "Miami (MIA)" in question
    for update in (ExtractionResult(destinations=["MCO"], destinations_ambiguous=["Florida"]), ExtractionResult()):
        settled = post_extraction(draft, update, "Orlando", TODAY)
        assert settled.destinations == ["MCO"] and settled.destinations_ambiguous == []


def test_a_named_city_in_the_region_keeps_its_airport_and_a_region_origin_asks():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["HNL"]), "SFO to Honolulu, Hawaii", TODAY)
    assert draft.destinations == ["HNL"] and draft.destinations_ambiguous == []
    origin = post_extraction(DraftFields(), ExtractionResult(origin="HNL", destinations=["SFO"]), "Hawaii to SFO", TODAY)
    assert origin.origin is None and origin.origin_ambiguous == "Hawaii"
    assert "are you leaving from" in questions(origin)[0] and "HNL" in questions(origin)[0]


# --- D2: a list of one curated group's airports is that group ---

@pytest.mark.parametrize("text,group", [
    ("SFO/SJC", "Bay Area"), ("SFO or SJC", "Bay Area"), ("San Francisco or San Jose", "Bay Area"),
    ("JFK/EWR", "New York"), ("Kennedy or Newark", "New York"), ("LAX/BUR/SNA", "Los Angeles"),
    ("SFO/LAX", None), ("SFO or OAK", None), ("Hawaii", None),
])
def test_listed_airports_form_a_group_only_within_one_curated_place(text, group):
    assert listed_group(text) == group


@pytest.mark.parametrize("update,message", [
    (ExtractionResult(origin_ambiguous="SFO/SJC", destinations=["HNL"]), "SFO/SJC to Honolulu"),
    (ExtractionResult(origin_ambiguous="SFO or SJC", destinations=["HNL"]), "SFO or SJC to Honolulu"),
    (ExtractionResult(origin="SFO", destinations=["HNL"]), "SFO or SJC to Honolulu"),  # the model picked one
    (ExtractionResult(origin="SFO/SJC", destinations=["HNL"]), "SFO/SJC to Honolulu"),
])
def test_a_bay_area_code_list_becomes_the_bay_area_group(update, message):
    draft = post_extraction(DraftFields(), update, message, TODAY)
    assert draft.origin == "SFO" and draft.origin_ambiguous is None
    assert draft.airport_groups == {"SFO": ["SFO", "SJC"]}
    assert "origin_ambiguous" not in codes(draft) and "unsupported_several_origins" not in codes(draft)


@pytest.mark.parametrize("phrase", ["SFO or SJC", "from SFO or SJC", "either SFO/SJC", "flying from SFO or SJC"])
def test_a_several_origins_flag_on_a_same_group_list_is_dropped(phrase):
    from services.planner.app.unsupported import ExtractedUnsupportedItem
    item = ExtractedUnsupportedItem(kind="several_origins", strength="unclear", phrase=phrase)
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["HNL"], unsupported_items=[item]),
                            f"Two of us {phrase} to Honolulu", TODAY)
    assert draft.unsupported_items == [] and draft.airport_groups == {"SFO": ["SFO", "SJC"]}
    # A list across groups is the code's own choice question, not a second several-origins question.
    asked = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="SFO or OAK", destinations=["HNL"], unsupported_items=[
        ExtractedUnsupportedItem(kind="several_origins", strength="unclear", phrase="from SFO or OAK")]),
        "Two of us from SFO or OAK to Honolulu", TODAY)
    assert asked.unsupported_items == [] and asked.origin_ambiguous == "SFO or OAK"
    two_cities = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["HNL"], unsupported_items=[
        ExtractedUnsupportedItem(kind="several_origins", strength="unclear", phrase="from Seattle or Denver")]),
        "Two of us from Seattle or Denver to Honolulu", TODAY)
    assert [item.kind for item in two_cities.unsupported_items] == ["several_origins"]


def test_a_new_york_list_narrows_the_group_and_a_destination_list_too():
    draft = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="JFK/EWR", destinations=["SEA"]), "JFK/EWR to Seattle", TODAY)
    assert draft.origin == "JFK" and draft.airport_groups == {"JFK": ["JFK", "EWR"]}
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SEA", destinations=["LAX", "BUR", "SNA"]), "SEA to LAX/BUR/SNA", TODAY)
    assert draft.destinations == ["LAX"] and draft.airport_groups == {"LAX": ["LAX", "BUR", "SNA"]}
    assert "too_many_destinations" not in codes(draft)


def test_a_list_across_groups_still_asks_with_the_codes_as_choices():
    draft = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="SFO/LAX", destinations=["SEA"]), "SFO/LAX to Seattle", TODAY)
    assert draft.origin is None and draft.origin_ambiguous == "SFO/LAX"
    assert "origin_ambiguous" in codes(draft) and "SFO or LAX" in questions(draft)[0]
    assert listed_airports("SFO/LAX") == ["SFO", "LAX"]


# --- D3: days are not nights ---

WINDOW = dict(origin="SFO", destinations=["HNL"], adults=2, rooms=1, cost_discovery=True)


@pytest.mark.parametrize("message,update,expected", [
    ("SFO to Honolulu between December 24 and 29 2026, 6 days", dict(window_start="2026-12-24", window_end="2026-12-29", nights=6),
     dict(flexible_dates=False, outbound_date=date(2026, 12, 24), return_date=date(2026, 12, 29), nights=None)),
    ("SFO to Honolulu between December 24 and 29 2026, 6 days", dict(window_start="2026-12-24", window_end="2026-12-29"),
     dict(flexible_dates=False, outbound_date=date(2026, 12, 24), return_date=date(2026, 12, 29), nights=None)),
    ("a 6-day trip to Honolulu sometime in March 2027", dict(window_start="2027-03-01", window_end="2027-03-31", nights=6),
     dict(flexible_dates=True, nights=5)),
    ("6 nights between December 24 and 29 2026", dict(window_start="2026-12-24", window_end="2026-12-29", nights=6),
     dict(flexible_dates=True, nights=6)),
    ("5 days 4 nights in March 2027", dict(window_start="2027-03-01", window_end="2027-03-31", nights=5),
     dict(flexible_dates=True, nights=4)),
    ("a week in March 2027", dict(window_start="2027-03-01", window_end="2027-03-31"), dict(flexible_dates=True, nights=7)),
    ("two weeks in March 2027", dict(window_start="2027-03-01", window_end="2027-03-31"), dict(flexible_dates=True, nights=14)),
])
def test_days_weeks_and_nights_read_as_the_traveler_means_them(message, update, expected):
    draft = post_extraction(DraftFields(), ExtractionResult(**WINDOW, **update), message, TODAY)
    for field, value in expected.items():
        assert getattr(draft, field) == value, field
    if expected["flexible_dates"] is False:
        assert "nights_invalid" not in codes(draft) and "nights_missing" not in codes(draft)


def test_six_days_answered_on_an_open_window_fixes_the_dates_and_six_nights_does_not():
    window = post_extraction(DraftFields(), ExtractionResult(**WINDOW, window_start="2026-12-24", window_end="2026-12-29"),
                             "between December 24 and 29 2026", TODAY)
    assert codes(window) == ["nights_missing"]
    fixed = post_extraction(window, ExtractionResult(nights=6), "6 days", TODAY)
    assert not fixed.flexible_dates and (fixed.outbound_date, fixed.return_date) == (date(2026, 12, 24), date(2026, 12, 29))
    assert codes(fixed) == []
    nights = post_extraction(window, ExtractionResult(nights=6), "6 nights", TODAY)
    assert nights.flexible_dates and nights.nights == 6 and codes(nights) == ["nights_invalid"]
    shorter = post_extraction(window, ExtractionResult(nights=4), "4 days", TODAY)
    assert shorter.flexible_dates and shorter.nights == 3 and codes(shorter) == []


def test_a_departure_in_six_days_is_not_a_trip_length():
    current = DraftFields(**{k: v for k, v in WINDOW.items()}, outbound_date=date(2027, 3, 1), return_date=date(2027, 3, 31),
                          flexible_dates=True, nights=3)
    draft = post_extraction(current, ExtractionResult(), "we leave in 6 days", TODAY)
    assert draft.nights == 3 and draft.flexible_dates


# --- D5: a reply that names the place passes, whatever the punctuation ---

def test_a_reply_passes_when_it_names_each_listed_code_or_the_main_name():
    assert mentions_place("Which airport are you leaving from, SFO or SJC?", "SFO/SJC")
    assert not mentions_place("Which airport are you leaving from, SFO?", "SFO/SJC")
    assert mentions_place("Which Hawaiian island would you like?", "Hawaii")
    assert mentions_place("Kona or Hilo on the Big Island?", "the Big Island")
    assert mentions_place("Which airport near Florence?", "Florence, Italy")
    draft = DraftFields(origin_ambiguous="SFO/SJC", destinations=["HNL"])
    issues = [Issue("origin_ambiguous", "route", "Which one?")]
    assert reply_violations("Which airport are you leaving from, SFO or SJC?", draft, issues) == []
    assert reply_violations("Which airport are you leaving from?", draft, issues) == ["does not ask about SFO/SJC"]

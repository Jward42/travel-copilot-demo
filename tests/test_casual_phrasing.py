"""Casual phrasings travelers actually type, settled in code against the message.

Found by running the casual probe set (`scripts.probe_intake --set casual`) with the real model:
a bare airport-name answer to a multi-airport-city question was filed as the origin or dropped,
"the first one" was not taken, a city answering "Europe" was lost, "dec 12 to 16" stayed a range,
"this weekend" and "Christmas week" were guessed, and "early March" meant the whole month.
"""
from datetime import date

import pytest

from services.common.contracts import DraftFields
from services.planner.app.casual_dates import (
    fixed_span_dates, holiday_window, month_part_window, states_fixed_span, this_weekend,
)
from services.planner.app.intake import ExtractionResult, find_issues, post_extraction

TODAY = date(2026, 11, 1)  # a Sunday


def codes(draft: DraftFields) -> list[str]:
    return [issue.code for issue in find_issues(draft, TODAY)]


TOKYO = DraftFields(origin="SFO", destinations_ambiguous=["Tokyo"], outbound_date=date(2027, 5, 14),
                    return_date=date(2027, 5, 24), adults=2, rooms=1, budgets=["5000"])


@pytest.mark.parametrize("answer,update", [
    ("haneda is fine", ExtractionResult(origin="HND")),  # filed as the origin
    ("haneda is fine", ExtractionResult()),  # dropped
    ("Haneda", ExtractionResult(destinations_ambiguous=["Tokyo"])),  # echoed question
    ("HND please", ExtractionResult(destinations=["HND"], destinations_ambiguous=["Tokyo"])),
])
def test_an_airport_name_answers_the_city_question_whatever_the_model_returned(answer, update):
    draft = post_extraction(TOKYO, update, answer, TODAY)
    assert draft.origin == "SFO" and draft.destinations == ["HND"] and draft.destinations_ambiguous == []
    assert codes(draft) == []


def test_ohare_and_heathrow_answers_keep_the_origin_and_take_the_other_facts():
    chicago = DraftFields(origin="SFO", destinations_ambiguous=["Chicago"], outbound_date=date(2026, 11, 10),
                          return_date=date(2026, 11, 12), adults=1, budgets=["1200"])
    draft = post_extraction(chicago, ExtractionResult(origin="ORD", destinations=["ORD"]), "o'hare", TODAY)
    assert draft.origin == "SFO" and draft.destinations == ["ORD"] and codes(draft) == ["rooms_missing"]
    london = DraftFields(origin="SFO", destinations_ambiguous=["London"], outbound_date=date(2027, 5, 1),
                         return_date=date(2027, 5, 31), flexible_dates=True, nights=10, adults=2, budgets=["4000"])
    draft = post_extraction(london, ExtractionResult(outbound_date="2027-05-02", return_date="2027-05-12", rooms=1),
                            "heathrow, may 2 to 12, one room", TODAY)
    assert draft.destinations == ["LHR"] and draft.destinations_ambiguous == []
    assert (draft.outbound_date, draft.return_date, draft.flexible_dates, draft.rooms) == (date(2027, 5, 2), date(2027, 5, 12), False, 1)
    assert codes(draft) == []


def test_a_pending_origin_city_is_answered_by_its_airport_name():
    pending = DraftFields(origin_ambiguous="Tokyo", destinations=["SFO"], adults=2)
    draft = post_extraction(pending, ExtractionResult(destinations=["HND"]), "from haneda", TODAY)
    assert draft.origin == "HND" and draft.origin_ambiguous is None and draft.destinations == ["SFO"]


OAK = DraftFields(origin_ambiguous="SFO or OAK", destinations=["SEA"], outbound_date=date(2027, 5, 14),
                  return_date=date(2027, 5, 17), adults=2, rooms=1, budgets=["1100"])


@pytest.mark.parametrize("answer,expected", [
    ("the first one", "SFO"), ("first", "SFO"), ("the second", "OAK"), ("the latter", "OAK"),
    ("either is fine", "SFO"), ("doesn't matter", "SFO"), ("whichever", "SFO"), ("up to you", "SFO"), ("OAK", "OAK"),
])
def test_a_choice_question_is_answered_by_position_or_indifference(answer, expected):
    draft = post_extraction(OAK, ExtractionResult(), answer, TODAY)
    assert draft.origin == expected and draft.origin_ambiguous is None and codes(draft) == []


def test_an_unrelated_reply_leaves_the_choice_question_open():
    draft = post_extraction(OAK, ExtractionResult(rooms=1), "one room is right", TODAY)
    assert draft.origin is None and draft.origin_ambiguous == "SFO or OAK" and "origin_ambiguous" in codes(draft)


EUROPE = DraftFields(origin="SFO", destinations_ambiguous=["Europe"], outbound_date=date(2027, 9, 1),
                     return_date=date(2027, 9, 30), flexible_dates=True, nights=9, adults=2, rooms=1, budgets=["5000"])


@pytest.mark.parametrize("update", [
    ExtractionResult(destinations=["LIS"], destinations_ambiguous=["Europe"]),
    ExtractionResult(destinations_ambiguous=["Europe", "Lisbon"]),
    ExtractionResult(),
])
def test_a_city_answers_a_vague_region_question(update):
    draft = post_extraction(EUROPE, update, "lisbon", TODAY)
    assert draft.destinations == ["LIS"] and draft.destinations_ambiguous == [] and codes(draft) == []


def test_a_vague_place_asks_for_a_city_and_a_single_airport_place_resolves():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations_ambiguous=["Europe"]), "sfo to europe", TODAY)
    assert draft.destinations_ambiguous == ["Europe"]
    assert "Which city or airport should I use for Europe?" in [issue.question for issue in find_issues(draft, TODAY)][0]
    bali = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations_ambiguous=["Bali"]), "sfo to bali", TODAY)
    assert bali.destinations == ["DPS"] and bali.destinations_ambiguous == []
    washington = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations_ambiguous=["Washington"]), "sfo to washington", TODAY)
    assert washington.destinations == [] and washington.destinations_ambiguous == ["Washington"]


def test_two_dates_joined_by_to_are_fixed_even_when_the_model_answers_with_a_range():
    window = DraftFields(origin="SJC", destinations=["DEN"], outbound_date=date(2026, 12, 11), return_date=date(2026, 12, 20),
                         flexible_dates=True, adults=3, rooms=1, budgets=["2000"])
    draft = post_extraction(window, ExtractionResult(window_start="2026-12-12", window_end="2026-12-16"), "dec 12 to 16", TODAY)
    assert (draft.outbound_date, draft.return_date, draft.flexible_dates) == (date(2026, 12, 12), date(2026, 12, 16), False)
    assert codes(draft) == []
    assert states_fixed_span("dec 12 to 16") and states_fixed_span("May 14 - 17 2027") and states_fixed_span("12/5 thru 12/9")
    assert not states_fixed_span("between dec 12 and 16") and not states_fixed_span("sometime dec 12 to 16")


def test_this_weekend_is_the_coming_friday_to_sunday():
    assert this_weekend("vegas this weekend", TODAY) == (date(2026, 11, 6), date(2026, 11, 8))
    assert this_weekend("vegas this weekend", date(2026, 11, 6)) == (date(2026, 11, 6), date(2026, 11, 8))
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["LAS"], window_start="2026-11-07",
                                                            window_end="2026-11-08", adults=2),
                            "wanna go to vegas this weekend, 2 of us, from sfo", TODAY)
    assert (draft.outbound_date, draft.return_date, draft.flexible_dates) == (date(2026, 11, 6), date(2026, 11, 8), False)
    assert "nights_missing" not in codes(draft) and "nights_invalid" not in codes(draft)


def test_holiday_phrases_become_small_ranges_not_guessed_dates():
    assert holiday_window("xmas week", TODAY) == (date(2026, 12, 20), date(2026, 12, 28))
    assert holiday_window("for new years", TODAY) == (date(2026, 12, 29), date(2027, 1, 3))
    assert holiday_window("thanksgiving weekend", TODAY) == (date(2026, 11, 25), date(2026, 11, 29))
    assert holiday_window("over christmas", date(2026, 12, 29)) == (date(2027, 12, 20), date(2027, 12, 28))
    guessed = post_extraction(DraftFields(), ExtractionResult(origin="BOS", destinations=["MIA"], outbound_date="2026-12-21",
                                                              return_date="2026-12-28", adults=2, children=2, rooms=1, budgets=["3000"]),
                              "boston -> miami xmas week, family of 4 (2 kids), 1 room, 3k-ish", TODAY)
    assert (guessed.outbound_date, guessed.return_date, guessed.flexible_dates) == (date(2026, 12, 20), date(2026, 12, 28), True)
    assert codes(guessed) == ["nights_missing"]
    explicit = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2026-12-23",
                                                               return_date="2026-12-27"), "sfo to seattle dec 23 to 27 for christmas", TODAY)
    assert (explicit.outbound_date, explicit.return_date, explicit.flexible_dates) == (date(2026, 12, 23), date(2026, 12, 27), False)


def test_a_part_of_a_month_narrows_the_range():
    assert month_part_window("early march", TODAY) == (date(2027, 3, 1), date(2027, 3, 10))
    assert month_part_window("mid december", TODAY) == (date(2026, 12, 11), date(2026, 12, 20))
    assert month_part_window("the end of december", TODAY) == (date(2026, 12, 21), date(2026, 12, 31))
    assert month_part_window("first week of january", TODAY) == (date(2027, 1, 1), date(2027, 1, 7))
    assert month_part_window("second half of May 2028", TODAY) == (date(2028, 5, 16), date(2028, 5, 31))
    draft = post_extraction(DraftFields(), ExtractionResult(origin="OAK", destinations=["SAN"], window_start="2027-01-01",
                                                            window_end="2027-01-31", nights=4, adults=2, rooms=1, budgets=["1800"]),
                            "looking at san diego early jan, 4 nights, from oakland, 2 adults, 1 room, 1800", TODAY)
    assert (draft.outbound_date, draft.return_date, draft.nights, draft.flexible_dates) == (date(2027, 1, 1), date(2027, 1, 10), 4, True)
    assert codes(draft) == []


# --- second batch: Chinese place names, neighborhoods, "end of the month", an extra guessed airport ---

def test_chinese_place_names_follow_the_english_rules():
    from services.planner.app.place_aliases import english_place, with_english_places
    assert english_place("夏威夷") == "Hawaii" and english_place("Hawaii") == "Hawaii" and english_place("湾区") == "Bay Area"
    assert with_english_places("从湾区去纽约，12月初").endswith("; Bay Area; New York; early December")
    assert with_english_places("三晚，一个星期左右，5天").endswith("; 3 nights; 1 weeks; 5 days")
    early = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["JFK"], window_start="2026-12-01",
                                                            window_end="2026-12-31", adults=2), "从SFO去纽约，12月初，两个人，三晚", TODAY)
    assert (early.outbound_date, early.return_date, early.nights) == (date(2026, 12, 1), date(2026, 12, 10), 3)
    first = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["HNL"], destinations_ambiguous=["夏威夷"],
                                                            outbound_date="2026-12-24", return_date="2026-12-28", adults=2, rooms=1, budgets=["3000"]),
                            "两个人从旧金山去夏威夷，12月24到28号，一间房，预算3000美元", TODAY)
    assert first.destinations == [] and first.destinations_ambiguous == ["Hawaii"] and codes(first) == ["destination_ambiguous"]
    for update in (ExtractionResult(destinations=["HNL"], destinations_ambiguous=["夏威夷"]), ExtractionResult()):
        answered = post_extraction(first, update, "檀香山", TODAY)
        assert answered.destinations == ["HNL"] and answered.destinations_ambiguous == [] and codes(answered) == []
    groups = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="湾区", destinations_ambiguous=["纽约"], adults=2),
                             "从湾区去纽约，两个人", TODAY)
    assert groups.origin == "SFO" and groups.destinations == ["JFK"] and set(groups.airport_groups) == {"SFO", "JFK"}


@pytest.mark.parametrize("place,message,expected,group", [
    ("the vegas strip", "sfo to the vegas strip", "LAS", False), ("downtown seattle", "sfo to downtown seattle", "SEA", False),
    ("downtown phoenix", "sfo to downtown phoenix", "PHX", False), ("Waikiki", "sfo to waikiki", "HNL", False),
    ("Brooklyn", "sfo to brooklyn", "JFK", True), ("Hollywood", "sfo to hollywood", "LAX", True),
])
def test_a_neighborhood_or_landmark_names_its_city_airport(place, message, expected, group):
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations_ambiguous=[place]), message, TODAY)
    assert draft.destinations == [expected] and draft.destinations_ambiguous == []
    assert (expected in draft.airport_groups) == group


def test_san_jose_as_an_origin_is_sjc():
    draft = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="San Jose", destinations=["SEA"]),
                            "we live in san jose, want to go to seattle", TODAY)
    assert draft.origin == "SJC" and draft.origin_ambiguous is None


def test_the_end_of_the_month_is_this_months_last_ten_days_or_next_months():
    assert month_part_window("at the end of the month", TODAY) == (date(2026, 11, 21), date(2026, 11, 30))
    assert month_part_window("end of the month", date(2026, 12, 1)) == (date(2026, 12, 21), date(2026, 12, 31))
    assert month_part_window("end of the month", date(2026, 11, 30)) == (date(2026, 11, 21), date(2026, 11, 30))
    assert month_part_window("beginning of the month", date(2026, 11, 20)) == (date(2026, 12, 1), date(2026, 12, 10))
    draft = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["SEA"], window_start="2026-11-29", window_end="2026-11-30",
                                                            nights=3, adults=2, rooms=1, budgets=["1100"]),
                            "sfo to seattle at the end of the month for 3 nights, 2 adults, 1 room, 1100", TODAY)
    assert (draft.outbound_date, draft.return_date, draft.nights) == (date(2026, 11, 21), date(2026, 11, 30), 3) and codes(draft) == []


def test_an_unnamed_extra_airport_beside_a_curated_destination_is_dropped():
    draft = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="Bay Area", destinations=["SNA", "LAX", "ONT"],
                                                            destinations_ambiguous=["Irvine"], outbound_date="2027-05-14",
                                                            return_date="2027-05-17", adults=2, rooms=1, budgets=["1100"]),
                            "From the Bay Area to Irvine, May 14 to 17 2027, two adults, one room, budget $1,100", TODAY)
    assert draft.destinations == ["SNA"] and draft.airport_groups["SNA"] == ["SNA", "LGB", "LAX", "BUR"] and codes(draft) == []
    kept = post_extraction(DraftFields(), ExtractionResult(origin="SFO", destinations=["SNA", "SAN"], destinations_ambiguous=["Irvine"]),
                           "SFO to Irvine or San Diego", TODAY)
    assert sorted(kept.destinations) == ["SAN", "SNA"]


def test_washington_dc_keeps_its_airport_question_and_atlanta_stays_the_origin():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="ATL", destinations_ambiguous=["Washington DC"], outbound_date="2027-01-08",
                                                            return_date="2027-01-11", adults=2, rooms=1, budgets=["1800"]),
                            "Fly from Atlanta to Washington DC Jan 8-11, 2 adults, 1 room, $1,800.", TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["Washington DC"] and codes(draft) == ["destination_ambiguous"]


def test_a_several_origins_flag_on_a_cross_group_list_defers_to_the_choice_question():
    from services.planner.app.unsupported import ExtractedUnsupportedItem
    item = ExtractedUnsupportedItem(kind="several_origins", strength="required", phrase="SFO or OAK")
    draft = post_extraction(DraftFields(), ExtractionResult(origin_ambiguous="SFO or OAK", destinations=["SEA"], unsupported_items=[item]),
                            "SFO or OAK to seattle, may 14 to 17 2027, 2 adults, 1 room, 1100", TODAY)
    assert draft.unsupported_items == [] and draft.origin_ambiguous == "SFO or OAK"
    chosen = post_extraction(draft, ExtractionResult(), "the first one", TODAY)
    assert chosen.origin == "SFO" and chosen.unsupported_items == []


def test_a_month_name_span_is_parsed_when_the_model_returns_no_dates():
    assert fixed_span_dates("dec 12 to 16", TODAY) == (date(2026, 12, 12), date(2026, 12, 16))
    assert fixed_span_dates("Jan 3rd through Feb 1", TODAY) == (date(2027, 1, 3), date(2027, 2, 1))
    assert fixed_span_dates("May 14 - 17 2027", TODAY) == (date(2027, 5, 14), date(2027, 5, 17))
    assert fixed_span_dates("sometime dec 12 to 16", TODAY) is None and fixed_span_dates("dec 16 to 12", TODAY) is None
    window = DraftFields(origin="SJC", destinations=["DEN"], outbound_date=date(2026, 12, 11), return_date=date(2026, 12, 20),
                         flexible_dates=True, adults=3, rooms=1, budgets=["2000"])
    draft = post_extraction(window, ExtractionResult(), "dec 12 to 16", TODAY)
    assert (draft.outbound_date, draft.return_date, draft.flexible_dates) == (date(2026, 12, 12), date(2026, 12, 16), False)
    assert codes(draft) == []


JAPAN = DraftFields(origin="ORD", destinations_ambiguous=["Japan"], outbound_date=date(2027, 4, 1), return_date=date(2027, 4, 30),
                    flexible_dates=True, nights=14, adults=2, rooms=1, budgets=["8000"])


@pytest.mark.parametrize("update", [
    ExtractionResult(origin="HND"),  # the answer filed as the origin
    ExtractionResult(origin_ambiguous="Tokyo", destinations=["HND"]),  # the city filed as an ambiguous origin
    ExtractionResult(origin="HND", destinations=["HND"]),
    ExtractionResult(destinations=["HND"], destinations_ambiguous=["Japan"]),
])
def test_an_answer_to_the_destination_question_never_moves_the_settled_origin(update):
    draft = post_extraction(JAPAN, update, "Tokyo Haneda", TODAY)
    assert draft.origin == "ORD" and draft.origin_ambiguous is None
    assert draft.destinations == ["HND"] and draft.destinations_ambiguous == [] and codes(draft) == []


def test_a_reply_that_says_from_does_change_the_origin():
    draft = post_extraction(JAPAN, ExtractionResult(origin="YVR"), "from Vancouver instead", TODAY)
    assert draft.origin == "YVR" and draft.destinations_ambiguous == ["Japan"]

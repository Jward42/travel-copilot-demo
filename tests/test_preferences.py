"""Stated priorities rank options from the first plan; interests reach destination ideas."""
from datetime import date

from services.common.contracts import DraftFields
from services.planner.app.intake import (
    ExtractionResult, clean_interests, confirmation_notes, merge, preference_order, to_trip_draft,
)
from tests.test_nearby_airports import irvine_plan


def test_a_stated_priority_goes_first_and_the_rest_keep_the_default_order():
    assert preference_order(None) == ["nonstop_flights", "higher_hotel_guest_rating", "lower_total_price",
                                      "stable_option_id"]
    assert preference_order("lower_total_price") == ["lower_total_price", "nonstop_flights",
                                                     "higher_hotel_guest_rating", "stable_option_id"]


def test_the_draft_keeps_a_stated_priority_and_short_clean_interests():
    draft = merge(DraftFields(), ExtractionResult(top_priority="lower_total_price", interests=[
        "Hiking", "food", "<b>no beaches</b>", "hiking", "museums", "jazz", "wine"]))
    assert draft.top_priority == "lower_total_price"
    assert draft.interests == ["hiking", "food", "no beaches", "museums", "jazz"]  # deduplicated, at most five
    assert merge(draft, ExtractionResult(rooms=1)).top_priority == "lower_total_price"  # later turns keep it
    assert clean_interests(["x" * 80]) == ["x" * 30]


def test_the_confirmed_trip_and_its_notes_carry_the_stated_order():
    draft = DraftFields(origin="SFO", destinations=["SEA"], outbound_date=date(2027, 5, 14),
                        return_date=date(2027, 5, 17), adults=2, rooms=1, cost_discovery=True,
                        top_priority="higher_hotel_guest_rating")
    assert to_trip_draft(draft).preference_order[0] == "higher_hotel_guest_rating"
    assert any(note.startswith("Preference order (as you said): a better-rated hotel")
               for note in confirmation_notes(draft))
    assert any("(default): nonstop flights" in note for note in confirmation_notes(DraftFields()))


def test_the_same_recorded_prices_give_a_different_pick_when_only_the_priority_changes():
    default = irvine_plan(("1100.00",)).alternatives[0].budget_results[0].selection
    cheapest = irvine_plan(("1100.00",), preference_order("lower_total_price")).alternatives[0].budget_results[0].selection
    assert (default.lodging.label, str(default.total.amount)) == ("Emberly Inn Irvine Airport", "1064.00")
    assert (cheapest.lodging.label, str(cheapest.total.amount)) == (
        "Wrenfield Inn & Suites Irvine", "878.00")

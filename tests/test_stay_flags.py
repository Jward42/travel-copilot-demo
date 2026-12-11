"""Non-standard stays (hostel, motel, vacation rental, one-star) are flagged in code and must be named."""
from services.planner.app.domain import build_plan, evaluate_alternative, stay_flags
from services.planner.app.explain import check_explanation, template_explanation
from services.tools.app import serpapi
from tests.test_domain import envelope, flight, request, stay
from tests.test_serpapi import HOTELS, SCOPE


def named(name, property_type=None, hotel_class=None):
    return stay("H1", "720.00").model_copy(update={"name": name, "property_type": property_type,
                                                   "hotel_class": hotel_class})


def test_flags_come_from_name_type_and_stars_not_from_provider_type_alone():
    assert stay_flags(named("Green Tortoise Hostel Seattle", "hotel")) == ["HOSTEL"]  # SerpAPI said "hotel"
    assert stay_flags(named("Motel 6 Portland", None)) == ["MOTEL"]
    assert stay_flags(named("Boho Studio on 8th Ave", "vacation rental")) == ["VACATION_RENTAL"]
    assert stay_flags(named("Roadside Rooms", "hotel", 1)) == ["ONE_STAR"]


def test_standard_hotels_are_not_flagged():
    for name, stars in (("Holiday Inn Express Seattle", 2), ("The Westin Seattle", 4),
                        ("Courtyard by Marriott", 3), ("Mountain Inn", None)):
        assert stay_flags(named(name, "hotel", stars)) == []


def test_star_class_is_mapped_only_when_valid():
    response = {**HOTELS, "properties": [
        {**HOTELS["properties"][0], "extracted_hotel_class": 3},
        {**HOTELS["properties"][0], "name": "Bad Stars", "extracted_hotel_class": 9},
        {**HOTELS["properties"][0], "name": "Text Stars", "extracted_hotel_class": "five"},
    ]}
    options, _ = serpapi.map_hotels(response, SCOPE, "2026-10-12T00:00:00+00:00")
    assert [option.hotel_class for option in options] == [3, None, None]


def test_an_explanation_must_say_when_the_chosen_stay_is_a_hostel():
    trip = request()
    hostel = stay("H1", "720.00").model_copy(update={"name": "Harbor Hostel", "property_type": "hotel"})
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", envelope([flight("F1", "900.00")], [hostel]))], [])
    assert plan.alternatives[0].budget_results[0].selection.stay_flags == ["HOSTEL"]
    silent = "For SEA, F1 (USD 900.00) and Harbor Stay (USD 720.00) for USD 1,620.00, leaving USD 180.00."
    assert any("hostel" in item for item in check_explanation(silent, plan))
    named_only = "For SEA, F1 (USD 900.00) and Harbor Hostel (USD 720.00) for USD 1,620.00, leaving USD 180.00."
    assert any("hostel" in item for item in check_explanation(named_only, plan))  # the name alone is not enough
    assert check_explanation(template_explanation(plan), plan) == []
    assert "a hostel, not a standard hotel" in template_explanation(plan)


def test_internal_codes_are_never_shown_to_the_traveler():
    trip = request()
    hostel = stay("H1", "720.00").model_copy(update={"name": "Harbor Hostel", "property_type": "hotel"})
    plan = build_plan(trip, "t", "p", [evaluate_alternative(trip, "SEA", envelope([flight("F1", "900.00")], [hostel]))], [])
    coded = template_explanation(plan) + " That lodging is flagged HOSTEL."
    assert any("internal codes" in item and "HOSTEL" in item for item in check_explanation(coded, plan))
    assert check_explanation(template_explanation(plan), plan) == []  # "hostel" in plain words is fine


def test_a_hotel_listing_with_no_stars_and_no_rating_is_unrated():
    unrated = named("Kurt's Sweet Suite - 84 Walkscore", "hotel").model_copy(update={"guest_rating": None})
    assert stay_flags(unrated) == ["UNRATED"]
    assert stay_flags(named("Moore Hotel", "hotel")) == []  # a guest rating is enough evidence of a hotel

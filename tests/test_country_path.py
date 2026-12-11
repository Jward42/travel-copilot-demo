"""Country interpretation must not depend on a model fixing its previous answer."""
import asyncio
from datetime import date
import pytest
from services.common.contracts import DraftFields
from services.planner.app.intake import ExtractionResult, post_extraction
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall
from services.planner.app.airport_catalog import country_of

TODAY = date(2026, 10, 1)

@pytest.mark.parametrize("country,code", [
    ("Canada", "CAN"), ("France", "FRA"), ("Australia", "AUS"),
    ("India", "IND"), ("Peru", "PER"), ("Philippines", "PHL"),
    ("United States", "USA"), ("Canada", "FRA"), ("France", "HND"),
])
@pytest.mark.parametrize("origin", [False, True])
def test_country_overrides_valid_airport_code(country, code, origin):
    other, other_code = ("Toronto", "YYZ") if country_of(code) == "United States" else ("Boston", "BOS")
    fields = dict(origin=code, destinations=[other_code]) if origin else dict(origin=other_code, destinations=[code])
    message = f"{country} to {other}" if origin else f"{other} to {country}"
    draft = post_extraction(DraftFields(), ExtractionResult(**fields), message, TODAY)
    if origin:
        assert draft.origin is None and draft.origin_ambiguous == country
        assert draft.destinations == [other_code]
    else:
        assert draft.destinations == [] and draft.destinations_ambiguous == [country]
        assert draft.origin == other_code

@pytest.mark.parametrize("message", ["Boston to Frankfurt", "Canada to Frankfurt"])
def test_real_city_remains_airport(message):
    draft = post_extraction(DraftFields(), ExtractionResult(origin="BOS", destinations=["FRA"]), message, TODAY)
    assert draft.destinations == ["FRA"] and not draft.destinations_ambiguous

@pytest.mark.parametrize("country,city,code", [
    ("Italy", "Milan", None), ("Italy", "Rome", None), ("Japan", "Tokyo", None),
    ("Japan", "Tokyo Haneda", "HND"), ("Canada", "Toronto", "YYZ"),
    ("Japan", "Sapporo", "CTS"),
])
@pytest.mark.parametrize("reply_shape", ["empty", "country", "country_city", "guessed_airport"])
@pytest.mark.parametrize("origin", [False, True])
def test_scripted_country_answer(country, city, code, reply_shape, origin):
    async def run():
        calls = 0
        async def model(*, message, **_):
            nonlocal calls
            calls += 1
            if calls == 1:
                route = dict(origin_ambiguous=country, destinations=["BOS"]) if origin else dict(origin="BOS", destinations_ambiguous=[country])
                result = ExtractionResult(**route, outbound_date="2027-05-12", return_date="2027-05-16", adults=2, rooms=1, budgets=["1800"])
                return ExtractionCall(result=result, model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
            names = [] if reply_shape == "empty" else [country] if reply_shape == "country" else [country, city]
            guessed = {"Italy": "FCO", "Japan": "NRT", "Canada": "YVR"}[country]
            if origin:
                result = ExtractionResult(origin=guessed if reply_shape == "guessed_airport" else None,
                                        origin_ambiguous=country if names else None)
            else:
                result = ExtractionResult(destinations=[guessed] if reply_shape == "guessed_airport" else [], destinations_ambiguous=names)
            return ExtractionCall(result=result, model="stub", prompt_version="test", input_tokens=0, output_tokens=0, latency_ms=0)
        service = IntakeService(model)
        first = await service.start(f"{country} to Boston" if origin else f"Boston to {country}", today=TODAY)
        state = await service.reply(first.request_id, city, today=TODAY)
        if origin:
            assert state.draft.origin == code
            assert state.draft.origin_ambiguous == (None if code else city)
            assert state.draft.destinations == ["BOS"]
        else:
            assert state.draft.destinations == ([code] if code else [])
            assert state.draft.destinations_ambiguous == ([] if code else [city])
            assert state.draft.origin == "BOS"
        assert all(country not in question for question in state.questions)
        assert state.status == ("awaiting_confirmation" if code else "clarification_needed")
    asyncio.run(run())


def test_answer_preserves_other_destination_and_ignores_city_outside_country():
    current = DraftFields(origin="BOS", destinations=["SEA"], destinations_ambiguous=["Italy"])
    draft = post_extraction(current, ExtractionResult(destinations_ambiguous=["Italy", "Rome"]), "Rome", TODAY)
    assert draft.destinations == ["SEA"] and draft.destinations_ambiguous == ["Rome"]
    untouched = post_extraction(current, ExtractionResult(), "Tokyo", TODAY)
    assert untouched.destinations_ambiguous == ["Italy"]


@pytest.mark.parametrize("message,origin,destination", [
    ("Austin to Sydney, Australia", "AUS", "SYD"),
    ("Indianapolis to Delhi, India", "IND", "DEL"),
    ("From Mexico City to Seattle", "MEX", "SEA"),
    ("SFO to Hong Kong", "SFO", "HKG"),
    ("Boston to Luxembourg", "BOS", "LUX"),
    ("Honolulu to Guam", "HNL", "GUM"),
])
def test_stated_city_prevents_iso_country_collision(message, origin, destination):
    draft = post_extraction(DraftFields(), ExtractionResult(origin=origin, destinations=[destination]), message, TODAY)
    assert draft.origin == origin and draft.destinations == [destination]
    assert draft.origin_ambiguous is None and not draft.destinations_ambiguous


@pytest.mark.parametrize("message,code,country", [
    ("Boston to Australia", "AUS", "Australia"),
    ("SFO to India", "IND", "India"),
    ("Seattle to the Philippines", "PHL", "Philippines"),
])
def test_same_country_origin_does_not_hide_iso_collision(message, code, country):
    # A US origin must not make a US airport that spells the destination country look stated.
    origin = "BOS" if message.startswith("Boston") else "SFO" if message.startswith("SFO") else "SEA"
    draft = post_extraction(DraftFields(), ExtractionResult(origin=origin, destinations=[code]), message, TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == [country]


@pytest.mark.parametrize("country,city,codes", [
    ("Canada", "Montreal", ["YUL"]), ("Mexico", "Cancun", ["CUN"]),
    ("Brazil", "Sao Paulo", ["CGH", "GRU"]), ("Colombia", "Bogota", ["BOG"]),
    ("Italy", "Florence", ["FLR"]), ("Italy", "Venice", ["VCE"]),
    ("Italy", "Naples", ["NAP"]), ("Germany", "Cologne", ["CGN"]),
    ("Italy", "Milan", ["MXP", "LIN"]), ("Japan", "Sapporo", ["CTS"]),
    # Catalog municipalities written as "Sydney (Mascot)" or "Ingliston, Edinburgh".
    ("Australia", "Sydney", ["SYD"]), ("Norway", "Oslo", ["OSL"]),
    ("United Kingdom", "Edinburgh", ["EDI"]), ("India", "Delhi", ["DEL"]),
    ("Indonesia", "Bali", ["DPS"]), ("Greece", "Athens", ["ATH"]),
])
@pytest.mark.parametrize("model_codes", [[], ["FLO"]])
def test_pending_country_uses_accentless_or_english_city(country, city, codes, model_codes):
    current = DraftFields(origin="BOS", destinations_ambiguous=[country])
    draft = post_extraction(current, ExtractionResult(destinations=model_codes), city, TODAY)
    if len(codes) == 1:
        assert draft.destinations == codes and not draft.destinations_ambiguous
    else:
        assert not draft.destinations and len(draft.destinations_ambiguous) == 1
        assert draft.destinations_ambiguous[0] != country
    assert "FLO" not in draft.destinations


def test_accented_city_preserves_route_when_an_unrelated_country_is_named():
    draft = post_extraction(DraftFields(), ExtractionResult(origin="BOS", destinations=["CUN"]),
                            "My wife is from Italy. We want Boston to Cancun.", TODAY)
    assert draft.destinations == ["CUN"] and not draft.destinations_ambiguous


@pytest.mark.parametrize("message", ["Somewhere nice", "We will split the cost"])
def test_everyday_words_do_not_answer_a_country_question(message):
    current = DraftFields(origin="BOS", destinations_ambiguous=["France"])
    draft = post_extraction(current, ExtractionResult(), message, TODAY)
    assert draft.destinations == [] and draft.destinations_ambiguous == ["France"]


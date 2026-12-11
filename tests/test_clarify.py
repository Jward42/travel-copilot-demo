"""A friendly reply asks every open question and explains limits; anything unsafe falls back to code text."""
import asyncio
from datetime import date
from types import SimpleNamespace

from services.common.contracts import DraftFields
from services.planner.app.clarify import friendly_reply, reply_violations
from services.planner.app.intake import ExtractionResult, find_issues
from services.planner.app.intake_graph import IntakeService
from tests.test_intake_graph import ScriptedExtractor

TODAY = date(2026, 10, 1)
DRAFT = DraftFields(origin="BOS", destinations_ambiguous=["Italy"], outbound_date=date(2027, 3, 1),
                    return_date=date(2027, 3, 15), adults=2, rooms=1, budgets=["8000.00"])
GOOD = ("Two of you from Boston in March with $8,000, lovely. I search one airport per destination, and Italy "
        "has several. Which city should I start with, such as Rome or Milan? If you plan to visit several "
        "cities, I can price the first one now.")


def issues():
    return find_issues(DRAFT, TODAY)


def replier(text, delay=0.0):
    async def clarify(**_):
        await asyncio.sleep(delay)
        return SimpleNamespace(text=text)
    return clarify


def test_a_kind_reply_that_asks_about_the_country_passes():
    assert reply_violations(GOOD, DRAFT, issues()) == []


def test_a_reply_is_rejected_for_codes_new_amounts_promises_or_a_missed_question():
    assert any("code" in item for item in reply_violations(GOOD + " (DESTINATION_AMBIGUOUS)", DRAFT, issues()))
    assert any("amount" in item for item in reply_violations(GOOD + " Flights start at $450.", DRAFT, issues()))
    assert any("booking" in item for item in reply_violations(GOOD + " I can book it for you.", DRAFT, issues()))
    assert any("Italy" in item for item in reply_violations("Which city should I search?", DRAFT, issues()))


def test_a_slow_failing_or_unsafe_reply_falls_back_to_the_code_questions(monkeypatch):
    monkeypatch.setattr("services.planner.app.clarify.REPLY_TIMEOUT_SECONDS", 0.05)

    async def scenario():
        assert await friendly_reply(replier(GOOD), "Boston to Italy", DRAFT, issues()) == (GOOD, "ok")
        assert (await friendly_reply(replier(GOOD, delay=1), "x", DRAFT, issues()))[1] == "timeout"
        assert (await friendly_reply(replier("Fares from $300!"), "x", DRAFT, issues()))[0] is None

        async def broken(**_):
            raise RuntimeError("model down")
        assert (await friendly_reply(broken, "x", DRAFT, issues()))[1] == "error:RuntimeError"
        assert await friendly_reply(None, "x", DRAFT, issues()) == (None, "skipped")

    asyncio.run(scenario())


def test_the_conversation_shows_the_reply_and_marks_the_questions_as_asked():
    extractor = ScriptedExtractor(ExtractionResult(
        origin="BOS", destinations=["ITA"], outbound_date="2027-03-01", return_date="2027-03-15",
        adults=2, rooms=1, budgets=["8000"]))
    seen = {}

    async def clarify(**inputs):
        seen.update(inputs)
        return SimpleNamespace(text=GOOD)

    async def scenario():
        state = await IntakeService(extractor, clarify=clarify).start(
            "Two of us from Boston to Italy, March 1 to 15 2027, one room, $8,000", today=TODAY)
        assert state.status == "clarification_needed" and state.message == GOOD and state.questions_in_message
        assert state.questions and "Italy is a country" in state.questions[0]  # still there for API clients
        assert "Italy" in seen["message"] and "Several cities" in seen["capabilities"]

    asyncio.run(scenario())


def test_without_a_usable_reply_the_code_questions_are_shown():
    extractor = ScriptedExtractor(ExtractionResult(origin="SFO", destinations=["SEA"], adults=2, rooms=1,
                                                   budgets=["1800"]))

    async def scenario():
        state = await IntakeService(extractor, clarify=replier("Sure!")).start("SFO to Seattle", today=TODAY)
        assert state.message == "A few details are needed before I can confirm the trip."
        assert not state.questions_in_message and state.questions

    asyncio.run(scenario())

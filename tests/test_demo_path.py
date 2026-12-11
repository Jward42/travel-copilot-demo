"""Scope and demo-path rules: one room, and an honest note on what recorded prices cover."""
from datetime import date

from services.common.contracts import DraftFields
from services.planner.app.intake import confirmation_notes, find_issues, recorded_coverage_note
from tests.test_intake import TODAY

SEATTLE = DraftFields(origin="SFO", destinations=["SEA"], outbound_date=date(2027, 5, 14),
                      return_date=date(2027, 5, 17), adults=2, rooms=1, cost_discovery=True)


def test_more_than_one_room_asks_because_prices_cover_one_room():
    codes = [issue.code for issue in find_issues(SEATTLE.model_copy(update={"adults": 4, "rooms": 2}), TODAY)]
    assert codes == ["rooms_unsupported"]
    assert find_issues(SEATTLE, TODAY) == []


def test_the_draft_says_whether_recorded_prices_cover_the_exact_trip():
    assert recorded_coverage_note(SEATTLE).startswith("Recorded prices cover this trip")
    irvine = SEATTLE.model_copy(update={"destinations": ["SNA"], "airport_groups": {
        "SFO": ["SFO", "SJC"], "SNA": ["SNA", "LGB", "LAX", "BUR"]}, "stay_areas": {"SNA": "Irvine, CA"}})
    assert recorded_coverage_note(irvine).startswith("Recorded prices cover this trip")
    flexible = SEATTLE.model_copy(update={"outbound_date": date(2027, 5, 2), "flexible_dates": True, "nights": 3})
    assert recorded_coverage_note(flexible).startswith("Recorded prices cover this trip")
    denver = SEATTLE.model_copy(update={"destinations": ["DEN"]})
    assert recorded_coverage_note(denver).startswith("Recorded prices do not cover this exact trip")
    assert confirmation_notes(denver)[0] == recorded_coverage_note(denver)

"""Date phrases travelers type casually, settled in code against the message.

"This weekend" is the coming Friday to Sunday; "early March" is the first ten days, "mid" the
middle ten, "late" or "the end of" the rest; "Christmas week", "over Christmas", "New Year's",
and "Thanksgiving weekend" are small fixed windows; and a reply of two dates joined by "to" is
fixed dates, not a range. The model proposes dates; these rules correct what it proposes.
"""
import re
from calendar import monthrange
from datetime import date, timedelta

MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
MONTH_PART = re.compile(
    r"\b(?P<part>early|mid|late|(?:the\s+)?end\s+of|(?:the\s+)?beginning\s+of|(?:the\s+)?start\s+of|"
    r"(?:the\s+)?first\s+half\s+of|(?:the\s+)?second\s+half\s+of|(?:the\s+)?first\s+week\s+of|"
    r"(?:the\s+)?second\s+week\s+of|(?:the\s+)?third\s+week\s+of|(?:the\s+)?last\s+week\s+of)"
    rf"\s*-?\s*(?:in\s+)?(?P<month>{MONTH})\b(?:\s+(?P<year>20\d{{2}}))?", re.I)
THIS_WEEKEND = re.compile(r"\bthis\s+weekend\b", re.I)
HOLIDAYS = {
    "christmas": re.compile(r"\b(?:christmas|xmas)\b", re.I),
    "new_year": re.compile(r"\bnew\s+year(?:'?s)?(?:\s+eve|\s+day)?\b|\bnye\b", re.I),
    "thanksgiving": re.compile(r"\bthanksgiving\b", re.I),
}
# Two dates joined as a span, with no range cue: "dec 12 to 16", "May 14 - 17", "jan 3 through jan 8".
DAY = r"(?:\d{1,2}(?:st|nd|rd|th)?)"
DATE_TEXT = rf"(?:{MONTH}\.?\s+{DAY}|{DAY}\s+{MONTH}|\d{{1,2}}/\d{{1,2}})(?:,?\s*20\d{{2}})?"
FIXED_SPAN = re.compile(rf"\b{DATE_TEXT}\s*(?:to|-|–|—|through|thru|until|till)\s*(?:{DATE_TEXT}|{DAY})\b", re.I)
RANGE_CUE = re.compile(r"\b(?:between|sometime|some\s+time|anytime|any\s+time|flexible|around|roughly|or\s+so|ish)\b", re.I)


def _month_number(word: str) -> int:
    return ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].index(word[:3].lower()) + 1


def _year_for(month: int, today: date, stated: str | None, hint: date | None) -> int:
    if stated:
        return int(stated)
    if hint is not None and hint.month == month:
        return hint.year
    return today.year if (month, monthrange(today.year, month)[1]) >= (today.month, today.day) else today.year + 1


THIS_MONTH_PART = re.compile(r"\b(?P<part>(?:the\s+)?end\s+of|(?:the\s+)?beginning\s+of|(?:the\s+)?start\s+of|"
                             r"(?:the\s+)?first\s+half\s+of|(?:the\s+)?second\s+half\s+of)\s+(?:the|this)\s+month\b", re.I)


def month_part_window(message: str, today: date, hint: date | None = None) -> tuple[date, date] | None:
    """The part of a month a phrase names: early (1-10), mid (11-20), late or the end (21-end), halves, weeks.

    "The end of the month" is this month's, or next month's once this month's part has passed."""
    found = MONTH_PART.search(message)
    if not found:
        same_month = THIS_MONTH_PART.search(message)
        if not same_month:
            return None
        start, end = _part_dates(same_month["part"], today.year, today.month)
        if end < today:
            year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
            start, end = _part_dates(same_month["part"], year, month)
        return start, end
    month = _month_number(found["month"])
    year = _year_for(month, today, found["year"], hint)
    return _part_dates(found["part"], year, month)


def _part_dates(part_text: str, year: int, month: int) -> tuple[date, date]:
    last = monthrange(year, month)[1]
    part = re.sub(r"^the\s+", "", " ".join(part_text.lower().split()))
    spans = {"early": (1, 10), "beginning of": (1, 10), "start of": (1, 10), "mid": (11, 20),
             "late": (21, last), "end of": (21, last), "first half of": (1, 15), "second half of": (16, last),
             "first week of": (1, 7), "second week of": (8, 14), "third week of": (15, 21), "last week of": (last - 6, last)}
    first, final = spans[part]
    return date(year, month, first), date(year, month, final)


def this_weekend(message: str, today: date) -> tuple[date, date] | None:
    """"This weekend" is the coming Friday to Sunday (today's weekend if today is Friday)."""
    if not THIS_WEEKEND.search(message):
        return None
    friday = today + timedelta(days=(4 - today.weekday()) % 7)
    return friday, friday + timedelta(days=2)


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def holiday_window(message: str, today: date) -> tuple[date, date] | None:
    """A small date range for a holiday phrase; the trip length is still asked or read from the message."""
    year = today.year
    if HOLIDAYS["christmas"].search(message):
        start = date(year, 12, 20) if date(year, 12, 28) >= today else date(year + 1, 12, 20)
        return start, start.replace(day=28)
    if HOLIDAYS["new_year"].search(message):
        start = date(year, 12, 29) if date(year + 1, 1, 3) >= today else date(year + 1, 12, 29)
        return start, date(start.year + 1, 1, 3)
    if HOLIDAYS["thanksgiving"].search(message):
        thursday = _nth_weekday(year, 11, 3, 4)
        if thursday + timedelta(days=3) < today:
            thursday = _nth_weekday(year + 1, 11, 3, 4)
        return thursday - timedelta(days=1), thursday + timedelta(days=3)
    return None


NAMED_SPAN = re.compile(
    rf"\b(?P<m1>{MONTH})\.?\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(?P<y1>20\d{{2}}))?\s*(?:to|-|–|—|through|thru|until|till)\s*"
    rf"(?:(?P<m2>{MONTH})\.?\s+)?(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(?P<y2>20\d{{2}}))?\b", re.I)


def fixed_span_dates(message: str, today: date, hint: date | None = None) -> tuple[date, date] | None:
    """The two dates of "dec 12 to 16" or "jan 3 through feb 1", with the next-occurrence year unless stated."""
    found = NAMED_SPAN.search(message)
    if not found or RANGE_CUE.search(message):
        return None
    month1 = _month_number(found["m1"])
    month2 = _month_number(found["m2"]) if found["m2"] else month1
    year1 = _year_for(month1, today, found["y1"] or found["y2"], hint)
    try:
        start = date(year1, month1, int(found["d1"]))
        end = date(year1 + (month2 < month1), month2, int(found["d2"]))
    except ValueError:
        return None
    return (start, end) if end > start else None


def states_fixed_span(message: str) -> bool:
    """Two dates joined by "to" with no range cue are fixed travel dates."""
    return bool(FIXED_SPAN.search(message)) and not RANGE_CUE.search(message)

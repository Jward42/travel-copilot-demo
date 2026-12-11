"""Annual events and US public holidays during a trip: curated context, never in a total.

A live events search covered only the next few weeks and often cited nothing (docs/validation/
events-spike.md). Instead, a small reviewed list names major annual events by their usual timing,
each with the source sentence's page, and code computes federal holidays. Both are shown beside
the result, like weather; neither enters a total, a budget check, a ranking, or the explanation.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

from services.common.contracts import AnnualEventNote, HolidayNote, LocalContext


@dataclass(frozen=True)
class AnnualEvent:
    name: str
    timing: str  # the source's own wording of when it is usually held
    source: str
    window: Callable[[int], tuple[date, date]]  # the usual first and last day in a given year


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = _last_day(year, month)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _weekend_ending_monday(day: date) -> tuple[date, date]:
    """The Saturday-to-Monday weekend of a Monday holiday."""
    return day - timedelta(days=2), day


def _month(month: int) -> Callable[[int], tuple[date, date]]:
    return lambda year: (date(year, month, 1), _last_day(year, month))


def _last_day(year: int, month: int) -> date:
    return (date(year, month + 1, 1) if month < 12 else date(year + 1, 1, 1)) - timedelta(days=1)


def _day(compute: Callable[[int], date]) -> Callable[[int], tuple[date, date]]:
    return lambda year: (compute(year), compute(year))


SATURDAY, SUNDAY, MONDAY, THURSDAY, FRIDAY = 5, 6, 0, 3, 4
WIKI = "https://en.wikipedia.org/wiki/"
# Only entries whose usual timing was confirmed in the linked article (2026-10-14).
EVENTS: dict[str, tuple[AnnualEvent, ...]] = {
    "Seattle": (
        AnnualEvent("Northwest Folklife Festival", "Memorial Day weekend", WIKI + "Northwest_Folklife",
                    lambda year: _weekend_ending_monday(_last_weekday(year, 5, MONDAY))),
        AnnualEvent("Seattle International Film Festival", "late May and early June",
                    WIKI + "Seattle_International_Film_Festival",
                    lambda year: (date(year, 5, 15), date(year, 6, 15))),  # "late May and early June", approximated
        AnnualEvent("Seattle Pride", "throughout June", WIKI + "Seattle_Pride", _month(6)),
        AnnualEvent("Bumbershoot", "Labor Day weekend", WIKI + "Bumbershoot",
                    lambda year: _weekend_ending_monday(_nth_weekday(year, 9, MONDAY, 1))),
    ),
    "Portland": (
        AnnualEvent("Portland Rose Festival", "June", WIKI + "Portland_Rose_Festival", _month(6)),
    ),
    "Los Angeles": (
        AnnualEvent("Rose Parade (Pasadena)", "New Year's Day (January 2 when that is a Sunday)", WIKI + "Rose_Parade",
                    _day(lambda year: date(year, 1, 2) if date(year, 1, 1).weekday() == SUNDAY else date(year, 1, 1))),
        AnnualEvent("LA Pride", "the second weekend of June", WIKI + "Los_Angeles_Pride",
                    lambda year: (_nth_weekday(year, 6, SATURDAY, 2), _nth_weekday(year, 6, SATURDAY, 2)
                                  + timedelta(days=1))),
    ),
    "Orange County": (
        AnnualEvent("Newport Beach Film Festival", "October (since 2022)", WIKI + "Newport_Beach_Film_Festival",
                    _month(10)),
    ),
    "New York": (
        AnnualEvent("New York City Marathon", "the first Sunday of November", WIKI + "New_York_City_Marathon",
                    _day(lambda year: _nth_weekday(year, 11, SUNDAY, 1))),
        AnnualEvent("Macy's Thanksgiving Day Parade", "Thanksgiving Day", WIKI + "Macy%27s_Thanksgiving_Day_Parade",
                    _day(lambda year: _nth_weekday(year, 11, THURSDAY, 4))),
    ),
    "San Francisco Bay Area": (
        AnnualEvent("Bay to Breakers", "the third Sunday of May", WIKI + "Bay_to_Breakers",
                    _day(lambda year: _nth_weekday(year, 5, SUNDAY, 3))),
        AnnualEvent("San Francisco Pride", "the end of June", WIKI + "San_Francisco_Pride",
                    lambda year: (_last_weekday(year, 6, SATURDAY), _last_weekday(year, 6, SATURDAY)
                                  + timedelta(days=1))),
        AnnualEvent("Hardly Strictly Bluegrass", "the first weekend of October", WIKI + "Hardly_Strictly_Bluegrass",
                    lambda year: (_nth_weekday(year, 10, FRIDAY, 1), _nth_weekday(year, 10, FRIDAY, 1)
                                  + timedelta(days=2))),
    ),
}
PLACE_OF = {
    "SEA": "Seattle", "PDX": "Portland",
    "LAX": "Los Angeles", "BUR": "Los Angeles", "LGB": "Los Angeles", "SNA": "Orange County",
    "JFK": "New York", "EWR": "New York", "LGA": "New York",
    "SFO": "San Francisco Bay Area", "SJC": "San Francisco Bay Area", "OAK": "San Francisco Bay Area",
}


def us_federal_holidays(year: int) -> dict[date, str]:
    """The eleven US federal holidays on their legal dates (observed-day shifts are not applied)."""
    monday, thursday = MONDAY, THURSDAY
    return {
        date(year, 1, 1): "New Year's Day",
        _nth_weekday(year, 1, monday, 3): "Martin Luther King Jr. Day",
        _nth_weekday(year, 2, monday, 3): "Presidents' Day",
        _last_weekday(year, 5, monday): "Memorial Day",
        date(year, 6, 19): "Juneteenth",
        date(year, 7, 4): "Independence Day",
        _nth_weekday(year, 9, monday, 1): "Labor Day",
        _nth_weekday(year, 10, monday, 2): "Columbus Day",
        date(year, 11, 11): "Veterans Day",
        _nth_weekday(year, 11, thursday, 4): "Thanksgiving",
        date(year, 12, 25): "Christmas Day",
    }


def local_context(destination: str, outbound: date, returning: date) -> LocalContext:
    """Annual events whose usual dates overlap the trip, and federal holidays on the trip's days."""
    def overlaps(item: AnnualEvent) -> bool:
        return any(first <= returning and outbound <= last
                   for first, last in (item.window(year) for year in range(outbound.year, returning.year + 1)))

    events = [AnnualEventNote(name=item.name, timing=item.timing, source_url=item.source)
              for item in EVENTS.get(PLACE_OF.get(destination, ""), ()) if overlaps(item)]
    holidays = []
    for year in range(outbound.year, returning.year + 1):
        holidays += [HolidayNote(name=name, date=day) for day, name in sorted(us_federal_holidays(year).items())
                     if outbound <= day <= returning]
    return LocalContext(annual_events=events, holidays=holidays)

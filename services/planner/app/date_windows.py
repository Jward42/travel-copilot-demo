"""Flexible date windows: which start dates a run checks, chosen in code.

SerpAPI has no calendar endpoint, so every checked date costs one flight and one
hotel search. A provider test showed flight prices alone did not separate
dates, so each sampled date is priced fully and the sample is kept small.
"""
from datetime import date, timedelta

MAX_CHECKED_DATES = 4
# "Weekend" means leaving on a Thursday or Friday (decision card in docs/decisions.md).
WEEKEND_DEPARTURE_DAYS = (3, 4)


def start_dates(earliest: date, latest_return: date, nights: int, weekend_only: bool = False) -> list[date]:
    """Every departure date whose trip of `nights` nights ends by `latest_return`."""
    last_start = latest_return - timedelta(days=nights)
    days = [earliest + timedelta(days=offset) for offset in range((last_start - earliest).days + 1)]
    return [day for day in days if not weekend_only or day.weekday() in WEEKEND_DEPARTURE_DAYS]


def sample(candidates: list[date], limit: int = MAX_CHECKED_DATES) -> list[date]:
    """At most `limit` evenly spaced dates, always including the first and the last candidate."""
    if len(candidates) <= limit:
        return list(candidates)
    picks = [candidates[round(index * (len(candidates) - 1) / (limit - 1))] for index in range(limit)]
    return list(dict.fromkeys(picks))


def checked_windows(earliest: date, latest_return: date, nights: int,
                    weekend_only: bool = False) -> list[tuple[date, date]]:
    """The (outbound, return) pairs a flexible-date run prices."""
    return [(start, start + timedelta(days=nights))
            for start in sample(start_dates(earliest, latest_return, nights, weekend_only))]

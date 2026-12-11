"""Resolve a traveler's calendar date from a validated IANA timezone."""
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "America/Los_Angeles"


def validate_timezone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("Use a valid IANA timezone, such as America/Los_Angeles.") from exc
    return value


def traveler_today(name: str | None = None, now: datetime | None = None) -> date:
    instant = now or datetime.now(timezone.utc)
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("The clock must include a timezone.")
    return instant.astimezone(ZoneInfo(validate_timezone(name or DEFAULT_TIMEZONE))).date()

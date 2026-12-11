"""Evidence windows per class for saved-plan labels and live cache reuse (TQ-2).

Prices keep the original window name; weather has its own, shorter window because
forecast models refresh within hours.
"""
import os
from datetime import datetime, timedelta, timezone
from typing import Literal

EvidenceClass = Literal["price", "weather"]
WINDOWS: dict[str, tuple[str, int]] = {
    "price": ("PLAN_FRESHNESS_SECONDS", 6 * 3600),
    "weather": ("WEATHER_FRESHNESS_SECONDS", 3 * 3600),
}


def freshness_seconds(evidence_class: EvidenceClass = "price") -> int:
    name, default = WINDOWS[evidence_class]
    seconds = int(os.environ.get(name, str(default)))
    if seconds <= 0:
        raise ValueError(f"{name} must be positive")
    return seconds


def fresh_until(captured_at: datetime | None, evidence_class: EvidenceClass = "price") -> datetime | None:
    return captured_at + timedelta(seconds=freshness_seconds(evidence_class)) if captured_at else None


def is_stale(captured_at: datetime | None, now: datetime | None = None,
             evidence_class: EvidenceClass = "price") -> bool:
    if captured_at is None:
        return True
    now = now or datetime.now(timezone.utc)
    return captured_at > now or now >= fresh_until(captured_at, evidence_class)


def plan_freshness(evidence: list[tuple[datetime | None, EvidenceClass]],
                   now: datetime | None = None) -> tuple[datetime | None, bool]:
    """A plan is current only while every piece of evidence it shows is current.

    `evidence` lists each capture time with its class; prices without a capture time
    (synthetic fixtures) make the plan stale, as before.
    """
    if not evidence:
        return None, True
    until = [fresh_until(captured, kind) for captured, kind in evidence]
    known = [item for item in until if item is not None]
    return (min(known) if known else None), any(is_stale(captured, now, kind) for captured, kind in evidence)

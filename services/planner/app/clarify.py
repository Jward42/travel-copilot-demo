"""A friendly reply for a trip that cannot be confirmed yet.

Code decides what is still open (`find_issues`) and what the app can do (`CAPABILITIES`); a model
only phrases one reply that asks the open questions and explains any limit kindly, with the
supported alternative. The reply is checked here. When it misses a question, states an amount the
traveler did not give, shows a code, promises a booking, or is slow, the code-written questions
are shown instead, so a model problem never blocks the conversation.
"""
import asyncio
import re
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from typing import Any

from services.common.contracts import DraftFields
from services.planner.app.intake import boundary_notes, budget_facts, listed_airports

REPLY_TIMEOUT_SECONDS = 4.0
MAX_REPLY_CHARS = 900
CAPABILITIES = """\
Can do:
- Price flight plus hotel for a round trip from one origin to one or two destinations, for one hotel room, in US dollars.
- Compare one or two budgets, or say what the trip would cost without a budget.
- Use a per-person budget by multiplying its original amount by the current traveler count in code.
- Fixed dates, or a date range with one trip length for one destination (it checks up to 4 start dates).
- Search nearby airports together for the Bay Area, New York, and the Los Angeles area.
- Suggest up to three destinations when the traveler has none in mind.
- Price one named hotel ("only the Conrad") by searching it by name, or rank a preferred hotel first. A chain name alone ("the Hilton") needs the hotel's full name.
Cannot do yet (say so kindly and offer the alternative):
- A whole country: one airport is searched per destination. Ask which city or airport; offer to start with one city.
- Several cities in one trip: plan one city first, or compare two cities as separate round trips.
- More than one hotel room: price one room for the whole party.
- More than 6 travelers: plan a smaller party, or contact a group-travel service.
- Children's or infant fares: every traveler is priced as an adult.
- One-way flights: every trip is a round trip.
- Currencies other than US dollars.
- More than two destinations or two budgets: pick two.
- Hotel per-night caps, separate flight and hotel caps, budget ranges, and points or miles: ask for one or two cash total trip budgets.
- Flexible dates with two destinations: pick one destination, or use fixed dates to compare two.
- A date range over two months, or a range of trip lengths: one range up to two months and one length.
- Booking, payment, or holding a price.
- Premium cabins, a specific airline, cars, activities, hotel amenities or class, checked bags, refundable fares, pet or accessibility guarantees, and guaranteed nonstop flights both ways.
- Flight-only or hotel-only requests, several origins, separate trips, arrival-home deadlines, and partial lodging: compare one round trip with a full-stay hotel at a time.
- Safety, visa rules, and advisories: refer the traveler to official government sources.
"""
CODE_WORD = re.compile(r"\b[A-Z]+_[A-Z_]+\b")
MONEY = re.compile(r"[$€£¥]\s?(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*(?:\.\d+)?)\s?(?:USD|dollars?)\b|\bUSD\s?(\d[\d,]*(?:\.\d+)?)",
                   re.I)
PROMISE = re.compile(r"\b(?:I|we)(?:'ll| will| can)\s+(?:book|reserve|hold)\b", re.I)
SAFETY_ASSURANCE = re.compile(r"\b(?:safe|visa[- ]free|visa (?:is )?(?:not )?required)\b", re.I)
GROUP_WORDS = {
    "route": ("where", "city", "airport", "destination", "from", "fly", "go"),
    "dates": ("date", "when", "night", "depart", "return", "leave", "week"),
    "party": ("adult", "traveler", "traveller", "people", "person", "room", "guest", "who"),
    # The code questions themselves ask for "a cash total in US dollars" without the word "budget".
    "budget": ("budget", "cost", "spend", "cash", "dollar", "usd", "total"),
    "unsupported": ("can", "could", "require", "need", "hotel", "flight", "compare"),
}

Clarifier = Callable[..., Awaitable[Any]]


def _amount(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def mentions_place(reply: str, place: str) -> bool:
    """A reply asks about a place when it names it: each code of a code list ("SFO/SJC" matches "SFO or
    SJC?"), or the place's main name ("Florence, Italy" -> "florence"), ignoring case and punctuation."""
    codes = listed_airports(place)
    if codes:
        return all(re.search(rf"\b{code}\b", reply, re.I) for code in codes)
    main = _words(re.sub(r"^the\s+", "", place.split(",")[0].strip(), flags=re.I))
    # A word start is enough: "Hawaiian islands" asks about Hawaii.
    return bool(main) and re.search(rf"\b{re.escape(main)}", _words(reply)) is not None


def reply_violations(reply: str, draft: DraftFields, issues: list) -> list[str]:
    """Why a reply cannot be shown; empty means it can."""
    problems = []
    if not reply or len(reply) > MAX_REPLY_CHARS:
        problems.append("empty or too long")
    if CODE_WORD.search(reply):
        problems.append("shows a code")
    if PROMISE.search(reply):
        problems.append("promises a booking")
    if SAFETY_ASSURANCE.search(reply):
        problems.append("makes an unsupported safety or visa assurance")
    budgets = {_amount(item) for item in [*draft.budgets, *draft.budget_per_person,
                                          *([draft.budget_issue_amount] if draft.budget_issue_amount else [])]}
    for match in MONEY.finditer(reply):
        if _amount(next(group for group in match.groups() if group)) not in budgets:
            problems.append(f"states an amount the traveler did not give: {match.group(0)}")
    text = reply.casefold()
    for place in [*draft.destinations_ambiguous, *([draft.origin_ambiguous] if draft.origin_ambiguous else [])]:
        if not mentions_place(reply, place):
            problems.append(f"does not ask about {place}")
    for group in dict.fromkeys(issue.group for issue in issues):
        if not any(word in text for word in GROUP_WORDS.get(group, ())):
            problems.append(f"misses the {group} question")
    if any(issue.group == "unsupported" for issue in issues):
        # The fixed questions carry the essential disclosure; model prose is optional.
        return [*problems, "code disclosure required"]
    if draft.children and "adult" not in text:
        problems.append("does not say children are priced as adults")
    if draft.multi_city and len(draft.destinations) + len(draft.destinations_ambiguous) > 1 \
            and not any(word in text for word in ("separate", "one trip", "both")):
        problems.append("does not say several cities are compared as separate trips")
    return problems


async def friendly_reply(clarify: Clarifier | None, message: str, draft: DraftFields, issues: list,
                         config: dict | None = None) -> tuple[str | None, str]:
    """(the reply to show, or None for the code-written questions; the outcome, for logs)."""
    if any(issue.group == "unsupported" for issue in issues):
        return None, "code_disclosure"
    if clarify is None or not issues:
        return None, "skipped"
    try:
        call = await asyncio.wait_for(clarify(
            message=message, draft=draft.model_dump(mode="json", exclude_defaults=True),
            questions=[issue.question for issue in issues], limits=boundary_notes(draft),
            capabilities=CAPABILITIES, amount_facts=budget_facts(draft), config=config),
            REPLY_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return None, "timeout"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"
    reply = " ".join(call.text.split())
    problems = reply_violations(reply, draft, issues)
    return (None, "rejected: " + "; ".join(problems)) if problems else (reply, "ok")

"""Code-owned handling for requests outside the flight-and-hotel comparison."""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from services.common.contracts import DraftFields, UnsupportedItem, UnsupportedKind, blocks_search, named_hotel
from services.planner.app.airport_catalog import airport_named, is_country, major_airports


class ExtractedUnsupportedItem(BaseModel):
    kind: UnsupportedKind = Field(description="The unsupported or unverified request category.")
    strength: Literal["required", "preferred", "unclear"] = Field(
        description="required if the traveler insists, preferred if optional, otherwise unclear.")
    phrase: str = Field(description="A short exact phrase from the latest traveler message; never invent one.")
    name: str | None = Field(default=None, description="For a specific hotel only, its exact property or chain name from the phrase.")


LIMITS: dict[str, tuple[str, str]] = {
    "premium_cabin": ("Prices are for economy seats; premium cabins aren't searched yet.", "Can I compare economy flights?"),
    "rental_car": ("Rental cars aren't included.", "Can I compare flights and a hotel without a car?"),
    "activities": ("Activities aren't priced.", "Can I compare flights and a hotel without activities?"),
    "hotel_area_amenities": ("Hotel area and amenities aren't guaranteed.", "Can I compare available hotels without that requirement?"),
    "minimum_hotel_class": ("A minimum hotel class isn't guaranteed.", "Can I compare available hotels without that requirement?"),
    "specific_hotel": ("I need the hotel's name to price it.", "Which hotel should I price, or can I compare available hotels in the city?"),
    "specific_airline": ("A specific airline isn't guaranteed.", "Can I compare available flights across airlines?"),
    "bags_refundable": ("Checked bags and refundable fares aren't verified.", "Can I compare flights without that guarantee?"),
    "flights_only_hotel_only": ("I compare a round-trip flight and hotel together.", "Can I compare both together?"),
    "several_origins": ("I search from one origin at a time.", "Which origin should I use first?"),
    "pets_accessibility": ("Pet access and accessibility needs aren't verified.", "Can I compare options without that guarantee?"),
    "nonstop_both_ways": ("Nonstop flights in both directions aren't guaranteed.", "Can I compare flights without that guarantee?"),
    "arrival_home_deadline": ("Arrival-home deadlines aren't verified.", "Can I compare flights without that guarantee?"),
    "partial_lodging": ("I price a hotel for the entire stay.", "Can I compare a full-stay hotel?"),
    "two_trips": ("I compare one trip at a time.", "Which trip should I plan first?"),
    "safety_visa_advisory": ("I can't verify safety, visa rules, or travel advisories. Please check official government sources.",
                             "Can I continue with a flight-and-hotel comparison?"),
    "other": ("I can't verify that request in the comparison.", "Can I compare flights and a hotel without it?"),
}


def merge_items(draft: DraftFields, extracted: list[ExtractedUnsupportedItem], message: str,
                accepts_alternative: bool = False) -> DraftFields:
    """Persist only categories and strength; never checkpoint a traveler phrase."""
    items = {item.kind: item for item in draft.unsupported_items}
    pending = {kind for kind, item in items.items() if blocks_search(item)}
    new_required = set()
    for item in extracted:
        phrase = item.phrase.strip()
        if not phrase or phrase.casefold() not in message.casefold():
            continue
        # These phrases have a supported handling path already. A model's broad
        # "other" or hotel classification must not create a new blocking question.
        if item.kind == "premium_cabin" and not re.search(r"\b(?:business|first[- ]class|premium|lie[- ]flat)\b", phrase, re.I):
            continue
        if item.kind == "hotel_area_amenities" and (
            re.search(r"\b(?:rated|rating|reviewed|reviews?)\b", phrase, re.I)
            or re.search(r"\b(?:under|below|less than)\s*[$€£]?\d[^.]*\b(?:a|per)\s*night\b", phrase, re.I)
        ):
            continue
        # "Any hotel is fine" accepts the alternative; it never names a hotel to require.
        if item.kind == "specific_hotel" and re.search(
                r"\b(?:any|whichever|whatever)\s+(?:hotel|place|one)\b|\bno\s+(?:hotel\s+)?preference\b", phrase, re.I):
            continue
        if item.kind == "several_origins" and not re.search(r"\b(?:or|either|several|multiple|both|two)\b", phrase, re.I):
            continue
        if item.kind == "flights_only_hotel_only" and not re.search(
            r"\b(?:only|just|already\s+(?:booked|have|got)|no\s+(?:flights?|hotels?)|"
            r"without\s+(?:flights?|hotels?))\b", phrase, re.I
        ):
            continue
        if item.kind == "other" and (
            airport_named(phrase) or major_airports(phrase) or is_country(phrase)
            or re.search(r"\b(?:no connections?|nonstop|which is better|compare|rated hotel|for flights? and .*for (?:the )?hotel)\b", phrase, re.I)
            or re.search(r"\b(?:under|below|less than)\s*[$€£]?\d[^.]*\b(?:a|per)\s*night\b", phrase, re.I)
            or re.search(r"\b(?:flight|fare)s?\b.*\beach way\b", phrase, re.I)
            or re.search(rf"\b(?:to|from)\s+{re.escape(phrase)}\b", message, re.I)
        ):
            continue
        if item.strength not in ("required", "preferred", "unclear"):
            continue
        strength = item.strength
        if item.kind == "flights_only_hotel_only" and re.search(r"\bonly\b.*\b(?:hotel|flight)\b|\bno\s+(?:hotel|flight)\b", phrase, re.I):
            strength = "required"
        if item.kind == "safety_visa_advisory" and "?" in phrase and not re.search(r"\b(?:must|required)\b", phrase, re.I):
            strength = "unclear"
        if item.kind == "hotel_area_amenities" and re.search(r"\bwithin\s+\d+\s+miles?\b", phrase, re.I) \
                and not re.search(r"\b(?:must|required|only)\b", phrase, re.I):
            strength = "unclear"
        name = item.name.strip() if item.name else None
        if item.kind != "specific_hotel" or not name or len(name) > 80 \
                or not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", phrase, re.I):
            name = None
        material = None
        if item.kind == "pets_accessibility":
            material = bool(re.search(r"\b(?:wheelchair|accessib|medical|disabilit|mobility)\w*\b", phrase, re.I))
            # "might need wheelchair access" is a possible need, not a nice-to-have: ask, never just note it.
            if material and strength == "preferred" and re.search(r"\b(?:need|needs|require[sd]?|uses?)\b", phrase, re.I) \
                    and not re.search(r"\b(?:would be nice|nice to have|if possible|prefer)\b", phrase, re.I):
                strength = "unclear"
        elif item.kind == "flights_only_hotel_only":
            material = not bool(re.search(r"\b(?:flights? only|only flights?|no hotel)\b", phrase, re.I))
        items[item.kind] = UnsupportedItem(kind=item.kind, strength=strength, name=name, material=material)
        if strength == "required":
            new_required.add(item.kind)
    # The model can recognize a natural reply, while code checks that a pending
    # blocker exists and that no new required item of that kind was introduced.
    fallback = re.match(
        r"\s*(?:yes|yeah|yep|okay|ok|sure|fine|that works|go ahead|not required|"
        r"no\s+(?:car|hotel|premium cabin|business class)\s+is\s+fine|"
        r"economy is fine|any hotel is fine|compare available (?:flights|hotels|options))\b",
        message, re.I)
    accepts = (accepts_alternative or bool(fallback)) and not re.search(r"\bbut\b", message, re.I)
    if accepts:
        for kind in pending:
            if kind not in new_required:
                items[kind] = next(item for item in draft.unsupported_items if item.kind == kind).model_copy(
                    update={"accepted": True})
    update = {"unsupported_items": list(items.values())}
    if draft.top_priority is None and any(item.kind == "nonstop_both_ways" for item in items.values()):
        update["top_priority"] = "nonstop_flights"
    return draft.model_copy(update=update)


def blocking_questions(draft: DraftFields) -> list[tuple[str, str]]:
    result = []
    for item in draft.unsupported_items:
        if not blocks_search(item):
            continue
        if item.kind == "specific_hotel" and item.name:
            # Only a chain name blocks: a named property is searched by name.
            result.append(("unsupported_specific_hotel",
                           f"{item.name} has several hotels in most cities. Which one should I price, by its full "
                           "name, or can I compare available hotels in the city?"))
            continue
        limit, alternative = LIMITS[item.kind]
        result.append((f"unsupported_{item.kind}", f"{limit} {alternative}"))
    return result


def limit_note(item: UnsupportedItem) -> str:
    """The fixed note shown on the confirmation card and the result for a non-blocking item."""
    if item.kind != "specific_hotel":
        return LIMITS[item.kind][0]
    hotel = named_hotel([item])
    if hotel and hotel[1] == "only":
        return f"Hotel: only {hotel[0]} is priced; other hotels aren't compared."
    if hotel:
        return f"{hotel[0]} is ranked first when the hotel search lists it; other hotels are compared too."
    if item.accepted:
        return "Available hotels in the city are compared instead of one named hotel."
    return "A specific hotel isn't guaranteed; available hotels in the city are compared."


def disclosure_notes(draft: DraftFields, today: date | None = None) -> list[str]:
    notes = [limit_note(item) for item in draft.unsupported_items if not blocks_search(item)]
    if today and draft.outbound_date and (draft.outbound_date - today).days > 335:
        notes.append("Airlines usually sell seats about 11 months ahead, so far-out dates may show no flights yet.")
    return notes


BOOKING_QUESTION = re.compile(r"\b(?:can (?:you|this app)|do you)\s+(?:book|reserve|hold)\b", re.I)
TAX_QUESTION = re.compile(r"\b(?:are|is|does|do)\b[^?]{0,50}\b(?:tax(?:es)?|fees?)\b[^?]*\?", re.I)


def capability_answer(message: str) -> str | None:
    if BOOKING_QUESTION.search(message):
        return "I can compare flight and hotel prices, but I can't book, pay, or hold a price."
    if TAX_QUESTION.search(message):
        return "I show whether quoted taxes and fees are included or unverified in the result; I can't promise every provider charge is included."
    return None

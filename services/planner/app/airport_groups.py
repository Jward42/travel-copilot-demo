"""Curated nearby-airport groups.

Only these places expand into several airports; every other multi-airport city keeps the
clarification question. One SerpAPI search covers a whole group (comma-separated
airports), so a group never adds searches. A named airport code stays
exact: "from SFO" searches SFO only.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    label: str
    key: str  # the group's main airport: the trip's origin or destination code
    airports: tuple[str, ...]  # key first
    stay_area: str | None  # where hotels are searched when this place is a destination


BAY_AREA = ("SFO", "SJC")  # OAK excluded: too far from the South Bay.
NEW_YORK = ("JFK", "EWR", "LGA")
LOS_ANGELES = ("LAX", "BUR", "LGB", "SNA")

# Lower-case aliases a traveler or the model may use, most specific first.
PLACES: dict[str, Place] = {
    "irvine": Place("Irvine", "SNA", ("SNA", "LGB", "LAX", "BUR"), "Irvine, CA"),
    "orange county": Place("Orange County", "SNA", ("SNA", "LGB", "LAX", "BUR"), "Irvine, CA"),
    "los angeles": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "la": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "l.a.": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "new york": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "new york city": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "nyc": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "manhattan": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "brooklyn": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "queens": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "the bronx": Place("New York", "JFK", NEW_YORK, "New York, NY"),
    "hollywood": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "santa monica": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "beverly hills": Place("Los Angeles", "LAX", LOS_ANGELES, "Los Angeles, CA"),
    "bay area": Place("Bay Area", "SFO", BAY_AREA, "San Francisco, CA"),
    "sf bay area": Place("Bay Area", "SFO", BAY_AREA, "San Francisco, CA"),
    "san francisco bay area": Place("Bay Area", "SFO", BAY_AREA, "San Francisco, CA"),
    "south bay": Place("South Bay", "SJC", ("SJC", "SFO"), "San Jose, CA"),
}
GROUPED = {code for place in PLACES.values() for code in place.airports}
# Typical drive in minutes from each airport to a stay area's center, without heavy traffic. Curated
# approximations (2026-10-14), shown as "typical drive, not live traffic"; they never enter a money total
# and never change a ranking.
DRIVE_MINUTES: dict[str, dict[str, int]] = {
    "New York, NY": {"LGA": 25, "EWR": 40, "JFK": 45},
    "Los Angeles, CA": {"BUR": 25, "LAX": 30, "LGB": 35, "SNA": 45},
    "Irvine, CA": {"SNA": 10, "LGB": 30, "LAX": 50, "BUR": 65},
    "San Francisco, CA": {"SFO": 20, "SJC": 50},
    "San Jose, CA": {"SJC": 10, "SFO": 45},
}
# An arrival this many minutes beyond the group's closest airport is flagged,
# never re-ranked.
FAR_AIRPORT_MINUTES = 30

# IATA city codes a model may return for a curated place; they are not airports SerpAPI can price.
CITY_CODES = {"NYC": PLACES["new york"]}


def place_for(name: str | None, message: str = "") -> Place | None:
    """The curated place for an ambiguous place name; a more specific place named in the message wins.

    The model may report "Los Angeles" for "a weekend in Irvine"; the traveler's word decides.
    """
    if not name:
        return None
    bare = re.sub(r"^the\s+|,.*$", "", name.strip().lower()).strip()
    found = PLACES.get(bare)
    if found is None:
        # "downtown manhattan", "brooklyn, new york": one curated place named inside a longer place name.
        inside = {place.label: place for alias, place in PLACES.items()
                  if len(alias) > 2 and re.search(rf"(?<![\w.]){re.escape(alias)}(?!\w)", bare)}
        found = next(iter(inside.values())) if len(inside) == 1 else None
    if found is None:
        return None
    text = message.lower()
    for alias, place in PLACES.items():  # most specific first, so "Irvine" beats "Los Angeles"
        if len(alias) > 2 and set(place.airports) == set(found.airports) \
                and re.search(rf"(?<![\w.]){re.escape(alias)}(?!\w)", text):
            return place
    return found


def destination_named(message: str) -> Place | None:
    """A curated place the message names as the destination ("... to Orange County"), if any.

    Used only when the model returned no destination at all, so a curated place is not lost.
    """
    text = message.lower()
    for alias, place in PLACES.items():
        if len(alias) > 2 and re.search(rf"\bto\s+(?:the\s+)?{re.escape(alias)}(?!\w)", text):
            return place
    return None


def named_airports(airports: tuple[str, ...] | list[str], message: str) -> list[str]:
    """Group airports the message names by code, in group order."""
    return [code for code in airports if re.search(rf"\b{code}\b", message, re.I)]

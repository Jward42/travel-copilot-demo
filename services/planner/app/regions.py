"""Places that are neither a city nor a country: US states and island groups, settled in code.

A traveler who writes "Hawaii" or "Florida" is asked which airport, with concrete choices, and an
airport inside the region settles the question even when the model repeats the region's name
beside the chosen airport. Islands with one airport resolve directly; the Big Island asks.
"""
from dataclasses import dataclass

from services.planner.app.airport_catalog import city_of, region_airports, region_code, region_name, region_of


@dataclass(frozen=True)
class ChoicePlace:
    label: str
    airports: tuple[str, ...]  # the concrete choices offered
    region: str | None  # ISO 3166-2 region; any airport in it settles the place
    question: str

    def covers(self, code: str | None) -> bool:
        return bool(code) and (code in self.airports or (self.region is not None and region_of(code) == self.region))


# Curated choices for regions whose catalog list is long or whose islands matter more than cities.
REGION_CHOICES: dict[str, tuple[str, tuple[str, ...]]] = {
    "US-HI": ("Hawaii has several islands. Which one should I search: Oahu (Honolulu, HNL), Maui (Kahului, OGG), "
              "the Big Island (Kona, KOA, or Hilo, ITO), or Kauai (Lihue, LIH)?", ("HNL", "OGG", "KOA", "ITO", "LIH")),
    "US-FL": ("", ("MIA", "MCO", "TPA", "FLL", "JAX")),
    "US-CA": ("", ("LAX", "SFO", "SAN", "SJC", "SMF")),
    "US-TX": ("", ("DFW", "IAH", "AUS", "SAT", "DAL")),
    "US-NY": ("", ("JFK", "LGA", "BUF", "ALB", "ROC")),
}
MAX_CHOICES = 5
# Islands written as a destination. A single-airport island is resolved by intake's city table; these ask.
ISLAND_CHOICES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "big island": ("the Big Island", ("KOA", "ITO"),
                   "The Big Island has two airports. Which one should I search: Kona (KOA) or Hilo (ITO)?"),
    "hawaii island": ("the Big Island", ("KOA", "ITO"),
                      "The Big Island has two airports. Which one should I search: Kona (KOA) or Hilo (ITO)?"),
}


def _choices_text(codes: tuple[str, ...] | list[str]) -> str:
    labels = [f"{(city_of(code) or code).split(',')[0]} ({code})" for code in codes]
    if len(labels) <= 2:
        return " or ".join(labels)
    return ", ".join(labels[:-1]) + f", or {labels[-1]}"


def region_place(code: str, origin: bool = False) -> ChoicePlace:
    """The question and choices for a region code."""
    name = region_name(code) or code
    question, codes = REGION_CHOICES.get(code, ("", ()))
    codes = codes or tuple(region_airports(code)[:MAX_CHOICES])
    if not question or origin:
        verb = "are you leaving from" if origin else "should I search"
        question = f"{name} has several airports. Which one {verb}: {_choices_text(codes)}?"
    return ChoicePlace(name, codes, code, question)


def choice_place(place: str | None, origin: bool = False) -> ChoicePlace | None:
    """A curated region or island group a place name means, else None."""
    if not place:
        return None
    key = place.strip().casefold().removeprefix("the ").strip()
    if key in ISLAND_CHOICES:
        label, airports, question = ISLAND_CHOICES[key]
        if origin:
            question = question.replace("should I search", "are you leaving from")
        return ChoicePlace(label, airports, None, question)
    code = region_code(place)
    return region_place(code, origin) if code else None


def island_named(message: str) -> list[tuple[str, ChoicePlace]]:
    """Multi-airport islands the message names, with their choices."""
    import re

    text = message.casefold()
    found = []
    for key in ISLAND_CHOICES:
        if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text):
            found.append((key, choice_place(key)))
    return found

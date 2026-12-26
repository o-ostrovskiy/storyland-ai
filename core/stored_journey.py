"""A saved Library journey as the input of an expand (storyland-ai-private#176).

An expand reads a composed journey from its session. A reader who opens a journey
from the Library has no session, so ``session_journey`` makes the journey the
session needs from what the gateway stored.

It is a working copy. A saved journey can be older than some fields, or carry the
gateway's own (photos, coordinates, a reader's edits); the copy fills in what the
schema requires and leaves the rest out. Nothing here is shown or saved: the answer
of an expand is only the new places, and the caller adds them to its own journey.
"""

from __future__ import annotations

from typing import Optional

from core.extraction import validate_trip_itinerary

#: What a request may hold. Every stop's name goes into the researcher's prompt.
MAX_CITIES = 30
MAX_STOPS = 300

_STOP_FIELDS = (
    "name", "type", "reason", "address", "filming_scene", "screen_claim", "time_of_day", "notes",
    "match_type", "grounding_source", "book_hook",
)
_STOP_DEFAULTS = {"type": "landmark", "reason": "", "time_of_day": "afternoon"}


class UnusableJourney(ValueError):
    """The stored journey has nothing an expand can add to. The text says why."""


def _text(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def session_journey(stored: dict) -> dict:
    """A valid itinerary with the stored cities and stops, in their order."""
    cities = []
    for city in stored.get("cities") if isinstance(stored.get("cities"), list) else []:
        if not isinstance(city, dict) or not _text(city.get("name")):
            continue
        stops = []
        for stop in city.get("stops") if isinstance(city.get("stops"), list) else []:
            if not isinstance(stop, dict) or not _text(stop.get("name")):
                continue
            kept = {f: stop[f] for f in _STOP_FIELDS if isinstance(stop.get(f), str) and stop[f].strip()}
            stops.append({**_STOP_DEFAULTS, **kept, "name": _text(stop["name"])})
        days = city.get("days_suggested")
        cities.append({
            "name": _text(city["name"]),
            "country": _text(city.get("country")),
            "days_suggested": min(7, max(1, days)) if isinstance(days, int) else 1,
            "overview": city["overview"] if isinstance(city.get("overview"), str) else "",
            "stops": stops,
        })
    if not cities:
        raise UnusableJourney("the itinerary has no city with a name")
    if len(cities) > MAX_CITIES or sum(len(c["stops"]) for c in cities) > MAX_STOPS:
        raise UnusableJourney(f"the itinerary holds more than {MAX_CITIES} cities or {MAX_STOPS} stops")
    summary = stored.get("summary_text")
    journey: Optional[dict] = validate_trip_itinerary(
        {"cities": cities, "summary_text": summary if isinstance(summary, str) else ""}
    )
    if journey is None:
        raise UnusableJourney("the itinerary does not have the shape of a journey")
    return journey

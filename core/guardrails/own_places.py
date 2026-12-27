"""A book with no places of its own gets no journey (storyland-ai-private#119).

A fantasy novel, or a collection of essays, may name no place that a reader can visit.
The research then finds only the author's life, and the journey was built from it: one
stop called "Birthplace" for a fantasy, the offices of an essay collection's editor, a
shop that sells the memoir. Olga's rule of 2026-12-26: say plainly that the book has no
such places. A journey is still built for a place that a source calls the book's model or
inspiration (the research labels it ``model``) and for the author's house museum. The
author's workplaces, shops that sell the book and places of author talks are never stops.

``keep_regions_with_places`` applies the rule to the region options. With no region left,
the run ends as NoRegions and the site shows "No places found". ``drop_author_errands``
applies it to the finished journey of any book.

Both act only on what the research says plainly. A city without a role, a place without a
label, or a researcher that never searched keeps the journey as it was.
"""

import re
from typing import Iterable, List, Optional, Tuple

from common.logging import get_logger
from core.guardrails.filming_places import _is_city, _is_named_in, _is_place, _is_there, _label, _parts, _places
from core.guardrails.region_cities import as_data, strings
from core.guardrails.screen_claims import _drop_stops
from core.route_backfill import names_match

logger = get_logger("storyland.guardrails.own_places")

#: Labels of places that are about the book or only share its mood, not places of the book.
_NOT_ITS_OWN = frozenset({"experience", "mood_only", "suggested for atmosphere"})
_MUSEUM = re.compile(r"\bmuseum\b", re.IGNORECASE)
_HOME = re.compile(
    r"\b(?:house|home|birthplace|cottage|apartment|flat|villa|manor|parsonage|farm|estate|residence|"
    r"casa|maison|haus)\b|[’']s house\b",
    re.IGNORECASE,
)
_WORK = re.compile(
    r"\b(?:work ?place|employer|offices?|universit(?:y|ies)|colleges?|institutes?|academy|faculty|"
    r"publish(?:er|ing)|newspaper|book ?(?:store|shop)|shop|event|venue|talk|signing)\b",
    re.IGNORECASE,
)
#: An author site of one of these kinds is a sight, whatever else its type says.
_SIGHT = re.compile(
    r"\b(?:museum|house|home|birthplace|grave|tomb|cemetery|statue|monument|memorial|plaque)\b", re.IGNORECASE
)
_ERRAND = re.compile(
    r"\b(?:carries|sells|stocks)\b[^.]*\b(?:book|memoir|novel|copies)\b"
    r"|\bauthor (?:talk|event|reading|signing|appearance)s?\b"
    r"|\bbook (?:talk|signing|launch|tour)s?\b",
    re.IGNORECASE,
)


def _own_places(landmarks: Iterable[dict]) -> List[dict]:
    return [m for m in landmarks if _label(m.get("landmark_type")) not in _NOT_ITS_OWN]


def _is_house_museum(site: dict) -> bool:
    text = f"{site.get('name') or ''} {site.get('type') or ''}"
    return bool(_MUSEUM.search(text) and _HOME.search(text))


def has_no_places_of_its_own(payloads: Iterable[object]) -> bool:
    """Did the research look, and find only the author's life?

    Every city it found is there for the author alone, no landmark is a place of the book,
    and the book's own locations name none of those cities.
    """
    payloads = list(payloads)
    cities = _places(payloads, "cities")
    if not cities or any(_label(c.get("city_role")) != "author" for c in cities):
        return False
    if _own_places(_places(payloads, "landmarks")):
        return False
    settings: List[str] = []
    for payload in payloads:
        data = as_data(payload)
        if isinstance(data, dict):
            settings += strings(data.get("primary_locations") or [])
    return not any(_is_named_in(c.get("name"), settings) for c in cities)


def keep_regions_with_places(
    region_analysis: Optional[dict], payloads: Iterable[object]
) -> Tuple[Optional[dict], int]:
    """``(region_analysis, dropped)`` for a book: with no places of its own, only the regions
    that hold the author's house museum stay. ``payloads`` is the searched research. Returns
    the same object when nothing goes, and never mutates it."""
    payloads = list(payloads)
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list) or not regions or not has_no_places_of_its_own(payloads):
        return region_analysis, 0
    towns = [t for s in _places(payloads, "author_sites") if _is_house_museum(s) for t in _parts(s.get("city"))[:1]]
    kept = [
        r for r in regions
        if isinstance(r, dict) and any(
            _is_city(c.get("name"), town) for c in r.get("cities") or [] if isinstance(c, dict) for town in towns
        )
    ]
    dropped = len(regions) - len(kept)
    if not dropped:
        return region_analysis, 0
    logger.info("book_regions_dropped", dropped=dropped, kept=len(kept), reason="no_places_of_its_own")
    return {**region_analysis, "regions": kept}, dropped


def drop_author_errands(itinerary: Optional[dict], payloads: Iterable[object], author: str = "") -> Optional[dict]:
    """Drop the author's workplaces, shops that sell the book and places of author talks.

    A place of the book itself always stays, and so does a workplace where the research says
    that something was written. A book with no places of its own keeps only the author's house
    museum. Mutates and returns ``itinerary``; a city that this empties goes with its stops.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    payloads = list(payloads)
    own = _own_places(_places(payloads, "landmarks"))
    sites = _places(payloads, "author_sites")
    work = [
        s for s in sites
        if _WORK.search(str(s.get("type") or "")) and not _SIGHT.search(str(s.get("type") or "")) and not s.get("written_here")
    ]
    museums = [s for s in sites if _is_house_museum(s)] if has_no_places_of_its_own(payloads) else None
    town_of = {
        id(stop): city.get("name")
        for city in itinerary.get("cities") or [] if isinstance(city, dict)
        for stop in city.get("stops") or []
    }

    def goes(stop: object) -> bool:
        if not isinstance(stop, dict):
            return False
        town, name = town_of.get(id(stop)), stop.get("name")
        ignore = (*author.split(), *str(town or "").split())
        if any(names_match(name, place.get("name"), ignore) for place in own):
            return False
        if museums is not None:
            return not any(names_match(name, m.get("name"), str(town or "").split()) for m in museums)
        if any(_is_place(name, s.get("name"), ignore) and _is_there(stop, town, s) for s in work):
            return True
        return bool(_ERRAND.search(f"{stop.get('reason') or ''} {stop.get('book_hook') or ''}"))

    dropped = _drop_stops(itinerary, "itinerary", goes)
    if dropped:
        logger.info("author_errand_stops_dropped", dropped=dropped)
    return itinerary

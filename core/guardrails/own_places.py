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
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Tuple

from common.logging import get_logger
from core.guardrails.filming_places import _is_city, _is_named_in, _is_place, _is_there, _label, _parts, _places
from core.guardrails.region_cities import _has_a_place_outside_towns, as_data, strings, words
from core.guardrails.screen_claims import _drop_stops
from core.route_backfill import names_match

logger = get_logger("storyland.guardrails.own_places")

#: Labels of places that are about the book or only share its mood, not places of the book.
_NOT_ITS_OWN = frozenset({"experience", "mood_only", "suggested for atmosphere"})
#: City roles that say "the story does not go here".
_NO_SETTING = frozenset({"author", "filmed_only"})
_ROLES = _NO_SETTING | {"setting"}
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


#: Names of one city that share too few letters for the check below.
_OTHER_NAMES = frozenset({frozenset({"koln", "cologne"}), frozenset({"wien", "vienna"}), frozenset({"den haag", "the hague"})})


def _is_other_name(a: object, b: object) -> bool:
    """May two names be one city, as Munich and München are? It guesses, so it only protects."""
    one, other = (" ".join(w for w in words(x) if not w.isdigit()) for x in (a, b))  # "Praha 1"
    if not one or not other:
        return False
    return frozenset({one, other}) in _OTHER_NAMES or (
        one[0] == other[0] and SequenceMatcher(None, one, other).ratio() >= 0.5
    )


def _may_hold(city: dict, place: dict) -> bool:
    """May ``place`` be in this city? Its town, its address or its region says so, or its town
    is written in another way. For protecting a city, never for a claim."""
    name = city.get("name")
    return (
        _holds({"cities": [city]}, place)
        or _is_named_in(name, [str(place.get(key) or "") for key in ("city", "address", "region")])
        or any(_is_other_name(name, town) for town in _parts(place.get("city"))[:1])
    )


def _is_errand(site: dict) -> bool:
    """The author's workplace, a shop or the place of a talk, where nothing was written."""
    kind = str(site.get("type") or "")
    return bool(_WORK.search(kind)) and not _SIGHT.search(kind) and not site.get("written_here")


def has_no_places_of_its_own(payloads: Iterable[object], unverified: Iterable[object] = ()) -> bool:
    """Did the research look, and find no place of the book, nor of a film of it?

    A city alone is not enough, whatever its role: one that only hosts a screen production
    (Vancouver for Threshing Day), one that the context of an essay collection names because its
    author works there, or a setting where nobody found a place (ai-private#163). A setting
    where the author lived or wrote has a place.
    """
    payloads, unverified = list(payloads), list(unverified)
    every = [*payloads, *unverified]
    if _own_places(_places(every, "landmarks")) or not _knows_every_role(payloads, _ROLES):
        return False
    settings = [c for c in _places(payloads, "cities") if _label(c.get("city_role")) == "setting"]
    sites = [s for s in _places(every, "author_sites") if not _is_errand(s)]
    return not any(_may_hold(city, site) for city in settings for site in sites)


def _looked_for_places(payloads: Iterable[object]) -> bool:
    """Did the researcher of the book's places search? No answer from it is not the answer
    "there are none" (Codex on ai#404)."""
    return any(isinstance(data, dict) and isinstance(data.get("landmarks"), list) for data in map(as_data, payloads))


def _knows_every_role(payloads: List[object], roles: frozenset) -> bool:
    """Has each city that the research found one of ``roles``? A city with no role: not sure."""
    cities = _places(payloads, "cities")
    return _looked_for_places(payloads) and bool(cities) and all(_label(c.get("city_role")) in roles for c in cities)


def _book_locations(payloads: List[object]) -> List[str]:
    contexts = [data for data in map(as_data, payloads) if isinstance(data, dict)]
    return [text for data in contexts for text in strings(data.get("primary_locations") or [])]


def _region_cities(region: object) -> List[str]:
    cities = region.get("cities") if isinstance(region, dict) else None
    return [c["name"] for c in cities or [] if isinstance(c, dict) and isinstance(c.get("name"), str)]


def _names_a_city(region: object, texts: List[str]) -> bool:
    return any(_is_named_in(name, texts) for name in _region_cities(region))


def _holds(region: object, place: dict) -> bool:
    """Is ``place`` in this travel region? "Washington, D.C." is one name and "Tampere, Finland"
    is two, so both readings count. A trail or a lake has a region and no city."""
    towns = [place.get("city"), *_parts(place.get("city"))[:1]]
    if not place.get("city"):
        towns += _parts(place.get("region"))
    return any(_is_city(name, town) for name in _region_cities(region) for town in towns) or (
        isinstance(region, dict) and _has_a_place_outside_towns(region, [place])
    )


def keep_regions_with_places(
    region_analysis: Optional[dict], payloads: Iterable[object], unverified: Iterable[object] = ()
) -> Tuple[Optional[dict], int]:
    """``(region_analysis, dropped)`` for a book. With no setting, or with no place found in one,
    only the regions stay that hold a place of the book, such as its model, or the author's house
    museum: Zermatt stays for A Court of Splintered Harmony, and the region of its author's
    college goes. ``payloads`` is the searched research; ``unverified``, written without a
    search, can only protect a region. The same object when nothing goes; never mutates it."""
    payloads, unverified = list(payloads), list(unverified)
    every = [*payloads, *unverified]
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list) or not regions:
        return region_analysis, 0
    own = _own_places(_places(every, "landmarks"))
    if not (_knows_every_role(payloads, _NO_SETTING) if own else has_no_places_of_its_own(payloads, unverified)):
        return region_analysis, 0
    to_visit = [*own, *(s for s in _places(every, "author_sites") if _is_house_museum(s))]
    named = _book_locations(every) if own else []
    kept = [r for r in regions if _names_a_city(r, named) or any(_holds(r, place) for place in to_visit)]
    dropped = len(regions) - len(kept)
    # A place to visit that no region is known to hold: not sure whose it is, so nothing goes.
    if not dropped or not all(any(_holds(r, place) for r in regions) for place in to_visit):
        return region_analysis, 0
    logger.info("book_regions_dropped", dropped=dropped, kept=len(kept), reason="only_the_authors_life")
    return {**region_analysis, "regions": kept}, dropped


def drop_author_errands(
    itinerary: Optional[dict], payloads: Iterable[object], author: str = "", unverified: Iterable[object] = ()
) -> Optional[dict]:
    """Drop the author's workplaces, shops that sell the book and places of author talks.

    A place of the book itself always stays, and so does a workplace where the research says
    that something was written. A book with no places of its own keeps only the author's house
    museum. ``unverified``, written without a search, can only protect a stop. Mutates and
    returns ``itinerary``; a city that this empties goes with its stops.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    payloads, every = list(payloads), [*payloads, *unverified]
    own = _own_places(_places(every, "landmarks"))
    sites = _places(payloads, "author_sites")
    work = [s for s in sites if _is_errand(s)]
    museums = None
    if has_no_places_of_its_own(payloads, every):
        museums = [s for s in _places(every, "author_sites") if _is_house_museum(s)]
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

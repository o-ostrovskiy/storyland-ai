"""A region holds only cities that the discovery found (storyland-ai-private#47).

The region analyzer groups the discovered cities with its own knowledge of the
world, and nothing checked its list. A city no researcher named could be offered
to the reader as part of the book's world, and then be saved and replayed.

A city stays when one of this discovery's outputs names it: the city list, a
landmark, an author site or the book's context. Names are compared as whole
words, without case and accents, and a longer or shorter form of the same name
counts ("New York" and "New York City").

A city that no output names may still be a found one under another name: Firenze
is Florence, Kyiv is Kiev, 東京 is Tokyo, and nothing here holds all such pairs. So
it is taken out only when that is ruled out:

* every found city that could be it (one with the same country, or with no known
  country) already has its own place in a region; and
* another city of its region stays. **A region is never dropped.**

It is also kept when its region holds a place outside any town (a region and no city):
the analyzer may name the gateway town next to it. Every city that is kept without a
match is logged (``region_city_unmatched_kept``, ``region_gateway_city_kept``).

The check can only take a city out. It adds none and marks none as found. It runs on a
fresh discovery and again on every saved one.
"""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, Iterator, List, Optional

from common.logging import get_logger
from models.place_key import resolve_country_name, transliterate

logger = get_logger("storyland.guardrails.region_cities")

_SAME_WORD = {"st": "saint", "ste": "saint", "mt": "mount", "ft": "fort"}


def words(text: object) -> List[str]:
    """Lowercase words with no accents: "Saint-Malo" -> saint, malo; "St. Ives" -> saint, ives."""
    if not isinstance(text, str):
        return []
    decomposed = unicodedata.normalize("NFKD", transliterate(text).casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return [_SAME_WORD.get(w, w) for w in re.findall(r"\w+", re.sub(r"['’]", "", plain))]


def holds(text: List[str], phrase: List[str]) -> bool:
    """Do the words of ``phrase`` stand in ``text`` side by side?"""
    n = len(phrase)
    return bool(n) and any(text[i : i + n] == phrase for i in range(len(text) - n + 1))


def as_data(value: object) -> object:
    """A payload as data; ADK may leave one in session state as a JSON string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def strings(value: object) -> Iterator[str]:
    """Every text in a payload, however deep."""
    value = as_data(value)
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def _entries(payload: object, field: str) -> List[dict]:
    data = as_data(payload)
    items = data.get(field) if isinstance(data, dict) else None
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def _is_named(city: List[str], texts: List[List[str]], town_names: List[List[str]]) -> bool:
    if any(holds(text, city) for text in texts):
        return True
    joined = " ".join(city)
    return any(
        holds(city, town) or SequenceMatcher(None, joined, " ".join(town)).ratio() >= 0.85
        for town in town_names
    )


def _has_a_place_outside_towns(region: dict, landmarks: Iterable[dict]) -> bool:
    """Does a landmark with a region and no city belong to this travel region?"""
    own = set(words(region.get("region_name"))) | set(words(region.get("admin_area")))
    own -= {"the", "and", "of", "region", "area", "usa", "uk"}
    return any(
        not words(mark.get("city")) and own & set(words(mark.get("region"))) for mark in landmarks
    )


def _found_cities(payloads: List[object]) -> List[tuple]:
    """``(words of the name, country code or None)`` of every city the discovery found."""
    found = [(words(e.get("name")), resolve_country_name(e.get("country"))) for p in payloads for e in _entries(p, "cities")]
    for payload in payloads:
        context = as_data(payload)
        for field in ("primary_locations", "story_locations", "filming_locations"):
            for place in (context.get(field) if isinstance(context, dict) else None) or []:
                parts = [p.strip() for p in place.split(",")] if isinstance(place, str) else [""]
                if resolve_country_name(parts[0]) is None:  # "Italy" is no city
                    found.append((words(parts[0]), resolve_country_name(parts[-1])))
    listed = [name for name, _country in found]
    for payload in payloads:
        for entry in (*_entries(payload, "landmarks"), *_entries(payload, "author_sites")):
            name = words(entry.get("city"))
            if name and name not in listed:
                listed.append(name)
                found.append((name, None))
    return [f for f in found if f[0]]


def keep_discovered_cities(region_analysis: Optional[dict], payloads: Iterable[object]) -> Optional[dict]:
    """The analysis without the cities that are surely not the discovery's.

    Returns the very same object when nothing has to go, so an unchanged region is
    sent on byte for byte. Never mutates its input, and never drops a region.
    """
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list) or not regions:
        return region_analysis
    payloads = list(payloads)
    texts = [words(text) for payload in payloads for text in strings(payload)]
    if not any(texts):
        return region_analysis  # nothing to compare with, so nothing can be called unfound
    landmarks = [e for p in payloads for e in _entries(p, "landmarks")]
    found = _found_cities(payloads)
    towns = [name for name, _country in found]

    offered = [
        words(c.get("name")) for r in regions if isinstance(r, dict)
        for c in (r.get("cities") if isinstance(r.get("cities"), list) else []) if isinstance(c, dict)
    ]
    # Found cities that no region offers under the name we know.
    unplaced = [country for name, country in found if not any(_is_named(o, [], [name]) for o in offered if o)]

    def may_be_a_found_city(city: dict) -> bool:
        country = resolve_country_name(city.get("country"))
        return any(country is None or other is None or other == country for other in unplaced)

    out, removed = [], []
    for region in regions:
        cities = region.get("cities") if isinstance(region, dict) else None
        unnamed = [
            c for c in (cities if isinstance(cities, list) else [])
            if isinstance(c, dict) and words(c.get("name")) and not _is_named(words(c["name"]), texts, towns)
        ]
        if not unnamed:
            out.append(region)
            continue
        if _has_a_place_outside_towns(region, landmarks):
            logger.info("region_gateway_city_kept", count=len(unnamed), cities=[c["name"] for c in unnamed])
            out.append(region)
            continue
        gone = [c for c in unnamed if not may_be_a_found_city(c)]
        if len(gone) == len(cities):
            gone = []
        if left := [c["name"] for c in unnamed if c not in gone]:
            logger.warning("region_city_unmatched_kept", count=len(left), cities=left)
        removed += [c["name"] for c in gone]
        out.append(_without(region, [c for c in cities if c not in gone], gone) if gone else region)

    if not removed:
        return region_analysis
    logger.warning("region_cities_dropped", count=len(removed), cities=removed)
    return {**region_analysis, "regions": out}


def _without(region: dict, kept: List[dict], gone: List[dict]) -> dict:
    out = {**region, "cities": kept}
    anchor = words(region.get("primary_locality"))
    if anchor and any(words(c["name"]) == anchor for c in gone):
        # The anchor is the region's identity, so it goes with its city. A region
        # with no identity cannot be matched with another book's, which is safe.
        for field in ("primary_locality", "admin_area", "place_key"):
            if field in out:
                out[field] = None
    return out

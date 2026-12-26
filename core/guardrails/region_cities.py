"""A region holds only cities that the discovery found (storyland-ai-private#47).

The region analyzer groups the discovered cities with its own knowledge of the
world, and nothing checked its list. A city no researcher named could be offered
to the reader as part of the book's world, and then be saved and replayed.

A city stays when one of this discovery's outputs names it: the city list, a
landmark, an author site or the book's context. Names are compared as whole
words, without case and accents, and a longer or shorter form of the same name
counts ("New York" and "New York City"), because a lost real city costs a reader
more than this check saves. The check can only take a city out. It adds none and
marks none as found.

Two cases are kept on purpose:

* **A gateway town.** A place outside any town has a region and no city, and the
  analyzer may name the town next to it. When the region holds such a place, a
  city we cannot find is kept and logged.
* **Everything would go.** Then the names differ in form, or the outputs are
  broken; the list is left as it is and a warning is logged.

It runs on a fresh discovery and again on every saved one.
"""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, Iterator, List, Optional

from common.logging import get_logger
from models.place_key import transliterate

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


def keep_discovered_cities(region_analysis: Optional[dict], payloads: Iterable[object]) -> Optional[dict]:
    """The analysis without the cities, and the regions, that no payload names.

    Returns the very same object when nothing has to go, so an unchanged region is
    sent on byte for byte. Never mutates its input.
    """
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list) or not regions:
        return region_analysis
    payloads = list(payloads)
    texts = [words(text) for payload in payloads for text in strings(payload)]
    if not any(texts):
        return region_analysis  # nothing to compare with, so nothing can be called unfound
    landmarks = [e for p in payloads for e in _entries(p, "landmarks")]
    towns = [words(e.get("name")) for p in payloads for e in _entries(p, "cities")]
    towns += [words(e.get("city")) for p in payloads for e in _entries(p, "author_sites")]
    towns = [t for t in towns + [words(m.get("city")) for m in landmarks] if t]

    kept_regions, removed = [], []
    for region in regions:
        cities = region.get("cities") if isinstance(region, dict) else None
        if not isinstance(cities, list) or not cities:
            kept_regions.append(region)
            continue
        unnamed = [
            c for c in cities
            if isinstance(c, dict) and words(c.get("name")) and not _is_named(words(c["name"]), texts, towns)
        ]
        if unnamed and _has_a_place_outside_towns(region, landmarks):
            logger.info("region_gateway_city_kept", count=len(unnamed), cities=[c["name"] for c in unnamed])
            unnamed = []
        if not unnamed:
            kept_regions.append(region)
            continue
        removed += [c["name"] for c in unnamed]
        kept = [c for c in cities if c not in unnamed]
        if kept:
            kept_regions.append(_without(region, kept, unnamed))

    if not removed:
        return region_analysis
    if not kept_regions:
        logger.warning("region_cities_all_unfound", count=len(removed), cities=removed)
        return region_analysis
    logger.warning(
        "region_cities_dropped",
        count=len(removed), cities=removed, dropped=len(regions) - len(kept_regions), kept=len(kept_regions),
    )
    return {**region_analysis, "regions": kept_regions}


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

"""Journey text and stops after the guards change the journey (QA 2026-12-10).

Two fixes that keep a composed journey consistent with itself:

* ``drop_removed_city_mentions`` (item 97). The screen guards can drop a whole
  town (Goulburn, a town-only stop), but the composer's headline and summary
  still named it: "Follow the filming locations of the 2013 adaptation across
  Sydney and Goulburn." The town is taken out of "X and Y" / "X, Y" lists; a
  sentence that still names it after that is dropped, unless it is the only
  sentence (the text is never emptied).
* ``merge_same_address_stops`` (item 99). The Master and Margarita listed The
  Bad Apartment (10 Bolshaya Sadovaya Street, Apt. 50) and the Mikhail
  Bulgakov Museum (10 Bolshaya Sadovaya Street) as two stops in one city: one
  building. Stops in one city whose street address is the same once a flat or
  unit part is removed become one stop. Only an address that starts with a
  house number counts: two stops on "Red Square, Moscow" are two places.
"""

import re
from typing import Iterable, List, Optional

from common.logging import get_logger

logger = get_logger("storyland.guardrails.journey_text")

_TEXT_KEYS = ("headline", "summary_text")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_UNIT = re.compile(r"^(?:apt\.?|apartment|flat|suite|unit|room|kv\.?|кв\.?|#)\s*[\w-]+$", re.IGNORECASE)
_HOUSE_NUMBER = re.compile(r"^\d+[a-z]?(?:[-/]\d+)?\s+\D", re.IGNORECASE)
_STRENGTH = {"literal": 4, "historical": 3, "thematic": 2, "vibe": 1}


def _without_city(text: str, name: str) -> str:
    n = re.escape(name)
    for pattern in (
        rf",?\s+and\s+{n}\b",  # "Sydney and Goulburn" -> "Sydney"
        rf"\b{n}\s+and\s+",  # "Goulburn and Sydney" -> "Sydney"
        rf",\s*{n}\b(?=\s*(?:,|and\b))",  # "A, Goulburn, and B" -> "A, and B"
    ):
        text = re.sub(pattern, " " if pattern.endswith("\\s+") else "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()


def drop_removed_city_mentions(itinerary: Optional[dict], removed_names: Iterable[str]) -> Optional[dict]:
    """Take removed towns out of the headline and the summary; mutates and returns it."""
    names = [n for n in removed_names if isinstance(n, str) and n.strip()]
    if not isinstance(itinerary, dict) or not names:
        return itinerary
    changed = 0
    for key in _TEXT_KEYS:
        text = itinerary.get(key)
        if not isinstance(text, str):
            continue
        new = text
        for name in names:
            new = _without_city(new, name.strip())
            mention = re.compile(rf"\b{re.escape(name.strip())}\b", re.IGNORECASE)
            sentences = _SENTENCE.split(new)
            kept = [s for s in sentences if not mention.search(s)]
            if kept and len(kept) < len(sentences):
                new = " ".join(kept)
        if new != text:
            itinerary[key] = new
            changed += 1
    if changed:
        logger.info("journey_text_removed_city_dropped", fields=changed)
    return itinerary


def _address_key(address: object) -> Optional[str]:
    if not isinstance(address, str):
        return None
    parts = [p.strip() for p in address.split(",") if p.strip() and not _UNIT.match(p.strip())]
    if not parts or not _HOUSE_NUMBER.match(parts[0]):
        return None
    return " ".join(re.sub(r"[^\w\s]", " ", ", ".join(parts).casefold()).split())


def merge_same_address_stops(itinerary: Optional[dict]) -> Optional[dict]:
    """Make one stop of the stops in one city that share a street address; mutates and returns it."""
    if not isinstance(itinerary, dict):
        return itinerary
    merged = 0
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict) or not isinstance(city.get("stops"), list):
            continue
        kept: List[dict] = []
        by_key: dict = {}
        for stop in city["stops"]:
            key = _address_key(stop.get("address")) if isinstance(stop, dict) else None
            if key is None or key not in by_key:
                kept.append(stop)
                if key is not None:
                    by_key[key] = len(kept) - 1
                continue
            first = kept[by_key[key]]
            stronger, other = (
                (stop, first)
                if _STRENGTH.get(stop.get("match_type"), 0) > _STRENGTH.get(first.get("match_type"), 0)
                else (first, stop)
            )
            a, b = str(stronger.get("name") or "").strip(), str(other.get("name") or "").strip()
            if b and b.casefold() not in a.casefold() and a.casefold() not in b.casefold():
                stronger["name"] = f"{a} ({b})"
            kept[by_key[key]] = stronger
            merged += 1
        city["stops"] = kept
    if merged:
        logger.info("same_address_stops_merged", merged=merged)
    return itinerary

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


def _strength(stop: dict) -> int:
    """A film's linked place gives way: where a scene was also shot, the stop is "Filmed here" (ai-private#140)."""
    return -1 if stop.get("screen_claim") == "linked" else _STRENGTH.get(stop.get("match_type"), 0)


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
                if _strength(stop) > _strength(first)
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


def drop_town_only_book_stops(itinerary: Optional[dict], landmark_discovery: object = None) -> Optional[dict]:
    """Drop a book stop that is only its own town's name, unless the book names it.

    The Library regeneration (services#378, 2026-12-10) gave 17 such stops:
    "Bakewell" in Bakewell, "Matlock" in Matlock. A stop is a place to visit; a
    town is the city heading above it. But some books' own places are whole
    towns (Aracataca, Ithaca, Njal's farm at Hlidarendi), so a stop whose name
    matches a place the landmark research labels ``in_book`` or ``model`` stays.
    A city this empties goes with it. Films and series have their own rule
    (``screen_claims.drop_town_only_screen_stops``). Mutates and returns it.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    from core.route_backfill import _landmarks, names_match

    labels = {"in_book", "mentioned in book", "model"}
    book_places = [
        lm.get("name")
        for lm in _landmarks(landmark_discovery)
        if str(lm.get("landmark_type") or "").strip().lower() in labels and lm.get("name")
    ]

    def town_only(stop: object, town: str) -> bool:
        if not isinstance(stop, dict) or not isinstance(stop.get("name"), str):
            return False
        if _town_key(stop["name"]) != town:
            return False
        return not any(names_match(stop["name"], place) for place in book_places)

    dropped = 0
    kept_cities = []
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict) or not isinstance(city.get("stops"), list):
            kept_cities.append(city)
            continue
        town = _town_key(city.get("name"))
        kept = [s for s in city["stops"] if not (town and town_only(s, town))]
        dropped += len(city["stops"]) - len(kept)
        city["stops"] = kept
        if kept or not town:
            kept_cities.append(city)
    if dropped:
        itinerary["cities"] = kept_cities
        logger.info("book_town_only_stops_dropped", dropped=dropped, reason="no_named_spot")
    return itinerary


# Words that turn a town's name into no particular spot: "Goulburn filming
# area", "Blue Mountains filming locations" (QA 2026-12-10 on the Library
# regeneration), "Bakewell town centre", "the Matlock area".
_AREA_SUFFIX = re.compile(
    r"(?:\s+(?:filming|shooting|film|location|locations|area|areas|region|district|surroundings|"
    r"environs|outskirts|countryside|town|city|village|centre|center|downtown|old town))+$"
)


def town_key(text: object) -> str:
    """A place name reduced to the town it names, or to itself: "Goulburn
    filming area" and "Goulburn" give the same key, "Goulburn Gaol" does not."""
    if not isinstance(text, str):
        return ""
    head = text.split(",")[0]
    words = " ".join(re.sub(r"[^\w\s]", " ", head.casefold()).split())
    words = re.sub(r"^the\s+", "", words)
    return _AREA_SUFFIX.sub("", words).strip()


_town_key = town_key


# A working hospital, psychiatric unit, clinic or care home is not a place to
# send visitors (QA 2026-12-10: the regenerated Great Gatsby film listed the
# "Rivendell Child, Adolescent and Family Unit", a working children's
# psychiatric unit used as a filming location). A former one, or one that is
# now a museum or ruin, is a place to visit and stays. "Hospital" alone is not
# matched: many are historic places a book names (Hospital de la Santa Creu).
_CARE = re.compile(
    r"\b(?:psychiatric|mental health|adolescent (?:and family )?unit|family unit|clinic|"
    r"care home|nursing home|aged care|hospice|rehabilitation|rehab centre|medical cent(?:re|er))\b",
    re.IGNORECASE,
)
_NO_LONGER = re.compile(r"\b(?:former|old|museum|historic|ruins?|heritage|abandoned)\b", re.IGNORECASE)


def drop_care_facility_stops(itinerary: Optional[dict]) -> Optional[dict]:
    """Drop a stop that is a working medical or care facility; mutates and returns it.

    Every kind of work. A city this empties goes with it."""
    if not isinstance(itinerary, dict):
        return itinerary
    dropped = 0
    kept_cities = []
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict) or not isinstance(city.get("stops"), list):
            kept_cities.append(city)
            continue
        kept = [
            s for s in city["stops"]
            if not (isinstance(s, dict) and isinstance(s.get("name"), str)
                    and _CARE.search(s["name"]) and not _NO_LONGER.search(s["name"]))
        ]
        dropped += len(city["stops"]) - len(kept)
        had = bool(city["stops"])
        city["stops"] = kept
        if kept or not had:
            kept_cities.append(city)
    if dropped:
        itinerary["cities"] = kept_cities
        logger.info("care_facility_stops_dropped", dropped=dropped)
    return itinerary

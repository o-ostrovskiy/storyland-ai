"""Put back the book's own places the composer left out (storyland-ai-private#108).

Prompt v9 tells the composer to keep every ``in_book`` and ``model`` landmark
of a city it composes and to add days instead of dropping places. Measured on
2026-12-08, flash-lite ignores that: it stops at 4-9 stops per city, and 25 of
26 in-book places lost on the way to the route were dropped by the composer
from cities it was composing (Hatchards in Mrs Dalloway's London, Jinbocho in
Norwegian Wood's Tokyo, Santa Maria del Mar in The Shadow of the Wind's
Barcelona).

``backfill_book_places`` is the deterministic guarantee. After compose, every
discovery landmark labeled ``in_book`` or ``model`` whose city is one of the
route's cities and that no stop on the route already names is appended to
that city as a stop built only from the discovery record (name, address,
connection line). Then that city's ``days_suggested`` grows to fit the
reader's pace, capped at 7 like ``CityPlan``. Nothing is removed or reordered:
mood stops stay where the composer put them.

Matching is deliberately tolerant, so a place the composer kept under a
slightly different name is not added twice ("Els 4 Gats" for "Els Quatre
Gats", "Basilica of Santa Maria del Mar"). It compares names and their aliases
only, never addresses (#110 hit a false match on "Tibidabo" inside an
address), and it ignores generic words such as "Santa", "Street" or "House"
and the author's name, so "Santa Maria del Mar" never matches "Carrer de Santa
Anna". When it is unsure it errs toward "already there": a missed backfill is
the status quo, while a duplicate stop is a visible defect.

**A place outside any town** (a trailhead, a stop on a route) has a ``region`` and
no ``city``. One fixed rule places it (ai-private#45), so the same input always
gives the same journey:

1. it belongs to the one discovered travel region that shares the most place
   words with its ``region`` ("Sierra Nevada, California"); two regions that share
   equally many are a tie, and then it belongs to none;
2. when the reader chose that region, it goes to the route city its own address or
   region names, else to the region's principal town, else to the first route city
   of that region;
3. its address stays its own. It never says that the place is in that town.

``with_gateway_towns`` gives the composer the same placement before it writes
(prompt v20), so the backfill is left with the places that it dropped.
"""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Tuple

from common.logging import get_logger

logger = get_logger("storyland.core.route_backfill")

BACKFILL_EVENT = "route_book_places_backfilled"
BACKFILL_SOURCE = "backfilled"

#: v8 labels that mean "a scene of the book happens here" (plus the pre-v8
#: spelling, so a cached older payload is treated the same way).
_BOOK_LABELS = {"in_book": "literal", "mentioned in book": "literal", "model": "historical"}

#: Stops per day by pace, the upper end of the composer prompt's pace rules
#: ("relaxed": 2-3, "moderate": 3-4, "fast-paced": 5+).
_STOPS_PER_DAY = {"relaxed": 3, "moderate": 4, "fast-paced": 5}
_DEFAULT_STOPS_PER_DAY = _STOPS_PER_DAY["moderate"]
MAX_DAYS = 7  # CityPlan.days_suggested le=7

_STOPWORDS = frozenset(
    "the a an of and at in on to for by from with "
    "la le les l el els los las lo del dels de des du d da das do dos di della dello delle "
    "y i e et und der die das den dem zu am im an ao na no".split()
)
#: Words that name a kind of place, not a place. Two names that share only
#: these ("Santa", "Street", "House") are not the same place.
_GENERIC = frozenset(
    """
    saint st ste sainte santa santo sant san sao holy
    street str strasse road rd avenue ave lane ln alley way boulevard blvd
    square sq place plaza placa piazza platz praca carrer calle rue via viale vicolo
    avinguda avenida passeig paseo cours quai embankment canal
    house home building residence apartment apartments flat maison casa haus dom
    fountain fontaine fuente fontana
    church cathedral basilica chapel abbey monastery convent temple
    museum museu museo musee musei gallery
    park parc parque garden gardens jardin jardi jardins giardino
    bridge pont ponte puente most
    hotel cafe caffe bar pub restaurant tavern inn bookshop bookstore books shop store
    library biblioteca bibliotheque station market mercat mercado palace palau palacio palazzo
    castle castell castillo tower torre gate monument memorial statue cemetery cementiri
    old new great little former historic city centre center district quarter
    site area neighbourhood neighborhood intersection prototype model original formerly historically now
    """.split()
)
_PARENS = re.compile(r"\(([^)]*)\)")
_SPLIT_ALIASES = re.compile(r"\s+/\s+|;|\s+[–—-]\s+|,")
_CLAUSE_BREAK = re.compile(
    r";\s|\s[–—]\s|,\s(?=(?:where|while|when|before|after|and then|then|as|until|which|who|unable)\b)"
)


def _fold(text: object) -> str:
    """Lowercase ASCII words: accents dropped, apostrophes removed, punctuation to spaces."""
    if not isinstance(text, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    ascii_text = re.sub(r"[’'`´]", "", ascii_text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", ascii_text).split())


def _aliases(name: object) -> List[str]:
    """The name, the name without its bracketed part, each bracketed part, and each
    part around " / ", ";", a dash or a comma: "Herzen House (Griboyedov House)"
    -> herzen house griboyedov house, herzen house, griboyedov house."""
    if not isinstance(name, str) or not name.strip():
        return []
    raw = [name, _PARENS.sub(" ", name), *_PARENS.findall(name)]
    for piece in list(raw):
        raw.extend(_SPLIT_ALIASES.split(piece))
    out: List[str] = []
    for item in raw:
        folded = _fold(item)
        if folded and folded not in out:
            out.append(folded)
    return out


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 4 and token.endswith("s") else token


def _distinctive(alias: str, ignore: frozenset) -> frozenset:
    return frozenset(
        _stem(t) for t in alias.split()
        if t not in _STOPWORDS and t not in _GENERIC and t not in ignore and not t.isdigit()
    )


def _token_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:  # "reial"/"real", "dostoevsky"/"dostoyevsky"
        return SequenceMatcher(None, a, b).ratio() >= 0.8
    return False


def _overlap(a: frozenset, b: frozenset) -> int:
    return sum(1 for x in a if any(_token_equal(x, y) for y in b))


def names_match(a: object, b: object, ignore: Iterable[str] = ()) -> bool:
    """True when two place names plausibly name the same place.

    Equal aliases match. Otherwise every distinctive word (no stopwords,
    generic place words or ``ignore`` words such as the author's name) of the
    shorter alias must appear, allowing a near spelling, in the other.
    """
    ignore_set = frozenset(_fold(w) for w in ignore if _fold(w))
    aliases_a, aliases_b = _aliases(a), _aliases(b)
    if any(re.search("[a-z]", x) for x in set(aliases_a) & set(aliases_b)):
        return True
    for x in aliases_a:
        tx = _distinctive(x, ignore_set)
        if not tx:
            continue
        for y in aliases_b:
            ty = _distinctive(y, ignore_set)
            if not ty:
                continue
            # Every distinctive word of the shorter name must be in the other:
            # "Waseda University" and "The University of Tokyo" share a word
            # but are two places.
            if _overlap(tx, ty) >= min(len(tx), len(ty)):
                return True
    return False


def _city_key(name: object) -> frozenset:
    words = _fold(name).replace("st ", "saint ").split()
    return frozenset(w for w in words if w not in {"city", "of"})


def _same_city(a: object, b: object) -> bool:
    ka, kb = _city_key(a), _city_key(b)
    return bool(ka and kb) and (ka <= kb or kb <= ka)


def _hook_from(connection: str) -> Optional[str]:
    """A short "In the book" line from the connection sentence, or None.

    The whole sentence when it is 12 words or fewer; otherwise the part before
    a clause that starts with a joining word (", where", ", while", "; ") when
    that part has 3-12 words. A bare comma is never a cut point: "inside the
    colossal, hollow plaster model" would become "inside the colossal."
    """
    text = connection.strip()
    if not text:
        return None
    if len(text.split()) <= 12:
        return text
    head = _CLAUSE_BREAK.split(text, maxsplit=1)[0].strip().rstrip(".")
    if head != text.rstrip(".") and 3 <= len(head.split()) <= 12:
        return head + "."
    return None


def _address_for(landmark: dict, city: dict) -> str:
    address = (landmark.get("address") or "").strip()
    city_name = (city.get("name") or "").strip()
    if not address:
        parts = [landmark.get("name"), city_name, city.get("country")]
        return ", ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
    if city_name and _fold(city_name) not in _fold(address):
        return f"{address}, {city_name}"
    return address


#: Words of a region's name that say nothing about where it is.
_REGION_FILLER = _STOPWORDS | frozenset(
    "region area country coast central north south east west northern southern eastern western upper lower "
    "usa us united states uk kingdom section".split()
)


def _place_words(*texts: object) -> frozenset:
    return frozenset(w for t in texts for w in _fold(t).split()) - _REGION_FILLER


def _region_for(landmark: dict, regions: List[dict]) -> Optional[dict]:
    """The one travel region a place outside any town belongs to, or None."""
    wanted = _place_words(landmark.get("region"), landmark.get("address"))
    scored = []
    for region in regions:
        towns = [c.get("name") for c in region.get("cities") or [] if isinstance(c, dict)]
        shared = wanted & _place_words(region.get("region_name"), region.get("admin_area"), *towns)
        scored.append((len(shared), region))
    best = max((score for score, _ in scored), default=0)
    winners = [region for score, region in scored if score == best]
    return winners[0] if best and len(winners) == 1 else None


def _gateway_city(landmark: dict, cities: List[dict], regions: List[dict], selected: List[dict]) -> Optional[dict]:
    """The route city that a place outside any town is filed under, or None."""
    if (landmark.get("city") or "").strip() or not (landmark.get("region") or "").strip():
        return None
    region = _region_for(landmark, regions or selected)
    if region is None or region.get("region_id") not in {r.get("region_id") for r in selected}:
        return None
    towns = [c.get("name") for c in region.get("cities") or [] if isinstance(c, dict)]
    own = [c for c in cities if any(_same_city(c.get("name"), t) for t in towns)]
    if not own and len(selected) == 1:
        own = cities  # the composer may name the gateway town itself
    where = f" {_fold(landmark.get('address'))} {_fold(landmark.get('region'))} "
    named = [c for c in own if f" {_fold(c.get('name'))} " in where]
    anchor = [c for c in own if _same_city(c.get("name"), region.get("primary_locality"))]
    return next(iter(named or anchor or own), None)


def _own_address(landmark: dict) -> str:
    """Where a place outside any town is, in its own words: never the town it is filed under."""
    address = (landmark.get("address") or "").strip() or landmark["name"].strip()
    region = landmark["region"].strip()
    return address if _fold(region) in _fold(address) else f"{address}, {region}"


def _stop_from(landmark: dict, city: dict, match_type: str) -> dict:
    connection = (landmark.get("connection") or "").strip()
    return {
        "name": landmark["name"].strip(),
        "type": "landmark",
        "reason": connection,
        "address": _address_for(landmark, city) if (landmark.get("city") or "").strip() else _own_address(landmark),
        "time_of_day": "afternoon",
        "source": BACKFILL_SOURCE,
        "match_type": match_type,
        "grounding_source": None,
        "book_hook": _hook_from(connection),
        "highlights": [],
    }


def _stops_per_day(preferences: Optional[dict]) -> int:
    pace = (preferences or {}).get("preferred_pace") if isinstance(preferences, dict) else None
    return _STOPS_PER_DAY.get(pace, _DEFAULT_STOPS_PER_DAY)


def _landmarks(landmark_discovery: object) -> List[dict]:
    if isinstance(landmark_discovery, dict):
        items = landmark_discovery.get("landmarks") or []
    else:
        items = getattr(landmark_discovery, "landmarks", None) or []
    out = []
    for item in items:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if isinstance(item, dict):
            out.append(item)
    return out


def with_gateway_towns(landmark_discovery: object, regions: Optional[List[dict]], selected_regions: Optional[List[dict]]) -> object:
    """The landmark payload in which each place outside any town names its ``gateway_town``.

    The composer is sent this one. A landmark with a city is never touched, and one
    that the rule cannot place stays as it is. Returns the same object when nothing
    is added; never mutates its input.
    """
    selected = [r for r in selected_regions or [] if isinstance(r, dict)]
    towns = [c for r in selected for c in r.get("cities") or [] if isinstance(c, dict) and c.get("name")]
    marks = landmark_discovery.get("landmarks") if isinstance(landmark_discovery, dict) else None
    if not towns or not isinstance(marks, list):
        return landmark_discovery
    known = [r for r in regions or [] if isinstance(r, dict)]
    out = []
    for mark in marks:
        town = _gateway_city(mark, towns, known, selected) if isinstance(mark, dict) else None
        out.append({**mark, "gateway_town": town["name"]} if town else mark)
    if all(a is b for a, b in zip(out, marks)):
        return landmark_discovery
    return {**landmark_discovery, "landmarks": out}


def backfill_book_places(
    itinerary_dict: Optional[dict],
    landmark_discovery: object,
    preferences: Optional[dict] = None,
    author: str = "",
    regions: Optional[List[dict]] = None,
    selected_regions: Optional[List[dict]] = None,
) -> Tuple[Optional[dict], int]:
    """Append every missing ``in_book``/``model`` landmark of a route city; return (itinerary, count).

    Mutates and returns ``itinerary_dict``. A no-op (count 0) when there is no
    itinerary or no labeled landmark. ``regions`` (all the discovery offered) and
    ``selected_regions`` place a landmark that has no city; without them it is
    left out, as before. Only the cities that got a stop have
    their ``days_suggested`` re-balanced.
    """
    if not isinstance(itinerary_dict, dict):
        return itinerary_dict, 0
    cities = [c for c in itinerary_dict.get("cities") or [] if isinstance(c, dict)]
    landmarks = _landmarks(landmark_discovery)
    if not cities or not landmarks:
        return itinerary_dict, 0

    ignore = tuple(_fold(author).split())
    per_day = _stops_per_day(preferences)
    regions = [r for r in regions or [] if isinstance(r, dict)]
    selected = [r for r in selected_regions or [] if isinstance(r, dict)]
    added_by_city: dict = {}
    for landmark in landmarks:
        match_type = _BOOK_LABELS.get(str(landmark.get("landmark_type") or "").strip().lower())
        name = landmark.get("name")
        if match_type is None or not isinstance(name, str) or not name.strip():
            continue
        if not (landmark.get("connection") or "").strip():
            continue
        city = next((c for c in cities if _same_city(landmark.get("city"), c.get("name"))), None)
        if city is None:
            city = _gateway_city(landmark, cities, regions, selected)
        if city is None:
            continue  # its city is not on this route, or nothing says where it belongs
        if names_match(name, city.get("name")) or _same_city(name, city.get("name")):
            continue  # the "place" is the town itself ("Mariánské Lázně" in Marianske Lazne)
        on_route = (
            s.get("name") for c in cities for s in c.get("stops") or [] if isinstance(s, dict)
        )
        if any(names_match(name, existing, ignore) for existing in on_route):
            continue
        city.setdefault("stops", []).append(_stop_from(landmark, city, match_type))
        added_by_city.setdefault(city.get("name"), []).append(name.strip())

    for city in cities:
        if city.get("name") not in added_by_city:
            continue
        needed = math.ceil(len(city.get("stops") or []) / per_day)
        try:
            current = int(city.get("days_suggested") or 1)
        except (TypeError, ValueError):
            current = 1
        city["days_suggested"] = min(MAX_DAYS, max(current, needed))

    count = sum(len(v) for v in added_by_city.values())
    if count:
        logger.info(
            BACKFILL_EVENT,
            backfilled=count,
            by_city={k: len(v) for k, v in added_by_city.items()},
            places=[p for v in added_by_city.values() for p in v],
        )
    return itinerary_dict, count

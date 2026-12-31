"""A film's places outside any town (storyland-ai-private#193).

A mountain or a lake has no town, so the region step lists it as a "city" of its own, and the
composer gives it a heading with its own name. ``drop_town_only_screen_stops`` then took the stop
for a whole town given as a stop and removed it; Brokeback Mountain's Kananaskis Country lost all
seven of its places, and the reader got an error.

Two rules, for films and series only:

* Such a place is a stop. It needs the word of a landmark researcher that searched: a landmark with
  a region and no city. Villages come that way too (Great Neck, Sands Point), so its name also has to
  say what it is (a lake, a falls, a park), and the city research must not list it as a town.
* Two or more of them that lie in the region that the reader chose share one heading, the region's
  name. Seven stops along one road are two days, not seven.
"""

import re
from typing import List, Optional, Tuple

from common.logging import get_logger
from core.guardrails.city_days import fit_days_to_stops
from core.guardrails.journey_text import town_key
from core.guardrails.region_cities import _entries
from core.guardrails.screen_claims import SCREEN_WORK_KINDS
from models.place_key import resolve_country_name

logger = get_logger("storyland.guardrails.places_outside_towns")

#: Words that say what a place is. "Point", "beach", "valley" and "bay" are left out: Sands Point and
#: Long Beach are towns. So is Salt Lake City, whatever its name holds.
_NATURE = re.compile(
    r"\b(?:lakes?|loch|lough|falls|waterfall|creek|river|canyon|gorge|mt|mount|mountains?|peak|summit|range|glacier|volcano"
    r"|desert|dunes?|salt\s+flats?|chott|national\s+park|state\s+park|provincial\s+park|national\s+forest|nature\s+reserve"
    r"|wilderness|caves?)\b",
    re.IGNORECASE,
)
_SETTLEMENT = re.compile(r"\b(?:city|town|village|township|borough)\b", re.IGNORECASE)


def stops_outside_towns(
    itinerary: Optional[dict], work_kind: object, landmark_discovery: object, city_discovery: object
) -> List[Tuple[dict, str]]:
    """The stops under a heading of their own name that are places, not towns, each with its region.

    ``landmark_discovery`` is None when nobody searched; then there are none. The caller passes the
    stops to ``drop_town_only_screen_stops`` and the pairs to ``group_places_of_the_region``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(itinerary, dict):
        return []
    towns = {town_key(c.get("name")) for c in _entries(city_discovery, "cities")}
    regions = {}
    for mark in _entries(landmark_discovery, "landmarks"):
        name, region = str(mark.get("name") or ""), str(mark.get("region") or "").strip()
        if region and not str(mark.get("city") or "").strip() and _NATURE.search(name) and not _SETTLEMENT.search(name):
            regions[town_key(name)] = region
    return [
        (stop, regions[key])
        for city in itinerary.get("cities") or [] if isinstance(city, dict)
        for stop in city.get("stops") or [] if isinstance(stop, dict)
        if (key := town_key(stop.get("name"))) and key == town_key(city.get("name")) and key in regions and key not in towns
    ]


def group_places_of_the_region(
    itinerary: Optional[dict], places: List[Tuple[dict, str]], selected_regions: object
) -> Optional[dict]:
    """Put the chosen region's places, each alone under its heading, under one; mutates and returns ``itinerary``.

    Runs after every check that drops a stop, so that a place that went is not counted.
    """
    if not places or not isinstance(itinerary, dict):
        return itinerary
    for region in [r for r in selected_regions or [] if isinstance(r, dict)]:
        heading = str(region.get("region_name") or "").split(",")[0].strip()
        # "Wyoming" says nothing about how near its parks are to each other.
        if town_key(heading) == town_key(region.get("admin_area")) or resolve_country_name(heading):
            continue
        inside = [
            city for city in itinerary.get("cities") or []
            if heading and isinstance(city, dict) and len(city.get("stops") or []) == 1
            and any(stop is city["stops"][0] and town_key(heading) in map(town_key, where.split(",")) for stop, where in places)
        ]
        alone = [city["stops"][0] for city in inside]
        # The composer may have a section for the region already: a second one would share its name.
        first = next(
            (c for c in itinerary.get("cities") or [] if isinstance(c, dict) and town_key(c.get("name")) == town_key(heading)
             and not any(c is city for city in inside)), None,
        )
        if first is not None and alone:
            first["stops"] = [*(first.get("stops") or []), *alone]
        elif len(inside) >= 2:
            first = inside[0]
            # The first place's own text would be wrong over all of them.
            first.update(name=heading, overview=str(region.get("highlights") or "").strip(), overview_highlights=[], stops=alone)
        else:
            continue
        itinerary["cities"] = [c for c in itinerary["cities"] if c is first or not any(c is other for other in inside)]
        logger.info("places_outside_towns_grouped", region=heading, stops=len(first["stops"]))
    return fit_days_to_stops(itinerary)

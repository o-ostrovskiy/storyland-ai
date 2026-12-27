"""A city where the research found no place is named, not filled (storyland-ai-private#163).

*The Glass Room* passes through Paris, Geneva and Zurich, and nobody found a place of the book
there. The composer still filled them with Café de Flore and the Jet d'Eau: 9 of the 15 stops of
that route. Olga's rule of 2026-12-26: such a city leaves the route and one line names it, "The
story also passes through Paris, but we found no exact places there."

- ``keep_regions_with_researched_places``: a region option of such cities alone is not offered.
- ``drop_cities_without_places``: the same for a city of the finished journey.
- ``passing_line``: the line, for the cities that the research calls a setting.

Books only. A city stays when anything ties it to the research: a place of the book, of the
author or of a film, a stop with the name of one, or a stop whose claim passed the grounding
check, or when its role is not known. When the researcher of the places did not search, nothing is dropped and nothing is said.
"""

from typing import Iterable, List, Optional, Tuple

from common.logging import get_logger
from core.guardrails.filming_places import _is_city, _is_filming, _is_named_in, _label, _places
from core.guardrails.own_places import _holds, _looked_for_places
from core.guardrails.region_cities import _entries
from core.route_backfill import names_match
from models.place_key import resolve_country_name

logger = get_logger("storyland.guardrails.cities_without_places")

_MOOD = frozenset({"mood_only", "suggested for atmosphere"})
_STRONG = ("literal", "historical")
_STORY_ROLES = frozenset({"setting", "filmed_only"})
_ROLES = _STORY_ROLES | {"author"}
#: More names than this make a list, not a line.
_MAX_NAMES = 4


def _researched(payloads: Iterable[object]) -> List[dict]:
    payloads = list(payloads)
    marks = [m for m in _places(payloads, "landmarks") if _label(m.get("landmark_type")) not in _MOOD]
    return marks + _places(payloads, "author_sites")


def _role(city: dict, found: List[dict]) -> str:
    """The role the research gave this city, or "". Cambridge in England is not Cambridge in the
    United States: when both name a country, it has to be the same one."""
    country = resolve_country_name(city.get("country"))
    roles = {
        _label(other.get("city_role")) for other in found
        if _is_city(city.get("name"), other.get("name"))
        and (country is None or resolve_country_name(other.get("country")) in (None, country))
    }
    role = roles.pop() if len(roles) == 1 else ""
    return role if role in _ROLES else ""


def _in_a_city_of_its_own(places: List[dict], found: List[dict]) -> bool:
    """Is there a place in a town that the city list does not name? It may be one of them under
    another name (München for Munich), and then "no places there" would be false."""
    return any(
        place.get("city") and not any(
            _holds({"cities": [city]}, place)
            or _is_named_in(city.get("name"), [str(place.get(key) or "") for key in ("city", "address", "region")])
            for city in found
        )
        for place in places
    )


def keep_regions_with_researched_places(
    region_analysis: Optional[dict], payloads: Iterable[object], unverified: Iterable[object] = ()
) -> Tuple[Optional[dict], int]:
    """``(region_analysis, dropped)`` without the regions that hold no researched place.

    A region goes only when the research calls each of its cities a setting or a filming city: the
    towns of the author's life (Joyce's Trieste) are not this rule's. ``unverified``, written
    without a search, can only protect a region. When a place outside towns lies in no known
    region, or no region holds a place, nothing goes. The same object when nothing changes;
    never mutates it.
    """
    payloads = list(payloads)
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list) or not _looked_for_places(payloads):
        return region_analysis, 0
    places = _researched([*payloads, *unverified])
    found = _places(payloads, "cities")

    def goes(region: object) -> bool:
        cities = _entries(region, "cities")
        return bool(cities) and all(_role(c, found) in _STORY_ROLES for c in cities) and not any(
            _holds(region, place) for place in places
        )

    kept = [r for r in regions if not goes(r)]
    dropped = len(regions) - len(kept)
    homeless = any(not place.get("city") and not any(_holds(r, place) for r in regions) for place in places)
    if not kept or not dropped or homeless or _in_a_city_of_its_own(places, found):
        return region_analysis, 0
    logger.info("regions_without_places_dropped", dropped=dropped, kept=len(kept))
    return {**region_analysis, "regions": kept}, dropped


def drop_cities_without_places(
    itinerary: Optional[dict], payloads: Iterable[object], unverified: Iterable[object] = ()
) -> Optional[dict]:
    """The journey without the cities that nothing ties to the research. Mutates and returns it.
    Runs after the grounding check, so a ``literal`` stop has its evidence. Never empties a journey."""
    payloads = list(payloads)
    cities = itinerary.get("cities") if isinstance(itinerary, dict) else None
    if not isinstance(cities, list) or not _looked_for_places(payloads):
        return itinerary
    places, found = _researched([*payloads, *unverified]), _places(payloads, "cities")

    def stays(city: object) -> bool:
        if not isinstance(city, dict) or not _role(city, found):
            return True
        stops = [s for s in city.get("stops") or [] if isinstance(s, dict)]
        town = str(city.get("name") or "").split()
        return (
            any(s.get("match_type") in _STRONG or _is_filming(s) for s in stops)
            or any(_holds({"cities": [city]}, place) for place in places)
            or any(names_match(s.get("name"), place.get("name"), town) for s in stops for place in places)
        )

    kept = [c for c in cities if stays(c)]
    if kept and len(kept) < len(cities) and not _in_a_city_of_its_own(places, found):
        itinerary["cities"] = kept
        logger.info("cities_without_places_dropped", dropped=len(cities) - len(kept), kept=len(kept))
    return itinerary


def passing_line(itinerary: Optional[dict], payloads: Iterable[object], unverified: Iterable[object] = ()) -> Optional[str]:
    """The line that names the cities of the story with no researched place, or None."""
    payloads = list(payloads)
    if not isinstance(itinerary, dict) or not _looked_for_places(payloads):
        return None
    places = _researched([*payloads, *unverified])
    on_route = [c.get("name") for c in itinerary.get("cities") or [] if isinstance(c, dict)]
    names: List[str] = []
    found = _places(payloads, "cities")
    if _in_a_city_of_its_own(places, found):
        return None
    for city in found:
        name = city.get("name")
        if (
            _label(city.get("city_role")) == "setting" and isinstance(name, str) and name.strip()
            and not any(_is_city(name, other) for other in (*on_route, *names))
            and not any(_holds({"cities": [city]}, place) for place in places)
        ):
            names.append(name.strip())
    if not names or len(names) > _MAX_NAMES:
        return None
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"The story also passes through {listed}, but we found no exact places there."

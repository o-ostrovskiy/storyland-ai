"""Put the page behind a place on the stop that names it (storyland-ai-private#9).

A stop's source line answers one question: how do we know this place is really in
the book? The composer fills it with its own words ("Chapter 4"), so the page's link
almost never shows. The research store already keeps, for each place, the web pages
that Gemini ties to the passage naming it (``PlaceEntity.sources``, ADR #52).

After composition, and after every guard, each ``literal`` or ``historical`` stop is
matched with the saved place of the same work that it names, and gets that place's
best-supported page. The rules, all of them against a wrong link:

* The names must be the same name (case, accents, a leading article and a bracketed
  second name aside), and neither the towns nor the countries may differ. A similar
  name is no match, and a place of that name in a same-named town of another country
  is none either. A country that is not known is no difference, unless the research
  names that town in two countries: then both countries must be known.
* A stop with no such place, or whose place has no page of its own, keeps the line it
  has. It never gets a page of another place, or of "the same researcher".
* ``thematic`` and ``vibe`` stops get none: they claim no link to the book, and a
  source line would look like one.

It runs after the guards because they read a source line as evidence: a link added
before them would hold up a claim that nothing checked.

The links are Google's redirect addresses. Google's pages do not say how long they
work, so a link from an old search is not used (``max_age_days``).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set

from common.logging import get_logger
from core.route_backfill import _PARENS, _city_key, _fold, _same_city
from models.place_key import resolve_country_name
from models.research import PlaceEntity

logger = get_logger("storyland.core.source_links")

_CLAIMS_THE_BOOK = ("literal", "historical")
_PLACE_KINDS = ("landmark", "author_site")
_ARTICLES = ("the ", "a ", "an ")


def _names(name: object) -> Set[str]:
    """"The Herzen House (Griboyedov House)" -> herzen house griboyedov house, herzen house, griboyedov house."""
    if not isinstance(name, str):
        return set()
    out = set()
    for text in (name, _PARENS.sub(" ", name), *_PARENS.findall(name)):
        folded = _fold(text)
        for article in _ARTICLES:
            folded = folded.removeprefix(article)
        if folded:
            out.add(folded)
    return out


def _link(place: PlaceEntity, oldest: datetime) -> Optional[str]:
    """The place's best-supported page, or None. ``sources`` is ordered by support."""
    try:
        found = datetime.fromisoformat(place.found_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if found.tzinfo is None or found < oldest:
        return None
    return next((s.uri for s in place.sources if s.uri.startswith(("https://", "http://"))), None)


def _another_country(a: object, b: object) -> bool:
    """Both countries are known and they differ. "England" and "United Kingdom" are one country."""
    one, other = resolve_country_name(a), resolve_country_name(b)
    return one is not None and other is not None and one != other


def _town_key(city: object) -> frozenset:
    """The town's own name: "London, Ontario" and "London (Ontario)" are London."""
    return _city_key(re.split(r"[,(]", str(city or ""))[0])


def _in_two_countries(city: object, places: Iterable[PlaceEntity]) -> bool:
    """The research names towns of this name in more than one country. "London, Ontario" is a
    London; East London is not, though ``_same_city`` takes it for one."""
    town = _town_key(city)
    found = {resolve_country_name(p.country) for p in places if p.kind == "city" and town and _town_key(p.city) == town}
    return len(found - {None}) > 1


def _is_the_place(
    place: PlaceEntity, names: Set[str], city: object, country: object, in_doubt: bool, towns: Set[frozenset]
) -> bool:
    """``in_doubt``: the research knows this town's name in two countries. ``towns``: every town it names."""
    if place.kind not in _PLACE_KINDS or not names & _names(place.name):
        return False
    # City Hall in London, United Kingdom is not City Hall in London, Canada.
    if _another_country(place.country, country):
        return False
    # With two Londons in the research, a missing country leaves open which one is meant.
    if in_doubt and None in (resolve_country_name(place.country), resolve_country_name(country)):
        return False
    # York and New York, when the research names both, are two towns to it.
    if _town_key(place.city) != _town_key(city) and {_town_key(place.city), _town_key(city)} <= towns:
        return False
    # Unknown on either side is no contradiction: a trailhead has no town.
    return not place.city or not _fold(city) or _same_city(place.city, city)


def attach_source_links(
    itinerary: dict, places: Iterable[PlaceEntity], max_age_days: int, now: Optional[datetime] = None
) -> int:
    """Write the links into ``itinerary``'s stops; returns how many got one."""
    places = list(places)
    oldest = (now or datetime.now(timezone.utc)) - timedelta(days=max_age_days)
    attached = claims = 0
    towns = {_town_key(p.city) for p in places if p.kind == "city" and p.city}
    for city in itinerary.get("cities") or []:
        name, country = city.get("name"), city.get("country")
        in_doubt = _in_two_countries(name, places)
        for stop in city.get("stops") or []:
            if stop.get("match_type") not in _CLAIMS_THE_BOOK:
                continue
            claims += 1
            names = _names(stop.get("name"))
            links: List[str] = [
                link for place in places
                if _is_the_place(place, names, name, country, in_doubt, towns) and (link := _link(place, oldest))
            ]
            if links:
                stop["grounding_source"] = links[0]
                attached += 1
    logger.info("source_links_attached", count=attached, total=claims)
    return attached

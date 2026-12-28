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
  is none either.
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
from urllib.parse import urlsplit

from common.logging import get_logger
from core.guardrails.city_days import fit_days_to_stops
from core.guardrails.journey_text import drop_removed_city_mentions
from core.guardrails.linked_places import LINKED, MAX_LINKED
from core.route_backfill import _PARENS, _fold, _same_city
from models.place_key import resolve_country_name
from models.research import PlaceEntity, ResearchSource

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


def _is_the_place(place: PlaceEntity, names: Set[str], city: object, country: object = None) -> bool:
    if place.kind not in _PLACE_KINDS or not names & _names(place.name):
        return False
    # City Hall in London, United Kingdom is not City Hall in London, Canada.
    if _another_country(place.country, country):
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
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or []:
            if stop.get("match_type") not in _CLAIMS_THE_BOOK:
                continue
            claims += 1
            names = _names(stop.get("name"))
            links: List[str] = [
                link for place in places
                if _is_the_place(place, names, city.get("name"), city.get("country")) and (link := _link(place, oldest))
            ]
            if links:
                stop["grounding_source"] = links[0]
                attached += 1
    logger.info("source_links_attached", count=attached, total=claims)
    return attached


#: Pages that anyone can write, and shops that sell visits: no source for a link between a
#: place and a film (Olga, 2026-12-26: "each needs a reliable source").
_NO_SOURCE = (
    "reddit.com", "quora.com", "pinterest.com", "facebook.com", "instagram.com", "tiktok.com", "youtube.com", "x.com",
    "twitter.com", "threads.net", "tumblr.com", "medium.com", "substack.com", "blogspot.com", "wordpress.com", "fandom.com",
    "wikia.com", "tripadvisor.com", "yelp.com", "booking.com", "getyourguide.com", "viator.com", "airial.travel",
)


def _domain(page: ResearchSource) -> Optional[str]:
    """The page's site. Google gives it as the title ("nationalgeographic.com"), because the address is its
    redirect. A page with another title is known by its own address; behind a redirect it is not known."""
    text = page.title.strip().lower()
    if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", text):
        text = (urlsplit(page.uri).hostname or "").lower()
        if text.endswith("google.com"):
            return None
    return text.removeprefix("www.") or None


def _publisher(domain: str, said: object) -> str:
    """The name to print beside the link, always one that belongs to the linked page.

    ``said`` is the name in the journey ("National Geographic"). It is used only when it is
    the site's own name, in words or in initials (The Atlanta Journal-Constitution, ajc.com):
    "Time" is not nytimes.com. Otherwise the site is named as it is.
    """
    small = ("the", "a", "an", "of", "and")
    names = [w for w in _fold(said).split() if w not in small] if isinstance(said, str) else []
    for label in domain.replace("-", "").split(".")[:-1] if names else []:
        rest = label
        for word in sorted(names, key=len, reverse=True):
            rest = rest.replace(word, " ", 1) if word in rest else "?"
        if set(rest.split()) <= set(small) or (len(names) > 1 and label == "".join(w[0] for w in names)):
            return said.strip()
    return domain


def _source_of(stop: dict, city: dict, places: List[PlaceEntity], oldest: datetime) -> Optional[tuple]:
    """``(address, publisher)`` of the page behind a linked stop, or None."""
    names, address = _names(stop.get("name")), _fold(stop.get("address"))
    pages = []
    for place in places:
        # A museum outside the town stands under the town's heading; its address names its own.
        town = place.city if place.city and _fold(place.city) in address else city.get("name")
        # An exhibition in the hotel is no proof that the hotel inspired the film.
        if place.role == stop.get("link_kind") and _is_the_place(place, names, town, city.get("country")) and _link(place, oldest):
            pages += [s for s in place.sources if s.uri.startswith(("https://", "http://"))]
    said = stop.get("source_name")
    named = [
        (page.uri, _publisher(domain, said)) for page in pages
        if (domain := _domain(page)) and not f".{domain}".endswith(tuple("." + end for end in _NO_SOURCE))
    ]
    return next((n for n in named if said and n[1] == said), named[0] if named else None)


def keep_sourced_linked_stops(
    itinerary: dict, places: Iterable[PlaceEntity], max_age_days: int, now: Optional[datetime] = None
) -> dict:
    """Give each linked stop its page and the publisher's name; remove the stops without one,
    and every one after the second (``core/guardrails/linked_places.py``). Mutates and returns it."""
    places = list(places)
    oldest = (now or datetime.now(timezone.utc)) - timedelta(days=max_age_days)
    kept, dropped, cities, emptied = [], [], [], []
    for city in itinerary.get("cities") or []:
        stops = []
        for stop in city.get("stops") or []:
            if stop.get("screen_claim") == LINKED:
                source = _source_of(stop, city, places, oldest) if len(kept) < MAX_LINKED else None
                if source is None:
                    dropped.append(stop.get("name"))
                    continue
                stop["grounding_source"], stop["source_name"] = source
                kept.append(stop.get("name"))
            stops.append(stop)
        if city.get("stops") and not stops:
            emptied.append(city.get("name"))
            continue
        city["stops"] = stops
        cities.append(city)
    if not kept and not dropped:
        return itinerary
    logger.info("linked_stops_sourced", kept=kept, dropped=dropped)
    itinerary["cities"] = cities
    if emptied:
        itinerary = drop_removed_city_mentions(itinerary, emptied)
    return fit_days_to_stops(itinerary) if dropped else itinerary

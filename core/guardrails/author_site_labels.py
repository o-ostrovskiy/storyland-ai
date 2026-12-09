"""An author site or a visitor experience is never "in the book" (QA 2026-12-09).

Rebecca's journey labeled the "Daphne du Maurier Literary Centre" ``literal``,
so the page called a visitor centre "In the book". The book never names it:
it is a place about the author. Discovery already knows that. The creator
researcher lists it under ``author_sites``, or the landmark formatter labels
it ``experience`` (prompt v8). Only the composer's own ``match_type`` lost it.

``cap_literal_on_author_sites`` lowers ``literal`` to ``historical`` (tied to
the book's history or its author) on a book stop whose name matches one of
those places, unless the same stop also matches a place the research labeled
``in_book`` or ``model``. It never raises a label, and it leaves the hook and
the source alone: "Where du Maurier wrote" is true of a historical stop.

Names are compared with ``core.route_backfill.names_match``, the author's own
name ignored, so "Daphne du Maurier Literary Centre" does not match every
place that carries her name.
"""

from typing import List, Optional

from common.logging import get_logger
from core.route_backfill import _landmarks, names_match

logger = get_logger("storyland.guardrails.author_site_labels")

#: v8 landmark labels for places about the book or its author, not in it.
_NOT_IN_BOOK = frozenset({"experience"})
_IN_BOOK = frozenset({"in_book", "mentioned in book", "model"})


def _author_site_names(author_sites: object) -> List[str]:
    if isinstance(author_sites, dict):
        items = author_sites.get("author_sites") or []
    else:
        items = getattr(author_sites, "author_sites", None) or []
    names = []
    for item in items:
        name = item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
        if isinstance(name, str) and name.strip():
            names.append(name)
    return names


def cap_literal_on_author_sites(
    itinerary: Optional[dict],
    landmark_discovery: object = None,
    author_sites: object = None,
    author: str = "",
) -> Optional[dict]:
    """Lower ``literal`` to ``historical`` on stops that are author sites or experiences.

    Book journeys only; the caller skips films and series (their stops carry
    a screen claim instead). Mutates and returns ``itinerary``.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    landmarks = _landmarks(landmark_discovery)
    label = lambda lm: str(lm.get("landmark_type") or "").strip().lower()  # noqa: E731
    about = _author_site_names(author_sites) + [
        lm.get("name") for lm in landmarks if label(lm) in _NOT_IN_BOOK and lm.get("name")
    ]
    if not about:
        return itinerary
    in_book = [lm.get("name") for lm in landmarks if label(lm) in _IN_BOOK and lm.get("name")]
    ignore = tuple(author.split()) if isinstance(author, str) else ()
    capped = 0
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        for stop in city.get("stops") or []:
            if not isinstance(stop, dict) or stop.get("match_type") != "literal":
                continue
            name = stop.get("name")
            if not any(names_match(name, other, ignore) for other in about):
                continue
            if any(names_match(name, other, ignore) for other in in_book):
                continue
            stop["match_type"] = "historical"
            capped += 1
    if capped:
        logger.info("author_site_literal_capped", capped=capped, reason="author_site_or_experience")
    return itinerary

"""Places linked to a film or a series (storyland-ai-private#140).

A film journey has two kinds of stop: a scene was shot here, or the story happens here.
Olga added a third on 2026-12-26, with one label on the page ("Linked to the film"): a
place that inspired the work or its look, or a museum or an exhibition about it. Her rules:

* at most two in a journey, both kinds together;
* each one has a source, and the page links it;
* never the director's home or workplace;
* a place where scenes were also shot stays "Filmed here".

``settle_linked_stops`` runs first of the film checks. It takes the claim from the label of
a researcher that searched, never from the composer alone. ``keep_sourced_linked_stops``
(``core/source_links.py``) runs last: it needs the saved pages, and a stop without one goes.
"""

import re
from typing import Iterable, List, Optional

from common.logging import get_logger
from core.guardrails.filming_places import _entries, _is_place, _is_there, _label
from core.guardrails.screen_claims import SCREEN_WORK_KINDS, _stops

logger = get_logger("storyland.guardrails.linked_places")

LINKED = "linked"
#: The researcher's label, kept on the stop as ``link_kind``. The page draws one label for
#: both; the kind is stored so that two labels would need no new research. ``link_work`` says
#: "film" or "series": the label names it, and a saved journey does not always know which.
LINK_KINDS = ("inspired", "fan_place")
MAX_LINKED = 2
#: What code writes on a linked stop beside the claim.
LINKED_FIELDS = ("link_kind", "link_work", "source_name")

_SHOT = ("filmed", "filmed_and_set")
_LIVED = r"(?:was\s+born|were\s+born|grew\s+up|was\s+raised|lived|lives|studied|worked|works|is\s+buried|was\s+buried)"
_OWN_PLACE = r"(?:birthplace|hometown|home|house|apartment|residence|office|workshop|studio|school|grave)"
_ROLE = r"(?:director|filmmaker|film-maker|showrunner|screenwriter|creator)"
#: The stop's own text says that a scene was shot at the place. "Costumes from the series,
#: which was filmed in Belfast" does not.
_SHOT_HERE = re.compile(
    r"\b(?:filmed|shot)\s+(?:here|there|inside|on\s+site|in\s+this|at\s+this)\b"
    r"|\b(?:scenes?|sequences?|episodes?)\s+(?:\w+\s+){0,3}?(?:was|were)\s+(?:filmed|shot)\b"
    r"|\b(?:filming|shooting)\s+location\b|\b(?:stood|stands)\s+in\s+for\b",
    re.IGNORECASE,
)


def _about_the_creators_life(creator: str, *texts: object) -> bool:
    """Is this the creator's home, school or workplace, or the place where they were born?

    "Hitchcock modeled the Bates house on this one" is not: the house is the film's.
    """
    surnames = [n.strip().split()[-1] for n in re.split(r",|&|\band\b", creator or "") if len(n.strip()) > 2]
    who = "(?:" + "|".join([re.escape(n) for n in surnames if len(n) > 2] + [_ROLE]) + ")"
    life = re.compile(
        rf"\b{who}['’]s?\s+(?:\w+\s+){{0,2}}?{_OWN_PLACE}\b"
        rf"|\b{_OWN_PLACE}\s+of\s+(?:the\s+|its\s+)?(?:\w+\s+){{0,2}}?{who}\b"
        rf"|\b{who}\s+(?:himself\s+|herself\s+|once\s+|also\s+)?{_LIVED}\b"
        rf"|\bwhere\s+(?:\w+\s+){{0,3}}?{who}\s+(?:\w+\s+)?{_LIVED}\b",
        re.IGNORECASE,
    )
    return any(isinstance(t, str) and life.search(t) for t in texts)


def without_marks(name: object) -> str:
    """"The FRIENDS™ Experience" without the sign: folded, "™" becomes the letters "tm", and the
    live run of 2026-12-27 lost the exhibition over it."""
    return re.sub(r"[™®©℠]", "", str(name or ""))


def _source_in(connection: object) -> Optional[str]:
    """The source that the research names at the end of its line: "… (National Geographic)"."""
    found = re.search(r"\(([^()]{2,80})\)[\s.]*$", connection) if isinstance(connection, str) else None
    return found.group(1).strip() if found else None


def _has_its_own_evidence(stop: dict) -> bool:
    """A "filmed here" stop with its scene, or a story place with its source: the checks for
    those claims judge it, and a museum's label does not take it away."""
    def filled(key: str) -> bool:
        return isinstance(stop.get(key), str) and bool(stop[key].strip())

    return (stop.get("screen_claim") == "filmed_here" and filled("filming_scene")) or (
        stop.get("screen_claim") == "set_here" and stop.get("match_type") in ("literal", "historical") and filled("grounding_source")
    )


def settle_linked_stops(
    itinerary: Optional[dict],
    work_kind: object,
    landmark_discovery: object,
    author_sites: object = None,
    creator: str = "",
) -> Optional[dict]:
    """Give the claim ``linked`` to the stops that the research labels so, and to no other.

    ``landmark_discovery`` and ``author_sites`` are None when nobody searched; then no stop is
    linked. A stop that loses the claim has none, and ``drop_unclaimed_screen_stops`` removes
    it. A place that the research also calls filmed, or a studio where the work was shot, is
    ``filmed_here`` and needs its scene like any other. No-op for a book. Mutates and returns
    ``itinerary``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(itinerary, dict):
        return itinerary
    from core.source_links import _names  # imports this module

    marks = _entries(landmark_discovery, "landmarks")
    studios = _entries(author_sites, "author_sites")
    linked, refused = [], []
    for city in itinerary.get("cities") or []:
        town = str(city.get("name") or "") if isinstance(city, dict) else ""
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if not isinstance(stop, dict):
                continue

            def here(places: Iterable[dict]) -> List[dict]:
                return [
                    m for m in places
                    if _is_place(without_marks(stop.get("name")), without_marks(m.get("name")), town.split()) and _is_there(stop, town, m)
                ]

            found = here(marks)
            labels = [re.sub(r"[\s-]+", "_", _label(m.get("landmark_type"))) for m in found]
            # The Sherlock Holmes Museum is not a stop called "Sherlock Holmes": for this claim the names are the same.
            mark = next((m for m, k in zip(found, labels) if k in LINK_KINDS and _names(stop.get("name")) & _names(m.get("name"))), None)
            kind = labels[found.index(mark)] if mark else None
            claimed = stop.get("screen_claim") == LINKED
            if kind is None and not claimed:
                continue
            if any(k in _SHOT for k in labels) or here(studios):
                if claimed:
                    scene = next((m.get("connection") for m in found if _label(m.get("landmark_type")) in _SHOT), None)
                    stop.update(screen_claim="filmed_here", filming_scene=stop.get("filming_scene") or scene)
                continue
            if not claimed and ("set" in labels or _has_its_own_evidence(stop)):
                continue
            reason_out = (
                "no_label" if kind is None
                else "creators_life" if _about_the_creators_life(
                    creator, *(stop.get(k) for k in ("name", "reason", "book_hook")),
                    *(m.get(k) for m in found for k in ("name", "connection")),
                )
                else "text_says_filmed" if _SHOT_HERE.search(f"{stop.get('reason') or ''} {stop.get('book_hook') or ''}")
                else None
            )
            if reason_out:
                stop["screen_claim"] = None
                stop.update(match_type="vibe", grounding_source=None)
                refused.append((stop.get("name"), reason_out))
                continue
            said = stop.get("grounding_source")
            stop.update(
                screen_claim=LINKED, link_kind=kind, link_work=work_kind, match_type="vibe", filming_scene=None, grounding_source=None,
                # The composer often leaves the name out; the research has it.
                source_name=_source_in(mark.get("connection"))
                or (said.strip() if isinstance(said, str) and said.strip() and "://" not in said else None),
            )
            if _label(stop.get("type")).replace(" ", "_") == "filming_location":
                stop["type"] = "museum" if kind == "fan_place" else "landmark"
            linked.append(stop.get("name"))
    if linked or refused:
        logger.info("linked_stops_settled", linked=linked, refused=refused)
    return itinerary


def clear_linked_claims(holder: Optional[dict], stops_path: str = "itinerary") -> Optional[dict]:
    """No linked stop where no landmark research stands behind the places: an expansion, an
    outing near the reader. The place stays, without a claim. Mutates and returns ``holder``."""
    for stop in _stops(holder, stops_path):
        if stop.get("screen_claim") == LINKED:
            stop["screen_claim"] = None
    return holder

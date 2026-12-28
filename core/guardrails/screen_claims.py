"""The screen journey's claim guardrail (Movies epic story 4, ai-private#67).

"Set here" is the strong claim on a film or series journey: it says the story
takes place at this spot. A fan notices at once when a place that was only a
filming location is sold as the setting (Dubrovnik is not King's Landing). So a
``set_here`` stop must carry its evidence, the same way a book stop's
``literal``/``historical`` label must (``core.extraction.downgrade_ungrounded_match_types``):

* a ``set_here`` stop is downgraded to the weaker claim, ``filmed_here`` +
  ``vibe`` (its ``grounding_source`` and ``book_hook`` cleared), before any event leaves the service unless it is labelled
  ``literal``/``historical`` **and** carries a ``grounding_source`` (a
  ``vibe``/``thematic`` label, or no label, is no evidence for "set here");
* a ``set_here`` stop that was ``literal``/``historical`` but lost its grounding
  in the book-path downgrade (the cited evidence did not trace to research) is
  downgraded the same way.

Stops are never upgraded. "Filmed here" needs evidence too (ai-private#106):

* a ``filmed_here`` stop with no ``filming_scene`` is **dropped**, the demoted
  ``set_here`` stops above included. The filming scene is the schema's evidence
  slot for that claim; a stop without one has no claim it can honestly carry
  (an original film once got its director's birthplace as "Filmed here");
* a composed stop with no claim is **dropped** too (2026-12-07): a screen
  journey has no unclaimed kind of stop. Expansions are exempt (see ``drop_unclaimed_screen_stops``).

One narrow exception runs first (2026-12-09, ``claim_evidenced_setting_stops``):
an unclaimed stop that already carries the full "set here" evidence (a
``literal``/``historical`` label with a ``grounding_source`` that survived the
book-path check) in a city the context research names as a story location is
given ``set_here``. The Great Gatsby (2013) was filmed in Sydney and is set in
New York; the composer once returned New York's three stops with no claim, and
the whole journey was dropped. A creator's hometown is still dropped: it is
not one of the research's story locations.

An unconfirmed story place stays, with no claim (Olga, 2026-12-15,
``release_unconfirmed_story_stops``): a stop the composer called ``set_here``
in a city of the story, whose evidence did not hold up and which names no
filmed scene, keeps its place as an unclaimed ``vibe`` stop, the way a book's
unconfirmed stop does. Before that it was dropped, and *The Great Gatsby*'s New
York journey came out empty (ai-private#150). Outside the story's cities it is
still dropped.

Its mirror image (``demote_set_here_in_filming_only_cities``): a ``set_here``
stop in a city the research lists only as a filming location, and not as a
city of the story, is downgraded to ``filmed_here``. That is a setting inferred
from a filming location (Ischia stood in for the invented Mongibello in *The
Talented Mr. Ripley*; a live run on 2026-12-09 called its beach "Set here").

Book journeys are untouched here:
``clear_screen_claims_unless_screen_work`` nulls every screen claim on them.
"""

import re
from typing import Iterable, Iterator, List, Optional

from common.logging import get_logger

logger = get_logger("storyland.guardrails.screen_claims")

SCREEN_WORK_KINDS = frozenset({"film", "series"})
_STRONG_MATCH_TYPES = ("literal", "historical")
_WEAKER_CLAIM = "filmed_here"
_WEAKER_MATCH_TYPE = "vibe"
# "linked" since 2026-12-27 (core/guardrails/linked_places.py).
_SCREEN_CLAIMS = ("filmed_here", "set_here", "linked")


def _stops(holder: Optional[dict], stops_path: str) -> Iterator[dict]:
    if not isinstance(holder, dict):
        return
    if stops_path == "expansion":
        candidates = holder.get("places") or []
    else:
        candidates = [
            stop
            for city in holder.get("cities") or []
            if isinstance(city, dict)
            for stop in city.get("stops") or []
        ]
    for stop in candidates:
        if isinstance(stop, dict):
            yield stop


def _demote(stop: dict) -> None:
    stop["screen_claim"] = _WEAKER_CLAIM
    stop["match_type"] = _WEAKER_MATCH_TYPE
    stop["grounding_source"] = None
    # The v7 hook ("Where the king lived") asserts the setting claim that was
    # just rejected, so it goes too, as on the book path
    # (core.extraction.downgrade_ungrounded_match_types).
    if "book_hook" in stop:
        stop["book_hook"] = None


def downgrade_unsupported_set_here_claims(
    holder: Optional[dict], work_kind: object, stops_path: str = "itinerary"
) -> Optional[dict]:
    """Downgrade every ``set_here`` stop that isn't literal/historical with a source.

    ``stops_path`` is ``"itinerary"`` (cities → stops) or ``"expansion"`` (places).
    No-op unless ``work_kind`` is film or series. Mutates and returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS:
        return holder
    downgraded = 0
    for stop in _stops(holder, stops_path):
        if stop.get("screen_claim") == "set_here" and not (
            stop.get("match_type") in _STRONG_MATCH_TYPES
            and (stop.get("grounding_source") or "").strip()
        ):
            _demote(stop)
            downgraded += 1
    if downgraded:
        logger.info("screen_set_here_downgraded", downgraded=downgraded, reason="no_strong_sourced_evidence")
    return holder


def strong_set_here_stops(holder: Optional[dict], work_kind: object) -> List[dict]:
    """The ``set_here`` stops that currently stand on literal/historical evidence.

    Taken before the book-path downgrade so ``demote_set_here_that_lost_grounding``
    can tell which of them that downgrade weakened.
    """
    if work_kind not in SCREEN_WORK_KINDS:
        return []
    return [
        stop
        for stop in _stops(holder, "itinerary")
        if stop.get("screen_claim") == "set_here" and stop.get("match_type") in _STRONG_MATCH_TYPES
    ]


def demote_set_here_that_lost_grounding(stops: List[dict]) -> int:
    """Downgrade the stops from ``strong_set_here_stops`` whose evidence did not hold up."""
    demoted = 0
    for stop in stops:
        if stop.get("screen_claim") == "set_here" and stop.get("match_type") not in _STRONG_MATCH_TYPES:
            _demote(stop)
            demoted += 1
    if demoted:
        logger.info("screen_set_here_downgraded", downgraded=demoted, reason="ungrounded_title")
    return demoted


def drop_filmed_here_without_filming_scene(
    holder: Optional[dict], work_kind: object, stops_path: str = "itinerary"
) -> Optional[dict]:
    """Drop every ``filmed_here`` stop whose ``filming_scene`` is blank (ai-private#106).

    Runs after the ``set_here`` demotions, so a demoted stop that cannot name a
    filmed scene goes too. A city this check leaves with no stops is removed
    with them, so a journey whose every stop was unevidenced has no cities. No-op unless ``work_kind`` is film or
    series. Mutates and returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS:
        return holder
    dropped = _drop_stops(holder, stops_path, _unevidenced_filmed_here)
    if dropped:
        logger.info("screen_filmed_here_dropped", dropped=dropped, reason="no_filming_scene")
    return holder


def set_here_stops(holder: Optional[dict], work_kind: object) -> List[dict]:
    """The stops the composer called ``set_here``, taken before any check runs."""
    if work_kind not in SCREEN_WORK_KINDS:
        return []
    return [s for s in _stops(holder, "itinerary") if s.get("screen_claim") == "set_here"]


def clear_scenes_filmed_elsewhere(
    holder: Optional[dict], work_kind: object, book_context: object
) -> List[dict]:
    """Clear ``filming_scene`` on a ``set_here`` stop nothing was filmed at; return those stops.

    The case (ai-private#155): *The Great Gatsby* (2013) was shot in Sydney, and
    prod said that scenes "were filmed" at the Plaza Hotel and on the Queensboro
    Bridge. The composer had filled ``filming_scene`` on two story places. When
    the research's filming locations are all elsewhere
    (``screen_regions.filmed_elsewhere``), the line is false and goes; the stop
    keeps "set here". Run it before every other check: a demotion reads
    ``filming_scene`` as evidence for "filmed here". The text check
    (``core/journey_rewrite.py``, ``FILMED_CLAIM``) then covers the stop's other
    lines. No-op unless ``work_kind`` is film or series. Mutates ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(holder, dict) or not isinstance(book_context, dict):
        return []
    from core.guardrails.screen_regions import filmed_elsewhere

    filming = book_context.get("filming_locations")
    if not isinstance(filming, list):
        return []
    story_only: List[dict] = []
    cleared = 0
    for city in holder.get("cities") or []:
        for stop in (city.get("stops") or []) if isinstance(city, dict) else []:
            if not isinstance(stop, dict) or stop.get("screen_claim") != "set_here":
                continue
            if not filmed_elsewhere(city, stop, filming):
                continue
            story_only.append(stop)
            if stop.get("filming_scene"):
                stop["filming_scene"] = None
                cleared += 1
    if cleared:
        logger.info("screen_false_scene_cleared", count=cleared, reason="filmed_elsewhere")
    return story_only


def release_unconfirmed_story_stops(
    holder: Optional[dict], work_kind: object, book_context: object, composed_set_here: List[dict]
) -> List[dict]:
    """Keep an unconfirmed story place as a stop with no claim; return those stops.

    ``composed_set_here`` is ``set_here_stops`` from before the checks. A stop
    from it qualifies when a check demoted it to ``filmed_here``, it has no
    ``filming_scene`` (so it would be dropped), and its city is one of the
    research's ``story_locations``. It loses its claim and keeps the ``vibe``
    label with no source, so the site shows it without "Story happens here".
    An invented world has no story city on Earth, so nothing qualifies there.
    Run it before the two drops and pass the result to
    ``drop_unclaimed_screen_stops``. Mutates ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(holder, dict) or not composed_set_here:
        return []
    if isinstance(book_context, dict) and book_context.get("is_fictional_world") is True:
        return []
    from core.guardrails.screen_regions import city_is_story_location, story_location_evidence

    evidence = story_location_evidence(book_context)
    released: List[dict] = []
    for city in holder.get("cities") or []:
        if not isinstance(city, dict) or not city_is_story_location(city, evidence):
            continue
        for stop in city.get("stops") or []:
            if _unevidenced_filmed_here(stop) and any(stop is s for s in composed_set_here):
                stop["screen_claim"] = None
                released.append(stop)
    if released:
        logger.info("screen_unconfirmed_stops_kept", count=len(released), reason="story_location")
    return released


def claim_evidenced_setting_stops(
    holder: Optional[dict], work_kind: object, book_context: object
) -> Optional[dict]:
    """Give ``set_here`` to an unclaimed, evidenced stop in a story-location city.

    A stop qualifies only when all of these hold:

    * its ``screen_claim`` is empty (a claimed stop is never changed);
    * its ``match_type`` is ``literal``/``historical`` and it has a non-blank
      ``grounding_source``: the same evidence ``downgrade_unsupported_set_here_claims``
      asks of every ``set_here`` stop. Run this after the book-path downgrade,
      so a source the research does not support has already lost its label;
    * its city matches an entry of the research's ``story_locations`` that is
      smaller than a country (``story_location_evidence``).

    A ``vibe``/``thematic`` stop stays unclaimed and is dropped as before: an
    atmosphere stop in the story's city is not a place of the story. No-op
    unless ``work_kind`` is film or series. Mutates and returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(holder, dict):
        return holder
    # Imported here: screen_regions imports SCREEN_WORK_KINDS from this module.
    from core.guardrails.screen_regions import city_is_story_location, story_location_evidence

    evidence = story_location_evidence(book_context)
    if not evidence:
        return holder
    claimed = 0
    for city in holder.get("cities") or []:
        if not isinstance(city, dict) or not city_is_story_location(city, evidence):
            continue
        for stop in city.get("stops") or []:
            if (
                isinstance(stop, dict)
                and _unclaimed(stop)
                and stop.get("match_type") in _STRONG_MATCH_TYPES
                and (stop.get("grounding_source") or "").strip()
            ):
                stop["screen_claim"] = "set_here"
                claimed += 1
    if claimed:
        logger.info("screen_setting_stops_claimed", claimed=claimed, reason="story_location_with_evidence")
    return holder


def demote_set_here_in_filming_only_cities(
    holder: Optional[dict], work_kind: object, book_context: object
) -> Optional[dict]:
    """Downgrade ``set_here`` in a city that is a filming location but no story city.

    "Story city" means an entry of ``story_locations`` smaller than a country
    (``story_location_evidence``): "Italy" does not make Ischia a setting. A
    city that matches no filming location is left alone, so a journey whose
    research is thin loses nothing here. The downgrade is ``_demote``'s, so the
    stop keeps its ``filming_scene`` and is dropped later if it has none. No-op
    unless ``work_kind`` is film or series. Mutates and returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(holder, dict):
        return holder
    from core.guardrails.screen_regions import city_is_story_location, story_location_evidence

    filming = (
        [v for v in book_context.get("filming_locations") or [] if isinstance(v, str) and v.strip()]
        if isinstance(book_context, dict)
        else []
    )
    if not filming:
        return holder
    story = story_location_evidence(book_context)
    demoted = 0
    for city in holder.get("cities") or []:
        if not isinstance(city, dict):
            continue
        if not city_is_story_location(city, filming) or city_is_story_location(city, story):
            continue
        for stop in city.get("stops") or []:
            if isinstance(stop, dict) and stop.get("screen_claim") == "set_here":
                _demote(stop)
                demoted += 1
    if demoted:
        logger.info("screen_set_here_downgraded", downgraded=demoted, reason="filming_only_city")
    return holder


#: Words that describe a place as a filming location, not as the story's own
#: place (QA 2026-12-09, Notting Hill: "This location was used as the site for
#: the failing restaurant", "provided the location for the period film").
_FILMING_TEXT = re.compile(
    r"\b(?:used\s+as\s+(?:the\s+|a\s+)?(?:site|location|setting|backdrop|stand-?in)"
    r"|provided\s+the\s+(?:location|setting|backdrop)"
    r"|(?:stood|stands|stand)\s+in\s+for"
    r"|doubl(?:ed|es)\s+(?:as|for)"
    r"|(?:filming|shooting)\s+location"
    r"|location\s+for\s+the\s+(?:scene|scenes|film|filming|shoot|movie|series|episode)"
    r"|(?:was|were|is|are)\s+(?:filmed|shot)\b)",
    re.IGNORECASE,
)


def _filming_text(stop: dict) -> Optional[str]:
    """The first of the stop's own lines that describes filming, or None."""
    for key in ("reason", "book_hook", "grounding_source"):
        text = stop.get(key)
        if isinstance(text, str) and _FILMING_TEXT.search(text):
            return text
    return None


def demote_set_here_described_as_filming(
    holder: Optional[dict], work_kind: object, story_only: Iterable[dict] = (), both: Iterable[dict] = ()
) -> Optional[dict]:
    """Downgrade a ``set_here`` stop whose own text says it was a filming location.

    The composer sometimes labels every stop of a film journey "set here",
    while its own reason says the place "was used as the site for" a scene.
    That reason is the stop's evidence, and it is evidence for "filmed here".
    The stop goes through ``_demote`` (``filmed_here`` + ``vibe``, source and
    hook cleared). A blank ``filming_scene`` is filled from the line that
    described the filming, so the stop keeps the evidence it carried instead
    of being dropped by ``drop_filmed_here_without_filming_scene``.
    ``story_only`` holds the stops ``clear_scenes_filmed_elsewhere`` found:
    there the filming line is false, so it is no evidence and the stop is
    skipped. ``both`` holds the stops that the research calls filmed and set
    (ai-private#129): there the line is true and so is the claim, so the stop
    keeps ``set_here``, and only a blank ``filming_scene`` is filled. Never upgrades. No-op unless ``work_kind`` is film or series. Mutates and
    returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS:
        return holder
    false_filming, both = list(story_only), list(both)
    demoted = 0
    for stop in _stops(holder, "itinerary"):
        if stop.get("screen_claim") != "set_here" or any(stop is s for s in false_filming):
            continue
        line = _filming_text(stop)
        if line is None:
            continue
        scene = stop.get("filming_scene")
        keeps_claim = any(stop is s for s in both)
        if not keeps_claim:
            _demote(stop)
            demoted += 1
        if not (isinstance(scene, str) and scene.strip()):
            stop["filming_scene"] = line.strip()
    if demoted:
        logger.info("screen_set_here_downgraded", downgraded=demoted, reason="text_describes_filming")
    return holder


def _fold_name(text: object) -> str:
    # QA 2026-12-10: "Goulburn filming area" is still only the town.
    from core.guardrails.journey_text import town_key
    from core.route_backfill import _fold

    return _fold(town_key(text)) if isinstance(text, str) else ""


def drop_town_only_screen_stops(
    holder: Optional[dict], work_kind: object, places: Iterable[dict] = ()
) -> Optional[dict]:
    """Drop a stop that is only its own town's name (QA 2026-12-10, item 90).

    The Great Gatsby (2013) got "Goulburn · Full day · Used for various
    exterior location shots in the film": a whole day for a town with no named
    spot. A stop is a place a visitor can go to; a town is the city heading
    above it. ``places`` holds the stops that are places outside any town, a
    mountain or a park under a heading of its own name: they stay
    (ai-private#193). A city this empties goes with it. No-op unless ``work_kind`` is
    film or series. Mutates and returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(holder, dict):
        return holder
    places = list(places)
    dropped = 0
    for city in holder.get("cities") or []:
        if not isinstance(city, dict) or not isinstance(city.get("stops"), list):
            continue
        town = _fold_name(city.get("name"))
        if not town:
            continue
        kept = [
            s for s in city["stops"]
            if not (isinstance(s, dict) and _fold_name(s.get("name")) == town) or any(s is p for p in places)
        ]
        dropped += len(city["stops"]) - len(kept)
        if city["stops"] and not kept:
            city["_emptied"] = True
        city["stops"] = kept
    if dropped:
        holder["cities"] = [c for c in holder["cities"] if not (isinstance(c, dict) and c.pop("_emptied", False))]
        logger.info("screen_town_only_stops_dropped", dropped=dropped, reason="no_named_spot")
    return holder


def drop_unclaimed_screen_stops(
    holder: Optional[dict], work_kind: object, keep: Iterable[dict] = ()
) -> Optional[dict]:
    """Drop every composed stop that carries no claim.

    A film or series journey has three kinds of stop: filmed here, the story
    happens here, and since 2026-12-27 a place linked to the work
    (ADR #46, ``linked_places.py``). A stop the composer left unclaimed (the
    schema default is ``None``) is not a kind of its own: it is a place the composer could not tie to
    a filmed scene or to the story's setting, such as the creator's hometown.
    A city this check empties goes with it, as in
    ``drop_filmed_here_without_filming_scene``.

    Composed itineraries only. Expansions are left alone on purpose: the
    expansion formatter writes no claim, so every "Add restaurants" place
    arrives unclaimed, and dropping them would empty every expansion on a
    screen journey. The local-atmosphere outing is left alone for the same
    reason (its formatter writes no claim either): ``extract_itinerary_from_response``
    skips this check when ``flow="local_atmosphere"``. ``keep`` holds the stops
    ``release_unconfirmed_story_stops`` chose to keep. No-op unless ``work_kind`` is film or series. Mutates and
    returns ``holder``.
    """
    if work_kind not in SCREEN_WORK_KINDS:
        return holder
    kept = list(keep)
    dropped = _drop_stops(
        holder, "itinerary", lambda stop: _unclaimed(stop) and not any(stop is k for k in kept)
    )
    if dropped:
        logger.info("screen_unclaimed_dropped", dropped=dropped, reason="no_screen_claim")
    return holder


def _drop_stops(holder: Optional[dict], stops_path: str, should_drop) -> int:
    """Remove the stops ``should_drop`` picks; remove the cities that leaves empty."""
    if not isinstance(holder, dict):
        return 0
    if stops_path == "expansion":
        lists = [holder] if isinstance(holder.get("places"), list) else []
        key = "places"
    else:
        lists = [
            city
            for city in holder.get("cities") or []
            if isinstance(city, dict) and isinstance(city.get("stops"), list)
        ]
        key = "stops"
    dropped = 0
    emptied = []
    for owner in lists:
        kept = [stop for stop in owner[key] if not should_drop(stop)]
        if owner[key] and not kept:
            emptied.append(owner)
        dropped += len(owner[key]) - len(kept)
        owner[key] = kept
    if emptied and stops_path != "expansion":
        # A city a check emptied goes with its stops (MYS-268: an empty city
        # section is worse than none); a city that arrived empty is left alone.
        holder["cities"] = [c for c in holder["cities"] if not any(c is e for e in emptied)]
    return dropped


def _unevidenced_filmed_here(stop: object) -> bool:
    if not isinstance(stop, dict) or stop.get("screen_claim") != _WEAKER_CLAIM:
        return False
    scene = stop.get("filming_scene")
    return not (isinstance(scene, str) and scene.strip())


def _unclaimed(stop: object) -> bool:
    return isinstance(stop, dict) and stop.get("screen_claim") not in _SCREEN_CLAIMS

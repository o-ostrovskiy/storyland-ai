"""
Result extraction and validation.

Handles extracting structured data from agent responses, with fallback
to JSON text parsing when output_key doesn't work.
"""

import json
import re
from typing import Dict, Optional, Sequence, Tuple

from pydantic import ValidationError

from common.control_chars import strip_control_chars
from common.logging import get_logger
from core.address_locality import read_address
from core.guardrails.unconfirmed_moves import unconfirmed_moves
from core.guardrails.written_here import weaken_unsupported_writing_claims
from core.guard_counts import STOPS_DOWNGRADED, TITLES_DROPPED, note
from core.reading_highlights import (
    apply_reading_highlights,
    names_from_state,
    restore_itinerary_place_case,
)
from core.route_backfill import backfill_book_places
from core.session_state import SessionStateKeys
from core.guardrails import (
    sanitize_itinerary_explanations,
    sanitize_expansion_explanations,
    sanitize_book_recommendations,
)
from core.guardrails.author_site_labels import cap_literal_on_author_sites
from core.guardrails.cities_without_places import drop_cities_without_places
from core.guardrails.own_places import drop_author_errands
from core.guardrails.city_days import fit_days_to_stops
from core.guardrails.filming_places import (
    label_filming_only_stops,
    mood_stops_to_keep,
    stops_shot_where_they_happen,
)
from core.guardrails.journey_text import (
    drop_care_facility_stops,
    drop_removed_city_mentions,
    drop_town_only_book_stops,
    merge_same_address_stops,
)
from core.guardrails.linked_places import LINKED, LINKED_FIELDS, clear_linked_claims, settle_linked_stops
from core.guardrails.places_outside_towns import group_places_of_the_region, stops_outside_towns
from core.guardrails.screen_claims import (
    SCREEN_WORK_KINDS,
    claim_evidenced_setting_stops,
    clear_scenes_filmed_elsewhere,
    demote_set_here_described_as_filming,
    demote_set_here_in_filming_only_cities,
    demote_set_here_that_lost_grounding,
    downgrade_unsupported_set_here_claims,
    drop_filmed_here_without_filming_scene,
    drop_town_only_screen_stops,
    drop_unclaimed_screen_stops,
    release_unconfirmed_story_stops,
    set_here_stops,
    strong_set_here_stops,
)
from models.book import BookRecommendationsResult
from models.itinerary import TripItinerary, ComposerEnvelope, ExpansionResult
from models.place_key import resolve_country_name, slug

logger = get_logger("storyland.core.extraction")

def validate_trip_itinerary(value: object) -> Optional[dict]:
    """Validate an itinerary payload against TripItinerary schema.

    Returns validated dict or None if invalid.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None

    if not isinstance(value, dict):
        return None

    try:
        validated = TripItinerary.model_validate(value).model_dump()
    except ValidationError:
        return None
    # Code wrote these on a linked stop, and the model's schema has no slot for them. An
    # expansion validates the journey again, which would lose them (Codex on ai#412).
    for city, checked in zip(value["cities"], validated["cities"]):
        for stop, kept in zip(city["stops"], checked["stops"]) if isinstance(city, dict) else ():
            if isinstance(stop, dict) and kept["screen_claim"] == LINKED:
                kept.update({key: stop[key] for key in LINKED_FIELDS if key in stop})
    return validated


def validate_composer_envelope(value: object) -> Optional[Tuple[dict, list]]:
    """Validate a ComposerEnvelope payload.

    Returns (itinerary_dict, suggestions_list) or None if invalid.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None

    if not isinstance(value, dict):
        return None

    try:
        envelope = ComposerEnvelope.model_validate(value)
        return envelope.itinerary.model_dump(), [s.model_dump() for s in envelope.suggestions]
    except ValidationError:
        return None


def validate_expansion_result(value: object) -> Optional[dict]:
    """Validate an ExpansionResult payload.

    Returns validated dict or None if invalid.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None

    if not isinstance(value, dict):
        return None

    try:
        validated = ExpansionResult.model_validate(value)
        return validated.model_dump()
    except ValidationError:
        return None


def extract_json_from_text(text: str) -> Optional[dict]:
    """Extract first JSON object from text (finds outermost braces)."""
    json_start = text.find("{")
    json_end = text.rfind("}") + 1
    if json_start >= 0 and json_end > json_start:
        try:
            return json.loads(text[json_start:json_end])
        except json.JSONDecodeError:
            return None
    return None


# Match types that claim a verifiable book<->place connection, so they must
# trace to the discovery research. "thematic" and "vibe" need no source.
_GROUNDED_MATCH_TYPES = ("literal", "historical")

# The weakest claim, and the schema default. A strong claim that cannot be
# grounded is downgraded to this, never dropped.
_DOWNGRADE_TARGET = "vibe"


def downgrade_ungrounded_match_types(
    itinerary_dict: Optional[dict],
    grounding_text: str,
    evidence_disqualified: bool = False,
) -> Optional[dict]:
    """Downgrade literal/historical stops that don't trace to grounded research.

    The formatter labels each stop's ``match_type`` itself, and a self-label is
    not evidence. A ``literal``/``historical`` stop whose name is not grounded in
    the discovery research (``is_title_grounded``) becomes ``vibe``, and its
    ``grounding_source`` and ``book_hook`` are cleared. Stops are never dropped
    and never upgraded.

    Fail-open: with no grounding text nothing can be proven ungrounded (the
    local-atmosphere path has no discovery research), so the itinerary is
    returned unchanged.

    ``evidence_disqualified`` is the one case where an empty haystack must not
    fail open (MYS-816): the research ran, but every payload came from a
    researcher that never searched. Then nothing can be grounded, so every
    literal/historical stop is downgraded. The caller supplies it from
    ``SessionStateAccessor.all_discovery_unverified``.
    """
    if not itinerary_dict:
        return itinerary_dict

    haystack = grounding_token_set(grounding_text)
    if not haystack and not evidence_disqualified:
        return itinerary_dict

    downgraded = 0
    for city in itinerary_dict.get("cities") or []:
        for stop in city.get("stops") or []:
            if stop.get("match_type") not in _GROUNDED_MATCH_TYPES:
                continue
            if not evidence_disqualified and is_title_grounded(stop.get("name"), haystack):
                continue
            stop["match_type"] = _DOWNGRADE_TARGET
            stop["grounding_source"] = None
            # The hook ("Where Theo stays") asserts the book event that just
            # failed the check. `highlights` stay: they come from `reason`.
            if "book_hook" in stop:
                stop["book_hook"] = None
            downgraded += 1
            note(STOPS_DOWNGRADED, stop.get("name"))

    if downgraded:
        logger.info(
            "itinerary_match_type_downgraded",
            downgraded=downgraded,
            reason="no_verified_research" if evidence_disqualified else "ungrounded_title",
        )
    return itinerary_dict


def _find_reconciliation_target(
    address: object,
    cities: list,
    city_indices_by_slug: dict,
    own_index: int,
) -> Optional[int]:
    """The index of a different city on this itinerary that the stop's address
    names, or None when there is no single clear answer.

    The city is read by its position in the address (``core/address_locality.py``,
    ai-private#16). The rules around that reading:

    * Own-city evidence anywhere in the address wins. It is the one check that
      reads every segment: a false hit here only skips a move, and a false hit
      on the other side would move a correct stop.
    * A city whose country contradicts the address is not a match: "Paris,
      Texas, USA" never goes to Paris, France. An unknown country contradicts
      nothing.
    * An address that names no city on the trip is no signal, not a mismatch.
    * Two cities on the trip that both fit are ambiguous, so nothing moves.
    """
    place = read_address(address)
    if place is None:
        return None

    def fitting(name_slug: str) -> list:
        return [
            i for i in city_indices_by_slug.get(name_slug, ())
            if place.allows(cities[i].get("country") if isinstance(cities[i], dict) else None)
        ]

    if any(own_index in fitting(slug(segment)) for segment in place.segments):
        return None
    for names in place.localities:
        if not any(name in city_indices_by_slug for name in names):
            continue
        matches = {i for name in names for i in fitting(name)}
        # The first candidate that names a city on the trip decides, also when it
        # decides "not that one": the segment further back is weaker evidence.
        return next(iter(matches)) if len(matches) == 1 and own_index not in matches else None
    return None


def _city_indices_by_slug(cities: list) -> dict:
    """Every CityPlan index for each name slug, not only the first, so two
    cities with the same name in different countries can be told apart."""
    city_indices_by_slug: dict = {}
    for i, city in enumerate(cities):
        if not isinstance(city, dict):
            continue
        name_slug = slug(city.get("name")) if isinstance(city.get("name"), str) else ""
        if name_slug:
            city_indices_by_slug.setdefault(name_slug, []).append(i)
    return city_indices_by_slug


def reconcile_stop_city_grouping(itinerary_dict: Optional[dict]) -> Optional[dict]:
    """MYS-660: never render a stop under a city its own address contradicts.

    The composer groups stops by city as free text, and nothing checks a
    stop's ``address`` against the ``CityPlan`` it is filed under (example:
    Cartagena restaurants filed under Aracataca, ~250km away). This pass
    checks it, with no new upstream calls:

      * A stop whose address clearly names a different CityPlan on this
        itinerary is re-filed there.
      * A stop whose address names no CityPlan here, or names one
        ambiguously, stays where the composer put it. "No signal" is not
        evidence of a mismatch (see ``_find_reconciliation_target``).
      * A CityPlan this pass leaves with zero stops is dropped (MYS-268: an
        empty city section is worse than no section).
    """
    if not itinerary_dict:
        return itinerary_dict

    cities = itinerary_dict.get("cities")
    if not isinstance(cities, list) or not cities:
        return itinerary_dict

    city_indices_by_slug = _city_indices_by_slug(cities)

    # Recorded before any mutation: only a city this pass empties is dropped
    # below. A city that arrived with zero stops is left as the composer wrote it.
    city_had_stops: dict = {}
    for i, city in enumerate(cities):
        if isinstance(city, dict):
            existing = city.get("stops")
            city_had_stops[i] = bool(isinstance(existing, list) and existing)

    refiled_into: dict = {i: [] for i in range(len(cities))}
    refiled_count = 0

    for i, city in enumerate(cities):
        if not isinstance(city, dict):
            continue
        stops = city.get("stops")
        if not isinstance(stops, list):
            continue
        kept = []
        for stop in stops:
            if not isinstance(stop, dict):
                kept.append(stop)
                continue
            target = _find_reconciliation_target(
                stop.get("address"), cities, city_indices_by_slug, own_index=i
            )
            if target is None:
                kept.append(stop)
                continue
            refiled_into[target].append(stop)
            refiled_count += 1
            logger.warning(
                "stop_city_mismatch_refiled",
                stop=stop.get("name"),
                filed_under=city.get("name"),
                refiled_to=cities[target].get("name") if isinstance(cities[target], dict) else None,
                path="composition",
            )
        city["stops"] = kept

    for i, extra in refiled_into.items():
        if extra:
            cities[i]["stops"] = list(cities[i].get("stops") or []) + extra

    if refiled_count:
        logger.info("itinerary_stop_city_reconciled", refiled=refiled_count)

    # Drop only the cities this pass emptied (MYS-268).
    itinerary_dict["cities"] = [
        c
        for i, c in enumerate(cities)
        if not isinstance(c, dict) or c.get("stops") or not city_had_stops.get(i, True)
    ]
    return itinerary_dict


def refile_expansion_places(
    cities: list, home_index: int, places: list
) -> Tuple[list, Dict[int, list]]:
    """ai-private#20: the MYS-660 rule on the expansion path.

    An expansion adds its places to one city (``home_index`` in ``cities``). A
    new place whose address names a different city on the same trip goes to
    that city instead, by the test ``_find_reconciliation_target`` applies to a
    composition. Only the new places are checked: the itinerary they join was
    reconciled when it was composed.

    Returns ``(kept, moved)``: the places that stay in the home city, in order,
    and ``{city_index: [places]}`` for the ones re-filed. Pure: ``cities`` and
    the places are not mutated.
    """
    kept: list = []
    moved: Dict[int, list] = {}
    if not isinstance(cities, list) or not (0 <= home_index < len(cities)):
        return list(places or []), moved
    city_indices_by_slug = _city_indices_by_slug(cities)
    home = cities[home_index]
    for place in places or []:
        if not isinstance(place, dict):
            kept.append(place)
            continue
        target = _find_reconciliation_target(
            place.get("address"), cities, city_indices_by_slug, own_index=home_index
        )
        if target is None or target == home_index:
            kept.append(place)
            continue
        moved.setdefault(target, []).append(place)
        logger.warning(
            "stop_city_mismatch_refiled",
            stop=place.get("name"),
            filed_under=home.get("name") if isinstance(home, dict) else None,
            refiled_to=cities[target].get("name") if isinstance(cities[target], dict) else None,
            path="expansion",
        )
    return kept, moved


def _as_mapping(value: object) -> dict:
    """A discovery payload as a dict: a dict as is, a JSON object string parsed,
    anything else (None, a list, a malformed string) as {} -- no signal."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def job_known_cities(region_analysis: object, city_discovery: object) -> list:
    """ai-private#103: every city this job's own discovery named, as
    ``{"name", "country"}`` -- the cities of every region the region analyzer
    offered (the reader picked one of them) and the city researcher's list.

    These are the only off-trip cities the expansion guard may act on: a place
    whose address names one of them is positively somewhere else this book
    goes. A missing or unreadable payload contributes nothing (fail open)."""
    known: list = []

    def add(city: object) -> None:
        if not isinstance(city, dict):
            return
        name = city.get("name")
        if not isinstance(name, str) or not name.strip():
            return
        country = city.get("country")
        known.append({"name": name.strip(), "country": country if isinstance(country, str) else None})

    for region in _as_mapping(region_analysis).get("regions") or []:
        if isinstance(region, dict):
            for city in region.get("cities") or []:
                add(city)
    for city in _as_mapping(city_discovery).get("cities") or []:
        add(city)
    return known


def _named_off_trip_city(address: object, off_trip: dict, home: dict) -> Optional[str]:
    """The name of a known off-trip city this address names, or None (no signal).

    Read as ``_find_reconciliation_target`` reads it: the city by its position,
    own-city evidence anywhere wins, and a country that contradicts the address
    rules a city out."""
    place = read_address(address)
    if place is None:
        return None
    home_slug = slug(home.get("name")) if isinstance(home.get("name"), str) else ""
    if home_slug and place.allows(home.get("country")) and home_slug in map(slug, place.segments):
        return None
    for names in place.localities:
        known = [city for name in names for city in off_trip.get(name, ())]
        if known:
            return next((c["name"] for c in known if place.allows(c.get("country"))), None)
    return None


def drop_off_trip_expansion_places(
    cities: list, home_index: int, places: list, known_cities: Sequence[dict]
) -> Tuple[list, list]:
    """ai-private#103: an expansion place in a city that is NOT on this trip.

    ``refile_expansion_places`` moves a place whose address names another city
    on the trip; an off-trip name is "no signal" there (example: two Bogotá
    places filed under Aracataca). This step drops a place only on positive
    evidence: its address names, as a whole comma segment, a city this job's
    own discovery knows (``job_known_cities``) that is not on the trip. Such a
    place has no city on this journey to go to. Expansion path only.

    Returns ``(kept, dropped)`` in order. Pure.
    """
    kept: list = []
    dropped: list = []
    if not isinstance(cities, list) or not (0 <= home_index < len(cities)):
        return list(places or []), dropped
    home = cities[home_index] if isinstance(cities[home_index], dict) else {}
    trip_slugs = set(_city_indices_by_slug(cities))
    # ai-private#193: a lake under this heading is no other town. One under another heading still is.
    trip_slugs |= {
        slug(stop["name"]) for stop in home.get("stops") or []
        if isinstance(stop, dict) and isinstance(stop.get("name"), str)
    }
    off_trip: dict = {}
    for city in known_cities or ():
        name = city.get("name") if isinstance(city, dict) else None
        city_slug = slug(name) if isinstance(name, str) else ""
        if city_slug and city_slug not in trip_slugs:
            off_trip.setdefault(city_slug, []).append(city)
    for place in places or []:
        named = (
            _named_off_trip_city(place.get("address"), off_trip, home)
            if off_trip and isinstance(place, dict)
            else None
        )
        if named is None:
            kept.append(place)
            continue
        dropped.append(place)
        logger.warning(
            "stop_city_mismatch_dropped",
            stop=place.get("name"),
            filed_under=home.get("name"),
            named_city=named,
            path="expansion",
        )
    return kept, dropped


def drop_places_in_other_countries(cities: list, places: list) -> Tuple[list, list]:
    """ai-private#176: the places whose address ends in a country that no city of the
    journey is in. ``(kept, dropped)`` in order; an address that names no country, or a
    journey with a city whose country is unknown, is no evidence, so the place stays.
    """
    countries = [c.get("country") for c in cities or [] if isinstance(c, dict)]
    kept, dropped = [], []
    for place in places or []:
        where = read_address(place.get("address")) if isinstance(place, dict) else None
        away = where is not None and where.countries and not any(where.allows(c) for c in countries)
        (dropped if away else kept).append(place)
    if dropped:
        logger.warning("expansion_places_in_other_country_dropped", count=len(dropped))
    return kept, dropped


def _city_names(itinerary_dict: Optional[dict]) -> set:
    """The (lowercased name, resolved-country-or-None) identity of every
    CityPlan currently on this itinerary.

    `_finalize` diffs this before and after its guards to learn which cities
    they removed (MYS-660). The country is part of the identity so that two
    cities with one name ("London" in the UK and in Canada) do not cover for
    each other in that diff. A country that cannot be resolved is `None`.
    """
    if not itinerary_dict:
        return set()
    cities = itinerary_dict.get("cities")
    if not isinstance(cities, list):
        return set()
    return {
        (city["name"].lower(), resolve_country_name(city.get("country")))
        for city in cities
        if isinstance(city, dict)
        and isinstance(city.get("name"), str)
        and city["name"].strip()
    }


def _matches_city_as_standalone_word(
    city_name: str,
    action_prompt: str,
    other_city_names: Sequence[str] = (),
) -> bool:
    r"""True if ``city_name`` appears in ``action_prompt`` as its own place
    mention, not as the tail of a longer proper noun (MYS-401: "York" must
    not match a prompt that mentions "New York").

    A heuristic, not a gazetteer. A match is rejected only when the word
    before it is capitalized and the two-word phrase
    (``"<preceding> <city_name>"``) is, ignoring case, one of
    ``other_city_names``. A capitalized word before the city is not enough
    to reject: prompts often start with one ("Explore Bath", "Victorian
    London bookshops"). The check reads capitals from ``action_prompt``, so
    pass the prompt in its original case, not a lowercased copy.

    The boundary is ``\w``, not ``[\w-]``: a hyphen ends a word, so "Find
    Bath-based literary experiences" names Bath. Known tradeoff: "Salem"
    also matches inside "Winston-Salem".
    """
    other_city_names_lower = {
        name.lower()
        for name in other_city_names
        if name.lower() != city_name.lower()
    }
    pattern = re.compile(
        rf"(?<!\w){re.escape(city_name)}(?!\w)", re.IGNORECASE
    )
    for match in pattern.finditer(action_prompt):
        preceding = action_prompt[: match.start()].rstrip()
        if preceding:
            preceding_word = preceding.split()[-1]
            if preceding_word.isalpha() and preceding_word[:1].isupper():
                candidate = f"{preceding_word} {city_name}".lower()
                if candidate in other_city_names_lower:
                    continue
        return True
    return False



def _names_city_explicitly(city_name: str, action_prompt: str, other_city_names: set) -> bool:
    """Does the prompt name this city, or only use a word that looks like it?

    "Find nice restaurants near the stops" does not name Nice, and "bathhouse" does
    not name Bath (ai-private#16). A mention is a whole word that starts with a
    capital. In a prompt written with no capitals at all the case says nothing, so
    there any whole word counts: a chip for a city that is gone adds places to the
    wrong city, which is worse than a lost chip.
    """
    if action_prompt == action_prompt.lower():
        return _matches_city_as_standalone_word(city_name, action_prompt, other_city_names)
    capitalized = "".join(
        word if word[:1].isupper() else re.sub(r"\w", "_", word)
        for word in re.split(r"(\W+)", action_prompt)
    )
    first, *rest = re.split(r"(\W+)", city_name)
    return _matches_city_as_standalone_word(city_name, capitalized if not rest else action_prompt, other_city_names)


def _drop_suggestions_naming_removed_cities(
    suggestions: list, removed_identities: set, surviving_identities: set
) -> list:
    """Drop a suggestion chip that can only resolve to a removed city (MYS-660).

    A chip whose `action_prompt` names a city the guards just removed matches
    no city that is left. `executor.expand()` would then fall back to
    ``cities[0]`` and save the new places under the wrong city.

    A chip is dropped only when both hold:
      (a) it names a removed city explicitly (`_names_city_explicitly`, so
          "nice restaurants" does not name Nice), and
      (b) it does not also resolve to a surviving city. This uses
          `_matches_city_as_standalone_word`, the predicate `expand()` calls,
          so the filter and `expand()` cannot disagree.

    Both tests read names only: a prompt is free text with no country. When a
    removed city and a surviving one share a name but not a country, the chip
    is kept, as `expand()` will resolve it, and a warning is logged because it
    may now point at the wrong city.
    """
    if not removed_identities or not isinstance(suggestions, list):
        return suggestions
    removed_names = {name for name, _country in removed_identities}
    surviving_names = {name for name, _country in surviving_identities}
    removed_countries_by_name: dict = {}
    for name, country in removed_identities:
        removed_countries_by_name.setdefault(name, set()).add(country)
    surviving_countries_by_name: dict = {}
    for name, country in surviving_identities:
        surviving_countries_by_name.setdefault(name, set()).add(country)
    kept = []
    for chip in suggestions:
        if not isinstance(chip, dict):
            kept.append(chip)
            continue
        prompt = chip.get("action_prompt")
        prompt_lower = prompt.lower() if isinstance(prompt, str) else ""
        matched_removed = {
            name for name in removed_names
            if _names_city_explicitly(name, prompt, surviving_names | removed_names)
        } if prompt_lower else set()
        if not matched_removed:
            # Names no removed city (or has no prompt): not this guard's concern.
            kept.append(chip)
            continue
        # The same predicate expand() uses to pick the city.
        matched_surviving = {
            name
            for name in surviving_names
            if _matches_city_as_standalone_word(
                name, prompt, other_city_names=surviving_names - {name}
            )
        } if isinstance(prompt, str) else set()
        if matched_surviving:
            # The prompt still resolves to a surviving city, so the chip stays.
            for name in matched_removed & matched_surviving:
                removed_countries = removed_countries_by_name.get(name, set())
                surviving_countries = surviving_countries_by_name.get(name, set())
                if any(
                    rc is not None and sc is not None and rc != sc
                    for rc in removed_countries
                    for sc in surviving_countries
                ):
                    # Same name, different countries: the survivor may not be
                    # the city this chip meant. Log it.
                    logger.warning(
                        "suggestion_kept_despite_removed_city_name_collision",
                        action_prompt=prompt,
                        name=name,
                        removed_countries=sorted(c or "unresolved" for c in removed_countries),
                        surviving_countries=sorted(c or "unresolved" for c in surviving_countries),
                    )
            kept.append(chip)
            continue
        logger.warning("suggestion_dropped_removed_city", action_prompt=prompt)
    return kept


# Kinds of work whose journeys may carry CityStop.screen_claim (ADR #31).
_SCREEN_WORK_KINDS = SCREEN_WORK_KINDS


# The world facts a film or series journey carries to the site (ai-private#102).
SCREEN_WORLD_KEYS = ("is_fictional_world", "world_name")


def stamp_screen_world(
    itinerary_dict: Optional[dict], work_kind: str, book_context: Optional[dict]
) -> Optional[dict]:
    """Copy a screen work's world from discovery's research onto the itinerary.

    The site draws a world line ("Westeros is fictional ...") from two
    top-level itinerary keys, ``is_fictional_world`` and ``world_name``. They
    come from ``state["book_context"]`` (``ScreenResearch``), never from the
    composer, whose schema has no slot for them.

    - A book journey carries neither key: absent, not ``False`` and not ``""``.
    - An undecided flag (missing, None, or not a bool) stays absent.
    - ``world_name`` is set only for an invented world with a non-blank name.
    """
    if not isinstance(itinerary_dict, dict):
        return itinerary_dict
    for key in SCREEN_WORLD_KEYS:
        itinerary_dict.pop(key, None)
    if work_kind not in _SCREEN_WORK_KINDS or not isinstance(book_context, dict):
        return itinerary_dict
    flag = book_context.get("is_fictional_world")
    if not isinstance(flag, bool):
        return itinerary_dict
    itinerary_dict["is_fictional_world"] = flag
    name = book_context.get("world_name")
    if flag and isinstance(name, str) and name.strip():
        itinerary_dict["world_name"] = name.strip()
    return itinerary_dict


def clear_screen_claims_unless_screen_work(
    stops_holder: Optional[dict], work_kind: object, stops_path: str = "itinerary"
) -> Optional[dict]:
    """Null every ``screen_claim`` unless the journey is a film or series.

    "Filmed here" and "set here" are a screen work's claims; a book journey
    must never carry one, whatever the composer emitted (the Movies epic's
    non-negotiable rule). ``stops_path`` is ``"itinerary"`` for a
    TripItinerary dict (cities → stops) or ``"expansion"`` for an
    ExpansionResult dict (places). Mutates and returns the dict.
    """
    if not isinstance(stops_holder, dict) or work_kind in _SCREEN_WORK_KINDS:
        return stops_holder
    if stops_path == "expansion":
        stops = stops_holder.get("places") or []
    else:
        stops = [
            stop
            for city in stops_holder.get("cities") or []
            if isinstance(city, dict)
            for stop in city.get("stops") or []
        ]
    for stop in stops:
        if isinstance(stop, dict) and stop.get("screen_claim") is not None:
            stop["screen_claim"] = None
    return stops_holder


def _without_unsupported_writing_claims(itinerary_dict: Optional[dict], state_accessor) -> Optional[dict]:
    """``weaken_unsupported_writing_claims`` on this job's research. A fault in the
    check keeps the journey as it is."""
    unverified = set(getattr(state_accessor, "unverified_discovery", None) or ())
    payloads = [
        getattr(state_accessor, key, None)
        for key in ("book_context", "landmark_discovery", "author_sites", "city_discovery")
        if key not in unverified
    ]
    try:
        return weaken_unsupported_writing_claims(
            itinerary_dict,
            payloads,
            getattr(state_accessor, "author", "") or "",
            getattr(state_accessor, "book_title", "") or "",
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.error("writing_claim_check_failed", error=str(exc), error_type=type(exc).__name__)
        return itinerary_dict


def _log_unconfirmed_moves(itinerary_dict: Optional[dict], state_accessor) -> None:
    """Log the moves that only one researcher knows (ai-private#170). The journey stays as it is."""
    unverified = set(getattr(state_accessor, "unverified_discovery", None) or ())
    try:
        found = unconfirmed_moves(itinerary_dict, [
            getattr(state_accessor, key, None)
            for key in ("book_context", "city_discovery", "landmark_discovery", "author_sites")
            if key not in unverified
        ])
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.error("move_check_failed", error=str(exc), error_type=type(exc).__name__)
        return
    if found:
        logger.warning("moves_unconfirmed", count=len(found), stops=[s for s, _t, _x in found], towns=[t for _s, t, _x in found])


def discovery_payloads(state_accessor) -> Tuple[list, list]:
    """``(searched, remembered)``: this job's research, and what a researcher wrote without a search."""
    unverified = set(getattr(state_accessor, "unverified_discovery", None) or ())
    found = {
        key: getattr(state_accessor, key, None)
        for key in ("book_context", "city_discovery", "landmark_discovery", "author_sites")
    }
    return (
        [value for key, value in found.items() if key not in unverified],
        [value for key, value in found.items() if key in unverified],
    )


def _without_unresearched_places(itinerary_dict: Optional[dict], state_accessor) -> Optional[dict]:
    """``drop_author_errands`` (ai-private#119), then ``drop_cities_without_places``
    (ai-private#163), on this job's research. A fault in a check keeps the journey as it is."""
    try:
        searched, remembered = discovery_payloads(state_accessor)
        itinerary_dict = drop_author_errands(
            itinerary_dict, searched, getattr(state_accessor, "author", "") or "", remembered
        )
        return drop_cities_without_places(itinerary_dict, searched, remembered)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.error("unresearched_places_check_failed", error=str(exc), error_type=type(exc).__name__)
        return itinerary_dict


def _with_filming_only_stops_labeled(
    holder: Optional[dict], state_accessor, stops_path: str = "itinerary"
) -> Optional[dict]:
    """``label_filming_only_stops`` on this job's research (ai-private#85). A fault in
    the check keeps the journey as it is."""
    if not holder or state_accessor.work_kind in _SCREEN_WORK_KINDS:
        return holder
    unverified = set(getattr(state_accessor, "unverified_discovery", None) or ())
    found = {
        key: getattr(state_accessor, key, None)
        for key in ("book_context", "city_discovery", "landmark_discovery", "author_sites")
    }
    try:
        return label_filming_only_stops(
            holder,
            [value for key, value in found.items() if value and key not in unverified],
            [value for key, value in found.items() if value and key in unverified],
            author=getattr(state_accessor, "author", "") or "",
            stops_path=stops_path,
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.error("filming_only_check_failed", error=str(exc), error_type=type(exc).__name__)
        return holder


def extract_itinerary_from_response(
    final_response, state_accessor, *, flow: str = "compose"
) -> Optional[Tuple[dict, list]]:
    """Two-phase extraction: session state first, then text fallback.

    Returns (itinerary_dict, suggestions_list). Suggestions may be empty for
    legacy responses that predate ComposerEnvelope.

    Args:
        final_response: The final ADK event from runner.run_async()
        state_accessor: SessionStateAccessor wrapping session.state
        flow: ``"compose"`` (default) or ``"local_atmosphere"``. A local outing
            is exempt from ``drop_unclaimed_screen_stops``: its formatter
            writes no ``screen_claim``, so on a film or series every stop
            would arrive unclaimed and the outing would come back empty
            (ai#336).
    """
    grounding_text = state_accessor.grounding_research_text
    # An empty grounding_text means either "no discovery ran" or "every
    # discovery payload is unverified"; only the second must fail closed.
    evidence_disqualified = state_accessor.all_discovery_unverified

    def _finalize(itinerary_dict, suggestions):
        # ai-private#99: strip control characters from the composer's text (a bad
        # JSON escape gave "S\u0006dermalm"). First, so every guard below reads
        # clean text; here, because every path and cache replay ends in _finalize.
        itinerary_dict, itinerary_hits = strip_control_chars(itinerary_dict, "itinerary")
        suggestions, suggestion_hits = strip_control_chars(suggestions, "suggestions")
        hits = itinerary_hits + suggestion_hits
        # ai-private#108: put back the book's in_book/model places the composer
        # left out of a route city. Before the grounding guard, so a backfilled
        # stop is checked like any other; skipped for films and series (their
        # landmarks carry no book labels) and for an unsearched landmark payload.
        landmark_discovery = getattr(state_accessor, "landmark_discovery", None)
        if (
            landmark_discovery
            and state_accessor.work_kind not in _SCREEN_WORK_KINDS
            and SessionStateKeys.LANDMARK_DISCOVERY
            not in (getattr(state_accessor, "unverified_discovery", None) or ())
        ):
            itinerary_dict, _ = backfill_book_places(
                itinerary_dict,
                landmark_discovery,
                preferences=getattr(state_accessor, "user_preferences", None),
                author=getattr(state_accessor, "author", "") or "",
                regions=getattr(state_accessor, "regions", None),
                selected_regions=getattr(state_accessor, "selected_regions", None),
            )
        # A visitor centre or author site is never "in the book".
        if state_accessor.work_kind not in _SCREEN_WORK_KINDS:
            itinerary_dict = cap_literal_on_author_sites(
                itinerary_dict,
                landmark_discovery,
                getattr(state_accessor, "author_sites", None),
                author=getattr(state_accessor, "author", "") or "",
            )
        itinerary_dict = _with_filming_only_stops_labeled(itinerary_dict, state_accessor)
        # A film's landmark labels, when a researcher that searched gave them.
        searched_film_places = (
            landmark_discovery
            if state_accessor.work_kind in _SCREEN_WORK_KINDS
            and SessionStateKeys.LANDMARK_DISCOVERY not in (getattr(state_accessor, "unverified_discovery", None) or ())
            else None
        )
        # ai-private#140: a place that inspired the film, or a museum about it. First, so
        # that no check below reads its lines as evidence for another claim.
        if flow == "local_atmosphere":
            itinerary_dict = clear_linked_claims(itinerary_dict)
        else:
            itinerary_dict = settle_linked_stops(
                itinerary_dict,
                state_accessor.work_kind,
                searched_film_places,
                None if "author_sites" in (getattr(state_accessor, "unverified_discovery", None) or ())
                else getattr(state_accessor, "author_sites", None),
                creator=getattr(state_accessor, "author", "") or "",
            )
        # ai-private#193: a mountain or a lake is a place, also under a heading of its own name.
        outside_towns = stops_outside_towns(
            itinerary_dict, state_accessor.work_kind, searched_film_places, getattr(state_accessor, "city_discovery", None)
        )
        # ai-private#67: a screen journey's "set here" must carry its evidence.
        # Source-less strong set_here stops go first; those that cite evidence the
        # book-path downgrade then rejects follow it (see core/guardrails/screen_claims.py).
        composed_set_here = set_here_stops(itinerary_dict, state_accessor.work_kind)
        # ai-private#155: "filmed here" lines on a story place while the film was
        # shot elsewhere. First, because the demotions below read that line.
        story_only = clear_scenes_filmed_elsewhere(
            itinerary_dict,
            state_accessor.work_kind,
            getattr(state_accessor, "book_context", None),
        )
        itinerary_dict = downgrade_unsupported_set_here_claims(
            itinerary_dict, state_accessor.work_kind
        )
        # "Set here" in a city the research knows only as a filming location
        # is a setting inferred from filming (Ischia for the invented Mongibello).
        itinerary_dict = demote_set_here_in_filming_only_cities(
            itinerary_dict,
            state_accessor.work_kind,
            getattr(state_accessor, "book_context", None),
        )
        # A "set here" stop whose own reason says it was used as a filming
        # location is "filmed here".
        itinerary_dict = demote_set_here_described_as_filming(
            itinerary_dict, state_accessor.work_kind, story_only,
            both=stops_shot_where_they_happen(itinerary_dict, searched_film_places),
        )
        strong_set_here = strong_set_here_stops(itinerary_dict, state_accessor.work_kind)
        itinerary_dict = downgrade_ungrounded_match_types(
            itinerary_dict, grounding_text, evidence_disqualified
        )
        demote_set_here_that_lost_grounding(strong_set_here)
        # ai-private#170: "wrote the novel here" needs research that says so.
        if state_accessor.work_kind not in _SCREEN_WORK_KINDS and flow != "local_atmosphere":
            itinerary_dict = _without_unsupported_writing_claims(itinerary_dict, state_accessor)
            _log_unconfirmed_moves(itinerary_dict, state_accessor)
        # Taken before the screen drops below, which can empty a city too:
        # its chips must go with it.
        identities_before = _city_names(itinerary_dict)
        envelope_cities_before = [
            {"name": c.get("name")} for c in (itinerary_dict or {}).get("cities") or [] if isinstance(c, dict)
        ]
        # ai-private#150: a story place whose evidence did not hold up stays in
        # the journey without a claim, as a book's unconfirmed stop does.
        unconfirmed = release_unconfirmed_story_stops(
            itinerary_dict,
            state_accessor.work_kind,
            getattr(state_accessor, "book_context", None),
            composed_set_here,
        )
        # ai-private#106: "filmed here" needs its scene; a stop without one is
        # dropped, and so is a stop with neither screen claim (ADR #46). A
        # city they empty goes with them.
        itinerary_dict = drop_filmed_here_without_filming_scene(
            itinerary_dict, state_accessor.work_kind
        )
        # A working hospital or care unit is not a stop.
        if flow != "local_atmosphere":
            itinerary_dict = drop_care_facility_stops(itinerary_dict)
            # ai-private#119: the author's offices, shops that sell the book, author talks.
            # ai-private#163: a city where the research found no place.
            if state_accessor.work_kind not in _SCREEN_WORK_KINDS:
                itinerary_dict = _without_unresearched_places(itinerary_dict, state_accessor)
        # A stop that is only its town's name is no stop.
        itinerary_dict = drop_town_only_screen_stops(itinerary_dict, state_accessor.work_kind, [stop for stop, _region in outside_towns])
        # services#378: the same for a book, unless the book names that town.
        if state_accessor.work_kind not in _SCREEN_WORK_KINDS and flow != "local_atmosphere":
            itinerary_dict = drop_town_only_book_stops(itinerary_dict, landmark_discovery)
        if flow != "local_atmosphere":
            # An unclaimed stop that already carries "set here" evidence in a
            # story-location city keeps its place. After the book-path
            # downgrade, so its source held up.
            itinerary_dict = claim_evidenced_setting_stops(
                itinerary_dict,
                state_accessor.work_kind,
                getattr(state_accessor, "book_context", None),
            )
            itinerary_dict = drop_unclaimed_screen_stops(
                itinerary_dict, state_accessor.work_kind,
                keep=[*unconfirmed, *mood_stops_to_keep(itinerary_dict, searched_film_places)],
            )
        itinerary_dict = reconcile_stop_city_grouping(itinerary_dict)
        # One building is one stop.
        itinerary_dict = merge_same_address_stops(itinerary_dict)
        # A city's days cover its stops (a full_day stop is a day).
        itinerary_dict = fit_days_to_stops(itinerary_dict)
        # MYS-660: a city the guards above removed can orphan a suggestion
        # chip that named it (see _drop_suggestions_naming_removed_cities).
        identities_after = _city_names(itinerary_dict)
        removed_identities = identities_before - identities_after
        if removed_identities:
            suggestions = _drop_suggestions_naming_removed_cities(
                suggestions, removed_identities, identities_after
            )
            # A town the guards dropped leaves the headline and summary too
            # ("across Sydney and Goulburn").
            surviving = {name for name, _country in identities_after}
            itinerary_dict = drop_removed_city_mentions(
                itinerary_dict,
                [
                    city.get("name")
                    for city in (envelope_cities_before or [])
                    if isinstance(city, dict)
                    and isinstance(city.get("name"), str)
                    and city["name"].strip().lower() not in surviving
                ],
            )
        # ai-private#193: after the drops above, so their texts and chips are already clean. The
        # grouped places are still in the journey, so the texts may name them; a chip may not,
        # because it adds places to the heading that it names.
        itinerary_dict = group_places_of_the_region(
            itinerary_dict, outside_towns, getattr(state_accessor, "selected_regions", None)
        )
        if grouped := identities_after - _city_names(itinerary_dict):
            suggestions = _drop_suggestions_naming_removed_cities(suggestions, grouped, _city_names(itinerary_dict))
        itinerary_dict = sanitize_itinerary_explanations(itinerary_dict)
        itinerary_dict = clear_screen_claims_unless_screen_work(
            itinerary_dict, state_accessor.work_kind
        )
        itinerary_dict = stamp_screen_world(
            itinerary_dict, state_accessor.work_kind, state_accessor.book_context
        )
        # Bold the book's known names in code and keep at most one verified
        # model pick per field (core/reading_highlights.py). Last, on the text
        # the page will show. Before highlights match, a known multi-word place
        # written all lowercase ("long island") gets its own case back.
        itinerary_dict = restore_itinerary_place_case(
            itinerary_dict, getattr(state_accessor, "book_context", None)
        )
        itinerary_dict = apply_reading_highlights(
            itinerary_dict, names_from_state(state_accessor)
        )
        # ai#390: the steps above add text the first pass never saw (backfilled
        # places, the screen world's name), so the journey is cleaned once more.
        # Both passes go into the one log line.
        itinerary_dict, late_hits = strip_control_chars(itinerary_dict, "itinerary")
        suggestions, late_suggestion_hits = strip_control_chars(suggestions, "suggestions")
        hits += late_hits + late_suggestion_hits
        if hits:
            logger.warning(
                "composer_control_chars_stripped",
                count=sum(n for _path, n in hits),
                fields=[path for path, _n in hits],
            )
        return itinerary_dict, suggestions

    # Primary: composer_envelope from session state (set by output_key="composer_envelope")
    envelope_data = state_accessor.composer_envelope
    if envelope_data is not None:
        result = validate_composer_envelope(envelope_data)
        if result is not None:
            logger.info("itinerary_from_envelope")
            return _finalize(*result)

    # Legacy fallback: bare TripItinerary from state (set by output_key="final_itinerary")
    state_itinerary = state_accessor.final_itinerary
    itinerary_result = validate_trip_itinerary(state_itinerary)
    if itinerary_result is not None:
        logger.info("itinerary_from_state")
        return _finalize(itinerary_result, [])

    # Text fallback: parse from final response text
    if (
        final_response
        and final_response.content
        and final_response.content.parts
    ):
        for part in final_response.content.parts:
            if hasattr(part, "text") and part.text:
                candidate = extract_json_from_text(part.text)
                if candidate is not None:
                    env_result = validate_composer_envelope(candidate)
                    if env_result is not None:
                        logger.info("itinerary_from_text_envelope_fallback")
                        return _finalize(*env_result)
                    itinerary_result = validate_trip_itinerary(candidate)
                    if itinerary_result is not None:
                        logger.info("itinerary_from_text_fallback")
                        return _finalize(itinerary_result, [])

    return None


def _downgrade_ungrounded_expansion(
    expansion: Optional[dict], state_accessor, researcher_text: str, searched: Optional[bool]
) -> Optional[dict]:
    """The compose path's grounding check, for the places an expansion adds (ai-private#17).

    Two texts can support a place's name: this job's discovery research, as on the
    compose path, and the expansion researcher's own findings when it searched.
    What it wrote without a search is model memory and supports nothing. With no
    search and no discovery research there is nothing to stand on, so every strong
    claim is weakened. It only ever weakens a claim.
    """
    if not expansion:
        return expansion
    support = state_accessor.grounding_research_text
    if searched is not False:
        support = f"{support}\n{researcher_text or ''}"
    places = {"cities": [{"stops": [p for p in expansion.get("places") or [] if isinstance(p, dict)]}]}
    strong_set_here = strong_set_here_stops(places, state_accessor.work_kind)
    downgrade_ungrounded_match_types(
        places, support, evidence_disqualified=searched is False and not support.strip()
    )
    demote_set_here_that_lost_grounding(strong_set_here)
    return expansion


def extract_expansion_from_state(
    state_accessor, researcher_text: str = "", searched: Optional[bool] = None
) -> Optional[dict]:
    """Extract, validate and guard the last expansion result from session state.

    ``researcher_text`` is what the expansion's own researcher wrote, and
    ``searched`` whether it left a search receipt (None: not known).
    """
    expansion = downgrade_unsupported_set_here_claims(
        clear_linked_claims(
            sanitize_expansion_explanations(validate_expansion_result(state_accessor.last_expansion)),
            stops_path="expansion",
        ),
        state_accessor.work_kind,
        stops_path="expansion",
    )
    expansion = _with_filming_only_stops_labeled(expansion, state_accessor, stops_path="expansion")
    expansion = _downgrade_ungrounded_expansion(
        expansion, state_accessor, researcher_text, searched
    )
    expansion = drop_filmed_here_without_filming_scene(
        expansion, state_accessor.work_kind, stops_path="expansion"
    )
    return clear_screen_claims_unless_screen_work(
        expansion, state_accessor.work_kind, stops_path="expansion"
    )


def validate_book_recommendations_result(value: object) -> Optional[dict]:
    """Validate a BookRecommendationsResult payload.

    Returns validated dict or None if invalid.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None

    if not isinstance(value, dict):
        return None

    try:
        validated = BookRecommendationsResult.model_validate(value)
        return validated.model_dump()
    except ValidationError:
        return None


def extract_book_recommendations_from_state(state_accessor) -> Optional[dict]:
    """Extract and validate the last book recommendations result from session state."""
    return sanitize_book_recommendations(
        validate_book_recommendations_result(state_accessor.last_book_recommendations)
    )


# Leading/interior articles carry no grounding signal and are the usual source
# of surface-form mismatches ("Pump Room" vs "The Grand Pump Room").
_ARTICLES = frozenset({"the", "a", "an"})

# How many tokens a title of 3+ tokens may miss in the grounding text. Shorter
# titles need every token. See is_title_grounded.
_GROUNDING_MAX_MISSING = 1


def grounding_token_set(text: object) -> frozenset:
    """Tokenize grounding text once for repeated is_title_grounded() checks.

    Word tokens (unicode-aware, lowercased, punctuation stripped). An empty
    result means "no usable evidence", which every caller treats as its
    fail-open branch.
    """
    if not isinstance(text, str):
        return frozenset()
    return frozenset(re.findall(r"\w+", text.lower()))


def is_title_grounded(title: object, haystack_tokens: frozenset) -> bool:
    """Shared grounding-match primitive for the output-side guards.

    Matches whole word tokens, not substrings, so "The Mill" does not match
    "the millionaire". A title of 3+ tokens may miss one, so "The Grand Pump
    Room" matches research that says "Pump Room". The allowance is a fixed
    count, not a ratio, so a long title cannot pass on scattered support.

    A title with no significant tokens (empty, None, articles only) is never
    grounded.
    """
    title_tokens = grounding_token_set(title) - _ARTICLES
    if not title_tokens:
        return False
    missing = len(title_tokens - haystack_tokens)
    allowed_missing = _GROUNDING_MAX_MISSING if len(title_tokens) >= 3 else 0
    return missing <= allowed_missing


# Discovery payload key -> the list field holding its entries. All three entry
# shapes identify themselves with ``name`` (models/discovery.py), so one check
# covers cities, landmarks, and author sites.
_DISCOVERY_PAYLOAD_LISTS: dict[str, str] = {
    "cities": "cities",
    "landmarks": "landmarks",
    "author_sites": "author_sites",
}


def audit_discovery_grounding(
    payloads: dict[str, Optional[object]], researcher_text: str
) -> Optional[dict[str, tuple]]:
    """Measure how much of the discovery output traces back to the research.

    Observation only: it returns counts and mutates nothing. The discovery
    formatters turn researcher prose into the payloads every later stage
    treats as ground truth, and nothing else checks that a formatted place
    was found by the researcher.

    Unlike ``downgrade_ungrounded_match_types``, it does not act on a miss.
    The haystack here is free-form prose, so a miss may be the token rule
    being strict about a paraphrase, not an invention.

    Returns ``{payload_key: (grounded, total)}``, or None when there is no
    usable evidence: no researcher text, or no entries at all. None means
    "cannot say", never "nothing was grounded".
    """
    haystack = grounding_token_set(researcher_text)
    if not haystack:
        return None

    counts: dict[str, tuple] = {}
    for key, list_field in _DISCOVERY_PAYLOAD_LISTS.items():
        payload = payloads.get(key)
        if not isinstance(payload, dict):
            continue
        entries = payload.get(list_field) or []
        if not entries:
            continue
        grounded = sum(
            1
            for entry in entries
            if isinstance(entry, dict)
            and is_title_grounded(entry.get("name"), haystack)
        )
        counts[key] = (grounded, len(entries))

    return counts or None


def filter_grounded_recommendations(
    rec_data: Optional[dict], researcher_text: str
) -> Optional[dict]:
    """Drop recommendations whose title is not grounded in the researcher's text.

    The formatter is told never to invent books; this check removes a title
    it invented anyway (``is_title_grounded``).

    Fail-open:
      * No researcher text -> ``rec_data`` unchanged (nothing can be proven
        ungrounded).
      * Every recommendation would be dropped -> ``rec_data`` unchanged
        (treated as a capture or formatting mismatch).
      * Otherwise the grounded subset, with ``limited_matches=True`` so the
        caller can say there are fewer real matches.
    """
    if rec_data is None:
        return None

    recs = rec_data.get("recommendations") or []
    haystack = grounding_token_set(researcher_text)
    if not haystack:
        return rec_data

    grounded = [rec for rec in recs if is_title_grounded(rec.get("title"), haystack)]

    if not grounded or len(grounded) == len(recs):
        return rec_data

    result = dict(rec_data)
    result["recommendations"] = grounded
    result["limited_matches"] = True
    for rec in recs:
        if rec not in grounded:
            note(TITLES_DROPPED, rec.get("title"))
    logger.info(
        "book_recommendations_grounding_filtered",
        kept=len(grounded),
        dropped=len(recs) - len(grounded),
    )
    return result

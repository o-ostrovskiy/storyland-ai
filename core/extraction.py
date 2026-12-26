"""
Result extraction and validation.

Handles extracting structured data from agent responses, with fallback
to JSON text parsing when output_key doesn't work.

Extracted from api/streaming.py lines 89-104 and 564-598.
"""

import json
import re
from typing import Dict, Optional, Sequence, Tuple

from pydantic import ValidationError

from common.control_chars import strip_control_chars
from common.logging import get_logger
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
from core.guardrails.city_days import fit_days_to_stops
from core.guardrails.journey_text import (
    drop_care_facility_stops,
    drop_removed_city_mentions,
    drop_town_only_book_stops,
    merge_same_address_stops,
)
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

# US state/territory names that can occupy the state-field position of a
# "landmark, district, city, state, country" address (MYS-660 r8 / Codex
# P1). Observed to collide with a same-trip CityPlan sharing the same
# string -- "Washington" the STATE happening to equal "Washington" a
# same-trip CityPlan (Washington, D.C.), so a Seattle-addressed stop (whose
# true city, Seattle, is not on this trip at all) was actively RE-FILED
# into Washington on state-name-only evidence, and could delete Washington
# if it was that city's only stop. `_find_reconciliation_target`'s
# all-segment scan (r3) was right to abandon fixed-position locality
# guessing -- but checking every segment against the trip's CityPlans
# without also asking "is this segment even a plausible LOCALITY" let an
# administrative segment stand in for one.
#
# This list only restricts the DIFFERENT-city re-file signal (see its call
# site) -- it never touches the own-city "still home" scan, which stays a
# fail-safe, unrestricted, all-segment check per the module's existing
# convention (a false negative there only skips a re-file that wasn't
# needed; a false positive on the different-city path actively misfiles a
# correct stop). US-only because every observed regression (Massachusetts,
# New York, Washington) is a US state/territory in a "city, state, USA"
# address; not a general gazetteer, and an unrecognised administrative name
# elsewhere still falls through to "no signal" via city_indices_by_slug the
# same as it always has -- this only makes an already-fail-open path fail
# open for one more well-defined reason.
_US_STATE_AND_TERRITORY_SLUGS: frozenset[str] = frozenset(
    slug(name)
    for name in (
        "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
        "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
        "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
        "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
        "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
        "New Hampshire", "New Jersey", "New Mexico", "New York",
        "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
        "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
        "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
        "West Virginia", "Wisconsin", "Wyoming",
        "District of Columbia", "Washington D.C.", "Washington DC",
        "Puerto Rico", "Guam", "American Samoa", "U.S. Virgin Islands",
        "Northern Mariana Islands",
    )
)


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
        validated = TripItinerary.model_validate(value)
        return validated.model_dump()
    except ValidationError:
        return None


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


# Match types that assert a grounded, verifiable book<->place connection and
# therefore must trace to the grounded discovery research. The other two
# ("thematic", "vibe") are explicitly weaker/atmospheric claims that need no
# source, so they are never touched here.
_GROUNDED_MATCH_TYPES = ("literal", "historical")

# The weakest, safest claim. An ungroundable strong claim is downgraded to this
# (never dropped, never upgraded), mirroring the schema default and the org
# "choose the weaker claim when unsure" guardrail.
_DOWNGRADE_TARGET = "vibe"


def downgrade_ungrounded_match_types(
    itinerary_dict: Optional[dict],
    grounding_text: str,
    evidence_disqualified: bool = False,
) -> Optional[dict]:
    """Downgrade literal/historical stops that don't trace to grounded research.

    The trust core of the hallucination guardrail: the formatter self-labels each
    stop's ``match_type``, but a self-label is not evidence. Here we *derive* the
    label server-side from a real check — any stop the formatter marked
    ``literal``/``historical`` whose name is not grounded in the discovery
    research (city/landmark/author/context; see ``is_title_grounded`` for the
    token-overlap matching rule) is downgraded to the
    weakest claim (``vibe``) and has its ``grounding_source`` and ``book_hook``
    cleared, since the cited evidence didn't hold up. Stops are never dropped and never upgraded.

    Conservative and fail-open by design (it must never make results worse):
      * No grounding text captured -> return unchanged (we cannot prove anything
        is ungrounded, e.g. the local-atmosphere path has no discovery research).
      * ``thematic``/``vibe`` stops are left untouched (no source required).

    ``evidence_disqualified`` is the one case where an empty haystack must NOT
    fail open (MYS-816 r2). "No research ran" and "research ran and every
    payload came from a researcher that never searched" both arrive here as an
    empty ``grounding_text``, and they are opposite situations: in the second,
    nothing on the itinerary can possibly be grounded, so every literal/
    historical stop is downgraded rather than every one surviving. Without the
    flag the guard is weakest precisely when the run is least trustworthy --
    the same inversion this whole ticket is about, one layer down. The caller
    supplies it from ``SessionStateAccessor.all_discovery_unverified``.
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
            # The v7 hook ("Where Theo stays") asserts the very book event that
            # just failed the check, so it goes too. `highlights` stay: they are
            # copied from `reason`, not from the hook.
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


# MYS-660: a stop's own `address` is composer-written free text with no
# guaranteed shape -- "<place>, <neighbourhood>, <city>, <country>" and
# "<place>, <neighbourhood>, <city>, <state>, <country>" are BOTH observed,
# so the city is not reliably at a fixed comma position (r1 guessed
# "second-to-last when the last segment is a country", which read
# "...Salem, Massachusetts, USA" as locality "Massachusetts" -- a state, not
# a city -- and dropped a legitimate Salem stop; MYS-660 r3 / Codex P1).
#
# Rather than guess a position, every comma segment of the address is
# checked against the CityPlans actually on THIS itinerary: an address never
# invents a new city to file a stop under, so the only signal worth acting
# on is "one of my segments names a CityPlan already on this trip". No
# segment matching any known CityPlan is not evidence of a mismatch -- it's
# simply not a signal (fail open, same convention this file's other
# guardrails use).
def _address_city_candidates(address: object) -> Optional[list]:
    """Comma-separated, stripped segments of a free-text stop address.

    Returns None (never a guess) for a missing/empty address or one with a
    single fragment -- there's no separable locality to check at all.
    """
    if not isinstance(address, str):
        return None
    parts = [p.strip() for p in address.split(",") if p.strip()]
    if len(parts) < 2:
        return None
    return parts


def _find_reconciliation_target(
    address: object,
    cities: list,
    city_indices_by_slug: dict,
    own_index: int,
) -> Optional[int]:
    """Does this stop's address positively name a DIFFERENT CityPlan already
    on this itinerary? Returns that CityPlan's index, or None when no single
    unambiguous different-city signal exists in the address (fail open --
    never guess, and never drop on an unresolved tail).

    A segment recognised as a US state/territory name (see
    `_US_STATE_AND_TERRITORY_SLUGS`) is excluded from THIS re-file signal
    only -- MYS-660 r8 / Codex P1, a state name colliding with a same-trip
    city's name (Washington the state vs. Washington, D.C. the CityPlan)
    was misread as locality evidence and actively misfiled a stop whose
    true city wasn't even on the trip. Own-city attestation below stays
    unrestricted; only a RE-FILE needed the extra check.

    Scans every comma segment (see `_address_city_candidates`) rather than a
    fixed position. A segment only counts when it slug-matches a CityPlan
    name already on this trip -- an off-trip city name (e.g. a real place
    the address mentions that simply isn't part of this itinerary) yields no
    match here, same as a segment that doesn't parse as a place at all; both
    are "no signal", not "signal of a mismatch".

    Country-qualified for EVERY segment, not just ones with a same-named
    collision (MYS-660 r5 / Codex P2, same lesson as MYS-548 -- identity
    matching must not be blind to a same-named disambiguator): a real
    regression had a stop addressed "..., Paris, Texas, USA" get re-filed to
    a same-trip "Paris, France" CityPlan, because the OLD code only
    country-checked a segment when more than one CityPlan on the trip shared
    its slug -- a lone same-named CityPlan skipped the check entirely and
    matched on name alone, ignoring that the address's own country
    disagreed. There is only ONE matching path now: every segment's
    slug-matched candidates (whether there's one or several) are narrowed by
    the address's trailing country segment when one resolves; a candidate
    whose own `country` resolves and actively disagrees with the address's
    country is excluded, an unresolvable country on either side is
    tolerated (kept in, matching this module's "no signal is not evidence
    of a mismatch" convention). If narrowing empties the candidate set,
    the segment yields no match at all -- not a mismatch signal, since a
    same-named different-country city existing elsewhere doesn't mean this
    address referred to it.

    Own-city evidence always wins, across the WHOLE address, not just its
    own segment (MYS-660 r4 / Codex P1): a real regression had a stop filed
    under Buffalo with address "..., Buffalo, New York, USA" -- one segment
    ("Buffalo") positively confirms the stop is already home, but a LATER
    segment ("New York") also happens to name a different same-trip
    CityPlan. Scanning segment-by-and-adding-to-`matched_indices`
    unconditionally let that later segment outvote the earlier "already
    home" evidence and re-filed a correct stop into the wrong city. The
    fix: any segment that attests the stop is still home (`own_attested`)
    is recorded across the full scan, and wins over any different-city
    match found elsewhere in the SAME address, regardless of which segment
    came first.

    A single unified pass keeps both invariants: no segment's match is ever
    accepted (own-city OR different-city) without surviving the same
    country-qualification test, and own-city evidence anywhere still beats
    every different-city match in the same address.
    """
    parts = _address_city_candidates(address)
    if parts is None:
        return None

    address_country_code = resolve_country_name(parts[-1])
    # A trailing segment that resolved as a country is normally the country
    # field, not a locality candidate -- the city can be at any other
    # position. r7 (Codex P2, lowest severity, fail-open under-reach not a
    # regression): a resolved trailing segment can ALSO be the city itself
    # for a city-state address ("Marina Bay, Singapore", "Central, Hong
    # Kong"), where the last comma segment names both the city and the
    # country. Dropping it unconditionally lost the only segment that could
    # ever have named that CityPlan, so a same-trip misfile there went
    # unreconciled. Keep it as a candidate too when it ALSO slug-matches a
    # CityPlan already on this itinerary -- it still resolves the country
    # either way (`address_country_code` above), this only changes whether
    # it's ALSO tried as a locality.
    candidate_segments = (
        parts
        if address_country_code is None or slug(parts[-1]) in city_indices_by_slug
        else parts[:-1]
    )

    matched_indices: set = set()
    own_attested = False
    for segment in candidate_segments:
        segment_slug = slug(segment)
        if not segment_slug:
            continue
        all_indices = city_indices_by_slug.get(segment_slug, ())
        if not all_indices:
            continue

        # Country-qualify every candidate this segment's slug names -- one
        # match or several, same rule either way (MYS-660 r5). An
        # unresolvable country (either side) is tolerated, not treated as a
        # mismatch, matching `locality_matches_cities`'s convention.
        if address_country_code is not None:
            qualified = [
                idx
                for idx in all_indices
                if (
                    resolved := resolve_country_name(
                        cities[idx].get("country") if isinstance(cities[idx], dict) else None
                    )
                )
                is None
                or resolved == address_country_code
            ]
        else:
            qualified = list(all_indices)

        if not qualified:
            # Every same-named candidate's own country actively disagrees
            # with the address's country -- this segment names a place
            # that isn't any CityPlan on this trip. No signal either way.
            continue

        if own_index in qualified:
            # The stop's own city hasn't been ruled out as this address's
            # match -- could still plausibly be home, so this segment is
            # positive "still home" evidence, regardless of who else also
            # qualifies.
            own_attested = True
            continue

        if segment_slug in _US_STATE_AND_TERRITORY_SLUGS:
            # MYS-660 r8 (Codex P1): this segment is administrative, not a
            # locality -- it says which STATE the address is in, nothing
            # about which CITY. It can still attest "still home" above (an
            # own-city match there is unrestricted and fail-safe), but it
            # must never be the sole evidence that RE-FILES a stop into a
            # different same-trip city just because a state name happens
            # to collide with that city's name (Washington the state vs.
            # Washington, D.C. the CityPlan).
            continue

        distinct_others = set(qualified) - {own_index}
        if len(distinct_others) == 1:
            matched_indices.add(next(iter(distinct_others)))
        # else: zero (unreachable -- qualified is non-empty and own_index
        # isn't in it) or multiple qualified candidates besides the
        # (already ruled-out) own city -- still ambiguous, this segment
        # yields no match.

    if own_attested:
        # Own-city evidence anywhere in the address beats a different-city
        # match found in another segment of the SAME address (MYS-660 r4) --
        # never re-file a stop the address also positively confirms is
        # still home.
        return None
    if len(matched_indices) == 1:
        return next(iter(matched_indices))
    # Zero, or more than one, distinct different-city match across every
    # segment -- no single unambiguous signal. Fail open.
    return None


def _city_indices_by_slug(cities: list) -> dict:
    """EVERY CityPlan index sharing a given name slug (not just the first) --
    needed so a same-named different-country city can be disambiguated
    rather than silently shadowed by an earlier entry of the same name."""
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

    The composer groups stops by city itself, as free-form text, with no
    coordinates and nothing that cross-checks a stop's ``address`` against
    the ``CityPlan`` it ends up filed under. Both fields are already on the
    record we hold (zero new upstream calls, zero spend) -- confirmed live:
    a real itinerary filed 3 Cartagena-addressed restaurants under
    Aracataca, ~250km away, while Cartagena was ALSO its own city on the
    same trip.

    Policy, per AC-2 (a wholesale envelope reject is explicitly the "last
    resort, not the default" -- not implemented here; see PR notes):
      * A stop whose address positively, unambiguously names a DIFFERENT
        CityPlan already on this same itinerary is RE-FILED there (the
        Colombia case: the 3 mismatched stops move to the existing
        Cartagena entry).
      * A stop whose address names no CityPlan on this itinerary at all --
        whether because it has no discernible locality, or because every
        comma segment fails to match any CityPlan here, or because a match
        is ambiguous (same-named cities, unresolvable country) -- is left
        exactly where the composer put it. "No signal" is not evidence of a
        mismatch (see ``_find_reconciliation_target``; this also closes the
        MYS-660 r3 regression where a state/administrative segment like
        "Massachusetts" used to be misread as the locality and a genuinely
        correct Salem stop was dropped for not matching anything).
      * A CityPlan left with zero stops after this pass is dropped entirely
        (MYS-268: an empty city section is worse than no section).

    Deterministic post-processing on whatever the composer emitted -- holds
    regardless of MYS-563's composition non-determinism, which is a
    *different* defect (a truncated/degenerate envelope) this validation
    layer does not attempt to fix.
    """
    if not itinerary_dict:
        return itinerary_dict

    cities = itinerary_dict.get("cities")
    if not isinstance(cities, list) or not cities:
        return itinerary_dict

    city_indices_by_slug = _city_indices_by_slug(cities)

    # A city that arrived with zero stops was never this pass's business --
    # only a city THIS PASS emptied (had >=1 stop before, none after) is
    # "worse than no section" per MYS-268. Recorded before any mutation.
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

    # A city THIS PASS emptied carries nothing honest to show -- drop it
    # (MYS-268). A city that arrived with zero stops already was never
    # touched by this guard and is left exactly as the composer emitted it
    # (e.g. a legitimate zero-stop city elsewhere in the pipeline's own
    # fixtures) -- this pass only removes what it itself created.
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

    An expansion adds its places to ONE city (``ExpansionResult.parent_city``,
    resolved by the executor to ``home_index`` in ``cities``). A new place whose
    address positively names a DIFFERENT city on the same trip goes to that
    city instead, by the same test ``reconcile_stop_city_grouping`` applies to a
    composition (``_find_reconciliation_target``: own-city evidence wins, case
    and accents ignored, country-checked, and no address or an off-trip city is
    "no signal", so the place stays). Only the new places are checked; the
    itinerary they join was already reconciled when it was composed, and no
    city can end up empty because nothing is taken out of one.

    Returns ``(kept, moved)``: the places that stay in the home city, in order,
    and ``{city_index: [places]}`` for the ones re-filed. Pure: ``cities`` and
    the places are not mutated. Each move is logged as
    ``stop_city_mismatch_refiled`` with ``path="expansion"``.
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
    """The name of a known off-trip city this address names as a whole comma
    segment, or None (no signal). Same reading as
    ``_find_reconciliation_target``: own-city evidence anywhere in the address
    wins, a trailing country segment is the country (not a locality) unless it
    is itself a known city, US state names never count, and a candidate whose
    country actively disagrees with the address's country is not a match (an
    unresolvable country on either side is tolerated)."""
    parts = _address_city_candidates(address)
    if parts is None:
        return None
    address_country = resolve_country_name(parts[-1])
    home_slug = slug(home.get("name")) if isinstance(home.get("name"), str) else ""
    home_country = resolve_country_name(home.get("country"))
    for segment in parts:
        if home_slug and slug(segment) == home_slug and (
            address_country is None or home_country is None or home_country == address_country
        ):
            return None
    segments = parts if address_country is None or slug(parts[-1]) in off_trip else parts[:-1]
    for segment in segments:
        segment_slug = slug(segment)
        if not segment_slug or segment_slug in _US_STATE_AND_TERRITORY_SLUGS:
            continue
        for city in off_trip.get(segment_slug, ()):
            city_country = resolve_country_name(city.get("country"))
            if address_country is None or city_country is None or city_country == address_country:
                return city["name"]
    return None


def drop_off_trip_expansion_places(
    cities: list, home_index: int, places: list, known_cities: Sequence[dict]
) -> Tuple[list, list]:
    """ai-private#103: an expansion place in a city that is NOT on this trip.

    ``refile_expansion_places`` moves a place whose address names another city
    ON the trip. A place whose address names a city that is off the trip used to
    stay under the expansion's city, because an off-trip name is "no signal"
    there (prod 2026-12-03: two Bogotá places and the town of Ciénaga filed
    under Aracataca). This step acts only on positive evidence: the address
    names, as a whole comma segment, a city this job's own discovery knows
    (``job_known_cities``) that is not on the trip. Such a place is dropped:
    it has no city on this journey to go to. An address with no such city is
    kept, as before. Expansion path only; composition does not change.

    Returns ``(kept, dropped)`` in order. Pure. Each drop is logged as
    ``stop_city_mismatch_dropped`` with ``path="expansion"``.
    """
    kept: list = []
    dropped: list = []
    if not isinstance(cities, list) or not (0 <= home_index < len(cities)):
        return list(places or []), dropped
    home = cities[home_index] if isinstance(cities[home_index], dict) else {}
    trip_slugs = set(_city_indices_by_slug(cities))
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


def _city_names(itinerary_dict: Optional[dict]) -> set:
    """The (lowercased name, resolved-country-or-None) identity of every
    CityPlan currently on this itinerary.

    MYS-660 r6: `_finalize` diffs this before/after `reconcile_stop_city_
    grouping` to learn which cities the guard just removed, rather than
    changing that function's return signature -- every existing caller
    (this module's own tests included) expects a single `dict` back.

    MYS-660 r7 (Codex P2): country-qualified, same lesson as MYS-548 and
    `_find_reconciliation_target`'s own country check -- a bare name-only
    set can't tell two same-named CityPlans apart. Two same-trip cities
    both named "London" (UK and Canada) collapsed to one `"london"` entry;
    if the pass removed one of them, the before/after diff saw `"london"`
    on both sides (the survivor covering for the one that was actually
    dropped) and reported no removal at all. An unresolvable country is
    tolerated as `None`, matching every other guard in this module's
    fail-open convention -- it still distinguishes from a resolved country
    that disagrees, it just can't rule anything out on its own.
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
    mention, not as the tail of a different, longer proper noun (MYS-401 —
    a plain substring check let a trip city named "York" match an
    action_prompt mentioning "New York", merging into the wrong city).

    Heuristic, not a gazetteer: a match is rejected only when the word
    immediately preceding it is capitalized AND the two-word phrase it forms
    (``"<preceding> <city_name>"``) is itself, case-insensitively, one of
    ``other_city_names`` -- i.e. this trip has another, longer city name that
    the same text plausibly refers to instead. Being preceded by a
    capitalized word is NOT enough on its own to reject a match: real
    ``action_prompt``s routinely lead with a capitalized verb or adjective
    right before the target city ("Explore Bath", "Discover Barcelona",
    "Victorian London bookshops"), and none of those two-word phrases are
    themselves another trip city, so the shorter city name still wins.
    Case-sensitive by design -- it reads capitalization from
    ``action_prompt`` as-is, so pass the original-cased trusted prompt, not
    a lowercased copy.

    Boundary is plain word-character adjacency (``\w``), NOT ``[\w-]``
    (MYS-401 r4 -- Codex P2): a hyphen is punctuation, not a word character,
    so it already ends a word on its own. Excluding it from the boundary
    class rejected perfectly standalone mentions immediately followed by a
    hyphenated compound ("Find Bath-based literary experiences"), falling
    back to cities[0] -- the same misroute class this helper exists to
    prevent. Known tradeoff: a city name that is itself the tail of a
    genuinely hyphenated proper noun ("Winston-Salem") can now match a
    bare search for "Salem", since the preceding-word reject only fires
    on a clean alphabetic word and "Winston-" isn't one. Out of scope for
    this fix -- not the failure mode reported, and gazetteer-grade
    hyphenated-compound detection is a bigger change than this heuristic
    is trying to be.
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

def _drop_suggestions_naming_removed_cities(
    suggestions: list, removed_identities: set, surviving_identities: set
) -> list:
    """MYS-660 r6/r7: a suggestion chip whose `action_prompt` names a city
    `reconcile_stop_city_grouping` just removed can no longer resolve to any
    persisted city. Left alone, `executor.expand()`'s target-city scan
    (`core/executor.py`, ``city_name.lower() in action_prompt_lower``) finds
    no match on any CURRENTLY-persisted city and silently falls back to
    ``cities[0]`` -- the expansion's new places get appended, and PERSISTED,
    under whatever city happens to be first. That is the exact "stop under
    the wrong city" defect this ticket exists to kill, newly reachable
    through this guard's own side effect: before this guard existed no city
    was ever removed, so a chip's named city always existed; a city this
    pass drops (r1-r5's fix) can now orphan a suggestion that named it.

    r7 (Codex P1): r6's filter used ONE substring test -- "does the prompt
    contain a removed city's name" -- as the whole decision, which over-
    drops. A removed name is often a substring of unrelated, still-valid
    prompt text ("York" removed matches surviving "New York"; "Nice"
    matches "nice restaurants"; "Bath" matches "bathhouse") -- r6's own doc
    comment claimed this "survives iff `expand()` would still resolve it",
    which was false: `expand()` never even LOOKS at removed names, it scans
    the CURRENT cities list for a substring match. Mirroring that directly
    is both simpler and correct: a chip is dropped only if (a) it names a
    removed city AND (b) it does NOT ALSO still resolve to a surviving
    city -- the exact two conditions `expand()`'s own resolution loop
    implies. Condition (a) alone over-drops (case above); condition (b)
    alone would never trigger on a plain rename/re-file since some city
    almost always survives an itinerary. Both together match `expand()`'s
    real behavior exactly, never a stricter or looser test than the one
    that actually matters.

    r8 (Codex P2, lower severity than the r7 P1 fixed alongside it): the
    (a)/(b) test above is name-only, same as `expand()` itself -- neither
    can do better, `action_prompt` is free text with no country field to
    qualify against. That is an INHERENT limit, not a bug to fix here. What
    r6/r7 got wrong is going silent about it: if a removed identity and a
    surviving identity share a bare name but resolve to DIFFERENT countries
    (a removed London, GB chip "surviving" only because a same-trip
    London, CA also exists), condition (b) still keeps the chip -- correct,
    since that's exactly what `expand()` will do too -- but `expand()`
    will resolve it to the WRONG London with no signal anywhere that this
    happened. Flag that specific shape loudly (still keep the chip; there
    is nothing safer to do with no country in the prompt) rather than let
    it look identical to the ordinary, unambiguous "still resolves" case.

    r9 (MYS-401 r4, Codex P1): condition (b) -- "does the prompt still
    resolve to a surviving city" -- used the same plain substring test as
    condition (a). That was consistent with `expand()`'s OWN resolution at
    the time (also plain substring), but MYS-401 later switched `expand()`
    to the stricter, word-boundary `_matches_city_as_standalone_word`
    (now defined above, in this module, for exactly this reason) --
    without updating this filter to match, the two silently drifted apart.
    A chip could survive here on a substring match ("York" found inside a
    prompt mentioning "Yorkshire") and then still get rejected by
    `expand()`'s stricter scan and fall back to `cities[0]` -- the precise
    orphaned-fallback defect this whole filter exists to prevent, just
    reached via a different door. Condition (b) now calls the SAME
    predicate `expand()` calls, so "this filter says it resolves" and
    "`expand()` actually resolves it" can no longer disagree. Condition
    (a) is deliberately left as plain substring -- it only decides whether
    to evaluate (b) at all, not whether a chip survives, and over-firing
    there (Nice/nice-restaurants) just means an unnecessary (b) check, not
    a wrong drop.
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
        matched_removed = {name for name in removed_names if name in prompt_lower} if prompt_lower else set()
        if not matched_removed:
            # Either city-agnostic (empty prompt, intentionally resolves via
            # expand()'s own cities[0] fallback) or doesn't name anything
            # this pass removed -- not this guard's concern either way.
            kept.append(chip)
            continue
        # r9: mirror expand()'s ACTUAL resolution -- the same standalone-
        # word predicate, not a plain substring test -- so this filter's
        # "still resolves to a survivor" agrees with what expand() will
        # really do with this exact prompt.
        matched_surviving = {
            name
            for name in surviving_names
            if _matches_city_as_standalone_word(
                name, prompt, other_city_names=surviving_names - {name}
            )
        } if isinstance(prompt, str) else set()
        if matched_surviving:
            # Names a removed city by substring, but the prompt ALSO still
            # resolves (standalone-word) to a surviving city's name --
            # expand() will resolve it to that survivor, same as it
            # always has. Not the orphaned-fallback-to-cities[0] defect
            # this guard exists to prevent.
            for name in matched_removed & matched_surviving:
                removed_countries = removed_countries_by_name.get(name, set())
                surviving_countries = surviving_countries_by_name.get(name, set())
                if any(
                    rc is not None and sc is not None and rc != sc
                    for rc in removed_countries
                    for sc in surviving_countries
                ):
                    # r8: a genuine cross-country name collision -- the
                    # surviving match expand() will actually use may not be
                    # the city this chip meant. Can't resolve it (no
                    # country in free text); flag it so it's visible.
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
            is exempt from ``drop_unclaimed_screen_stops``, as expansions are:
            its formatter writes no ``screen_claim``, so on a film or series
            every stop would arrive unclaimed and the outing would come back
            empty (Eng Lead + Codex on ai#336).

    Returns:
        (itinerary_dict, suggestions_list) tuple or None
    """
    grounding_text = state_accessor.grounding_research_text
    # An empty grounding_text means either "no discovery ran" or "every
    # discovery payload is unverified"; only the second must fail closed.
    evidence_disqualified = state_accessor.all_discovery_unverified

    def _finalize(itinerary_dict, suggestions):
        # ai-private#99: the composer once wrote "S\u0006dermalm" (its own bad
        # JSON escape). First, so every guard below reads clean text; here, not
        # at validation, because every path (envelope, legacy, text fallback)
        # and every cache replay ends in _finalize, once per composition.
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
            )
        # QA 2026-12-09: a visitor centre or author site is never "in the
        # book" (Rebecca: the Daphne du Maurier Literary Centre was literal).
        if state_accessor.work_kind not in _SCREEN_WORK_KINDS:
            itinerary_dict = cap_literal_on_author_sites(
                itinerary_dict,
                landmark_discovery,
                getattr(state_accessor, "author_sites", None),
                author=getattr(state_accessor, "author", "") or "",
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
        # 2026-12-09: "set here" in a city the research knows only as a
        # filming location is a setting inferred from filming (Ischia for the
        # invented Mongibello).
        itinerary_dict = demote_set_here_in_filming_only_cities(
            itinerary_dict,
            state_accessor.work_kind,
            getattr(state_accessor, "book_context", None),
        )
        # QA 2026-12-09 (Notting Hill): a "set here" stop whose own reason
        # says it was used as a filming location is "filmed here".
        itinerary_dict = demote_set_here_described_as_filming(
            itinerary_dict, state_accessor.work_kind, story_only
        )
        strong_set_here = strong_set_here_stops(itinerary_dict, state_accessor.work_kind)
        itinerary_dict = downgrade_ungrounded_match_types(
            itinerary_dict, grounding_text, evidence_disqualified
        )
        demote_set_here_that_lost_grounding(strong_set_here)
        # Taken before the screen drops below, which can empty a city too
        # (Codex P2 on #336): its chips must go with it.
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
        # QA 2026-12-10: a working hospital or care unit is not a stop.
        if flow != "local_atmosphere":
            itinerary_dict = drop_care_facility_stops(itinerary_dict)
        # QA 2026-12-10 (item 90): a stop that is only its town's name is no stop.
        itinerary_dict = drop_town_only_screen_stops(itinerary_dict, state_accessor.work_kind)
        # services#378 (2026-12-10): the same for a book, unless the book names that town.
        if state_accessor.work_kind not in _SCREEN_WORK_KINDS and flow != "local_atmosphere":
            itinerary_dict = drop_town_only_book_stops(itinerary_dict, landmark_discovery)
        if flow != "local_atmosphere":
            # 2026-12-09: an unclaimed stop that already carries "set here"
            # evidence in a story-location city keeps its place (Gatsby 2013,
            # New York). After the book-path downgrade, so its source held up.
            itinerary_dict = claim_evidenced_setting_stops(
                itinerary_dict,
                state_accessor.work_kind,
                getattr(state_accessor, "book_context", None),
            )
            itinerary_dict = drop_unclaimed_screen_stops(
                itinerary_dict, state_accessor.work_kind, keep=unconfirmed
            )
        itinerary_dict = reconcile_stop_city_grouping(itinerary_dict)
        # QA 2026-12-10 (item 99): one building is one stop.
        itinerary_dict = merge_same_address_stops(itinerary_dict)
        # QA 2026-12-09: a city's days cover its stops (a full_day stop is a
        # day; Notting Hill had 5 stops, one of them full_day, in "2 days").
        itinerary_dict = fit_days_to_stops(itinerary_dict)
        # MYS-660 r6/r7: a city the guards above just removed can orphan a
        # suggestion chip that named it -- see _drop_suggestions_naming_
        # removed_cities's own doc comment for why that matters, and why it
        # needs BOTH the removed and surviving identity sets (r7).
        identities_after = _city_names(itinerary_dict)
        removed_identities = identities_before - identities_after
        if removed_identities:
            suggestions = _drop_suggestions_naming_removed_cities(
                suggestions, removed_identities, identities_after
            )
            # QA 2026-12-10 (item 97): a town the guards dropped leaves the
            # headline and summary too ("across Sydney and Goulburn").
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
        itinerary_dict = sanitize_itinerary_explanations(itinerary_dict)
        itinerary_dict = clear_screen_claims_unless_screen_work(
            itinerary_dict, state_accessor.work_kind
        )
        itinerary_dict = stamp_screen_world(
            itinerary_dict, state_accessor.work_kind, state_accessor.book_context
        )
        # Prompt v7: bold the book's known names in code and keep at most one
        # verified model pick per field (core/reading_highlights.py). Runs
        # last, on the text the page will actually show.
        # QA 2026-12-10: a known multi-word place written all lowercase
        # ("long island") gets its own case back, before highlights match.
        itinerary_dict = restore_itinerary_place_case(
            itinerary_dict, getattr(state_accessor, "book_context", None)
        )
        itinerary_dict = apply_reading_highlights(
            itinerary_dict, names_from_state(state_accessor)
        )
        # Codex on ai#390: the steps above also add text the first pass never
        # saw (backfilled book places from discovery, the screen world's name
        # from research), so the journey is cleaned once more on its way out.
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


def extract_expansion_from_state(state_accessor) -> Optional[dict]:
    """Extract and validate the last expansion result from session state."""
    expansion = downgrade_unsupported_set_here_claims(
        sanitize_expansion_explanations(
            validate_expansion_result(state_accessor.last_expansion)
        ),
        state_accessor.work_kind,
        stops_path="expansion",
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

# 1-2 token titles require every token in the grounding text; 3+ token titles
# tolerate exactly this many missing tokens, which absorbs surface variants
# like "The Grand Pump Room" vs "Pump Room". A flat overlap ratio is
# deliberately avoided: it would let long titles pass with several unsupported
# tokens, and long place names are where scattered-word false matches bite.
_GROUNDING_MAX_MISSING = 1


def grounding_token_set(text: object) -> frozenset:
    """Tokenize grounding text once for repeated is_title_grounded() checks.

    Word tokens (unicode-aware, lowercased, punctuation stripped). An empty
    result means "no usable evidence" — every caller treats that as its
    fail-open branch, same as the old empty-string check.
    """
    if not isinstance(text, str):
        return frozenset()
    return frozenset(re.findall(r"\w+", text.lower()))


def is_title_grounded(title: object, haystack_tokens: frozenset) -> bool:
    """Shared grounding-match primitive for the output-side guards.

    Token containment replacing naive substring matching, which failed in
    both directions: "The Mill" false-matched any text containing the
    substring (e.g. "the millionaire"), while a grounded "The Grand Pump
    Room" was missed when the research said "Pump Room". Matching on whole
    word tokens fixes the former; tolerating at most one missing token on
    3+ token titles fixes the latter. The allowance is a fixed count, not a
    ratio, so a long title cannot pass on scattered partial support.

    A title with no significant tokens (empty/None/articles-only) is never
    grounded — identical to the old empty-normalized-title behavior.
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

    OBSERVATION ONLY — returns counts and mutates nothing. It exists to answer
    a question we currently cannot: the discovery *formatters* turn researcher
    prose into the structured payloads that every downstream stage then treats
    as ground truth, and nothing checks that a formatted place was actually
    found by the researcher. A fabrication entering there is laundered into
    fact by the time the composer sees it.

    Note the deliberate asymmetry with the composer-stage guard
    (``downgrade_ungrounded_match_types``), which DOES act on its finding.
    That guard is safe to enforce because the composer's haystack is exactly
    its own input, so a miss is unambiguously an invention. Here the haystack
    is free-form researcher prose, so a miss may equally be the token rule
    being strict about a paraphrase. We measure first and decide enforcement
    from the numbers.

    Returns ``{payload_key: (grounded, total)}``, or None when there is no
    usable evidence — no researcher text (fail-open, same rule as every other
    grounding guard here) or no entries at all. A None means "cannot say",
    never "nothing was grounded"; the caller logs the two cases apart.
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

    The book-recommendation formatter is tool-less and instructed never to
    invent books, but as a defensive post-validation we drop any recommendation
    whose title is not grounded in the researcher candidate text (per the
    ``is_title_grounded`` token-overlap rule). This
    is the output-side complement to relaxing the schema floor: relaxing the
    floor removes the *pressure* to fabricate; this removes any title that was
    fabricated anyway.

    Conservative and fail-open by design (it must never make results worse):
      * No researcher text captured -> return ``rec_data`` unchanged (we cannot
        prove anything is ungrounded, so we never drop on missing evidence).
      * Filtering that would drop *every* recommendation -> return ``rec_data``
        unchanged (treat as a capture/formatting mismatch, never surface empty).
      * Otherwise return the grounded subset with ``limited_matches=True`` so the
        caller can signal an honest "fewer real matches" state instead of padding.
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

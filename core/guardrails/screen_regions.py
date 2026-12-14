"""A screen journey's regions must stand on the work's own places (ai-private#106).

For a film or series, discovery's context research (``ScreenResearch`` in
``state["book_context"]``) lists the places the sources tie to the work itself:
``story_locations`` (the story happens there) and ``filming_locations`` (scenes
were shot there). Those two lists are the evidence. A region that touches
neither is not a place of this work, whatever the region analyzer grouped: the
case that prompted this was an original film whose only "region" was its
director's birthplace.

Why an evidence check and not a biography detector: the creator's birthplace
shows up in free text ("grew up near", "early life", "hometown") in any
language and phrasing, so a keyword list would miss cases and also catch
honest ones. The research lists are typed fields the context formatter fills
only from its sources, and a region either touches them or it does not.

A region is kept when one of its cities, its ``primary_locality`` or its
``admin_area`` appears, as whole words, in an evidence entry ("Dubrovnik" in
"Dubrovnik Old Town, Croatia"), or an entry's leading place appears in one of
them ("New York" in "New York City"). A bare country entry ("Norway") keeps a
region in that country: the sources said no more than that. A region is also
kept when its own ``highlights`` text names an evidence entry's leading place
of two or more words (ai-private#143 follow-up, Star Wars 1977 on prod: the
research listed "Desolation Canyon, United States" and "Elstree Studios, United
Kingdom", the regions were "Death Valley National Park, USA" and "Borehamwood,
England", and both regions were dropped although their highlights named those
very places). One-word heads do not count there, so a biography region's text
that happens to name a city of the work ("grew up near Oslo") is not enough.
When there is no
evidence at all, every region goes and discovery returns its usual empty
outcome (``NoRegions``) rather than places that are not the work's.

Books never reach this module's checks.
"""

import re
import unicodedata
from typing import Iterable, List, Optional, Tuple

from common.logging import get_logger
from core.guardrails.screen_claims import SCREEN_WORK_KINDS
from models.place_key import resolve_country_name, transliterate

logger = get_logger("storyland.guardrails.screen_regions")

_EVIDENCE_KEYS = ("story_locations", "filming_locations")


def _tokens(text: object) -> List[str]:
    if not isinstance(text, str):
        return []
    # Letters NFKD leaves whole ("ł", "ø", "đ", "æ") are transliterated first,
    # so "Łódź" matches "Lodz" and "Tromsø" matches "Tromso" (Codex P2 on 551ea79).
    decomposed = unicodedata.normalize("NFKD", transliterate(text).casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.findall(r"\w+", plain)


def _contains(hay: List[str], needle: List[str]) -> bool:
    n = len(needle)
    return bool(n) and any(hay[i : i + n] == needle for i in range(len(hay) - n + 1))


def screen_evidence(book_context: object) -> List[str]:
    """The work's own places from the context research; ``[]`` when there are none."""
    if not isinstance(book_context, dict):
        return []
    places: List[str] = []
    for key in _EVIDENCE_KEYS:
        values = book_context.get(key)
        if isinstance(values, list):
            places.extend(v for v in values if isinstance(v, str) and v.strip())
    return places


def _region_terms(region: dict) -> Tuple[List[List[str]], List[List[str]], set]:
    """(place terms, country terms, resolved country codes) of a region."""
    places: List[List[str]] = []
    countries: List[List[str]] = []
    codes = set()
    for city in region.get("cities") or []:
        if isinstance(city, dict):
            places.append(_tokens(city.get("name")))
            countries.append(_tokens(city.get("country")))
            codes.add(resolve_country_name(city.get("country")))
    places.append(_tokens(region.get("primary_locality")))
    places.append(_tokens(region.get("admin_area")))
    codes.discard(None)
    return [p for p in places if p], [c for c in countries if c], codes


def region_has_evidence(region: object, evidence: Iterable[str]) -> bool:
    """Whether ``region`` touches one of the work's evidenced places."""
    if not isinstance(region, dict):
        return False
    places, countries, country_codes = _region_terms(region)
    described = _tokens(region.get("highlights"))
    for entry in evidence:
        parts = [_tokens(part) for part in entry.split(",")]
        parts = [p for p in parts if p]
        if not parts:
            continue
        whole = _tokens(entry)
        head = parts[0]
        if any(_contains(whole, term) or _contains(term, head) for term in places):
            return True
        if len(head) >= 2 and _contains(described, head):
            return True
        if len(parts) == 1 and (
            any(head == country for country in countries)
            # "United Kingdom" and "UK" are one country (Codex P2 on #336).
            or resolve_country_name(entry) in country_codes
        ):
            return True
    return False


def story_location_evidence(book_context: object) -> List[str]:
    """The research's ``story_locations`` that name a place smaller than a country.

    A bare country entry ("Italy") is enough to keep a region in discovery, but
    it says nothing about which city the story happens in, so it is no evidence
    for calling a stop "set here" (``claim_evidenced_setting_stops``).
    """
    if not isinstance(book_context, dict):
        return []
    values = book_context.get("story_locations")
    if not isinstance(values, list):
        return []
    return [
        v
        for v in values
        if isinstance(v, str)
        and v.strip()
        and not ("," not in v and resolve_country_name(v.strip()) is not None)
    ]


def city_is_story_location(city: object, evidence: Iterable[str]) -> bool:
    """Whether a composed city matches one of the story's own places."""
    if not isinstance(city, dict):
        return False
    region = {"cities": [{"name": city.get("name"), "country": city.get("country")}]}
    return region_has_evidence(region, evidence)


def keep_evidenced_screen_regions(
    region_analysis: Optional[dict], work_kind: object, book_context: object
) -> Tuple[Optional[dict], int]:
    """Drop a screen work's regions that touch none of its evidenced places.

    Returns ``(region_analysis, dropped)``. For a book, or a payload with no
    region list, it returns the input unchanged and ``0``. Otherwise it returns
    a shallow copy with only the evidenced regions. It never mutates the input.
    """
    if work_kind not in SCREEN_WORK_KINDS or not isinstance(region_analysis, dict):
        return region_analysis, 0
    regions = region_analysis.get("regions")
    if not isinstance(regions, list):
        return region_analysis, 0
    evidence = screen_evidence(book_context)
    kept = [r for r in regions if region_has_evidence(r, evidence)]
    dropped = len(regions) - len(kept)
    if not dropped:
        return region_analysis, 0
    logger.info(
        "screen_regions_dropped",
        dropped=dropped,
        kept=len(kept),
        evidence_places=len(evidence),
        reason="no_filming_or_story_location",
    )
    return {**region_analysis, "regions": kept}, dropped

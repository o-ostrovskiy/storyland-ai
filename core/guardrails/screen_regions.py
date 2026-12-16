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
kept when its own ``highlights`` name an evidence place that no region matches
directly, of two or more words, in the region's own country
(``_described_evidence``; Star Wars 1977 lost Death Valley and Elstree on prod
without it). When there is no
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
    for entry in evidence:
        parts = [_tokens(part) for part in entry.split(",")]
        parts = [p for p in parts if p]
        if not parts:
            continue
        whole = _tokens(entry)
        head = parts[0]
        if any(_contains(whole, term) or _contains(term, head) for term in places):
            return True
        if len(parts) == 1 and (
            any(head == country for country in countries)
            # "United Kingdom" and "UK" are one country (Codex P2 on #336).
            or resolve_country_name(entry) in country_codes
        ):
            return True
    return False


def _described_evidence(region: dict, unclaimed: Iterable[str]) -> bool:
    """Whether the region's own highlights name an evidence place no region holds.

    ai-private#143 follow-up (Star Wars 1977 on prod): the research named Death
    Valley by its spots ("Desolation Canyon, United States") and the studio as
    "Elstree Studios, United Kingdom", so the regions "Death Valley, USA" and
    "Hertfordshire, England" matched nothing and were dropped, although their
    highlights named those very places. Three conditions keep this from
    letting a biography region back in (Codex P2 on #372: "grew up in
    Cincinnati before moving to New York, where the film is set"):
    the entry is one that NO region matches directly (New York usually has its
    own region), its leading place has two or more words, and the entry's
    country is the region's country.
    """
    if not isinstance(region, dict):
        return False
    described = _tokens(region.get("highlights"))
    _, _, country_codes = _region_terms(region)
    for entry in unclaimed:
        parts = [p.strip() for p in entry.split(",") if p.strip()]
        if len(parts) < 2:
            continue
        head = _tokens(parts[0])
        country = resolve_country_name(parts[-1])
        if len(head) >= 2 and country is not None and country in country_codes and _contains(described, head):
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


def filmed_elsewhere(city: object, stop: object, filming_locations: Iterable[str]) -> bool:
    """Whether the research puts every filming location away from this stop (ai-private#155).

    True only when the research places at least one filming location ("Centennial
    Park, Sydney, Australia") and none of them touches the stop: not its city,
    and no place in an entry smaller than a country is named by the stop's name
    or address (a stop filed under "Shibuya" has "Tokyo" in its address). An
    entry with no town ("Centennial Park") may be anywhere, so a list of only
    such entries proves nothing.
    """
    entries = [e for e in filming_locations if isinstance(e, str) and e.strip()]
    if not any("," in e for e in entries) or not isinstance(stop, dict):
        return False
    if city_is_story_location(city, entries):
        return False
    own = [_tokens(stop.get(key)) for key in ("name", "address") if isinstance(stop.get(key), str)]
    for entry in entries:
        for part in entry.split(","):
            place = _tokens(part)
            if place and resolve_country_name(part.strip()) is None and any(_contains(t, place) for t in own):
                return False
    return True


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
    direct = [r for r in regions if region_has_evidence(r, evidence)]
    unclaimed = [e for e in evidence if not any(region_has_evidence(r, [e]) for r in regions)]
    kept = [r for r in regions if r in direct or _described_evidence(r, unclaimed)]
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

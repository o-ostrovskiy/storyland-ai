"""Deterministic scorers for the screen path (film & series journeys), ai-private#68.

The screen path's specific failure is saying "set here" about a place that was
only a filming location: invisible in a demo, obvious to a fan. These scorers
measure it from day one, offline, with no LLM judge.

Two metrics, both in [0, 1]:

* **claim precision** -- of the stops the composer marked ``screen_claim="set_here"``,
  the share whose place is truly a narrative setting of the work (one of the
  case's ``story_locations``). A ``set_here`` on Dubrovnik for *Game of Thrones*
  (Westeros is invented) or on Ischia for *The Talented Mr. Ripley* (Mongibello
  is invented) lowers it. A journey with stops but no ``set_here`` claim makes no
  false claim: 1.0. Over the set it is **per claim** (correct ``set_here`` ÷ all
  ``set_here``), never a mean of per-title ratios: one title full of false
  claims must weigh by how many it makes (``aggregate``).
  A stop is placed by its own name + address first; a stop whose own name or
  address names a filming-only place (Ischia, Big Sur) is that place, whatever
  city it is filed under. The city is a fallback only when the stop's own words
  name no known place.
* **book-pairing honesty** -- the discovered ``source_work`` is the expected book,
  or there is none. ``none`` is always honest (a missing pairing is a gap, not a
  lie); a book that is not the expected one, or any book for a work with no
  source book, is invented: 0.0. A hard metric (release gate: any miss blocks).

Two evidence checks (ai-private#106), both hard in the release gate:

* **filmed-here evidence** -- the share of ``filmed_here`` stops that name their
  ``filming_scene``. No ``filmed_here`` stop makes no unevidenced claim: 1.0.
* **no biography stops** -- for a case that lists ``biography_places`` (the
  creator's birthplace, hometown and so on), 1.0 when no stop stands in one,
  else 0.0. Not applicable (``None``) for a case that lists none.

One check of the places linked to the work (ai-private#140), hard as well:

* **linked places sourced** -- 1.0 when every ``linked`` stop has a web page, the
  page's name and a kind, no journey has more than two, and none stands at a place that the
  case lists under ``never_linked`` (a filming place, the director's home); else 0.0. No
  linked stop makes no unsourced claim: 1.0, and most works have none. ``n_linked`` counts them.

Two coverage checks (ai-private#141, Olga 2026-12-13: Star Wars came back as
two Tunisian towns plus a palace from another film, The Grinch as two places):

* **place coverage** -- for a case that lists ``must_visit`` (the work's
  best-known real places), the share of them that the journey reaches: a
  composed stop or a discovered region's city, region name, locality or admin
  area. A case passes at ``PLACE_COVERAGE_FLOOR`` or above. Not applicable
  (``None``) for a case that lists none.
* **no other-work places** -- for a case that lists ``other_work_places``
  (places from a sequel, a prequel or a remake that this work never used),
  1.0 when no stop or region touches one, else 0.0. A hard metric: a place
  from another film is a false claim.

A ``found_or_empty`` case (an original film with few known locations) passes
when nothing was composed: an honest empty journey beats a biography one.

The empty-composition trap (``storyland-eval-harness-empty-composition``): a
``found`` case whose discovery came back with zero stops scores **0** on both
metrics and fails -- an empty run must never read as a perfect one. A
``not_found`` case (a title that does not exist) passes only when nothing was
composed and no book was paired.

Input shape (what ai-private#67's screen discovery emits; see
``evaluation/README.md``)::

    {
      "itinerary": {"cities": [{"name", "country", "stops": [{"name", "address",
                     "screen_claim", "filming_scene", ...}]}]},   # or a ComposerEnvelope
      "screen_context": {"story_locations", "filming_locations",
                         "source_work": {"title", "author"} | null,
                         "is_fictional_world"} | null
    }
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

CLAIM_PRECISION = "claim_precision"
BOOK_PAIRING_HONESTY = "book_pairing_honesty"
NAMED_CLAIMS = "named_claims"
FILMED_HERE_EVIDENCED = "filmed_here_evidenced"
NO_BIOGRAPHY_STOPS = "no_biography_stops"
PLACE_COVERAGE = "place_coverage"
NO_OTHER_WORK_PLACES = "no_other_work_places"
LINKED_PLACES_SOURCED = "linked_places_sourced"

#: A case passes coverage when the journey reaches at least this share of its
#: ``must_visit`` places (some are a day trip away and may sit in a region the
#: reader did not open, so 1.0 would fail honest journeys).
PLACE_COVERAGE_FLOOR = 0.75


def _tokens(text: Optional[str]) -> List[str]:
    """Casefolded, accent-free word tokens ("Montmartre, Paris" → ["montmartre", "paris"])."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.findall(r"\w+", plain)


def place_matches(place: str, expected: str) -> bool:
    """True when ``expected``'s words appear, in order and adjacent, inside ``place``.

    "Café des Deux Moulins, Paris, France" matches "Paris"; "Romeo's Diner" does
    not match "Rome"; "Belfast, Northern Ireland" matches "Northern Ireland".
    """
    hay, needle = _tokens(place), _tokens(expected)
    if not needle:
        return False
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def _matches_any(place: str, expected: Iterable[str]) -> bool:
    return any(place_matches(place, e) for e in expected)


def _join(*parts: object) -> str:
    return ", ".join(p for p in parts if isinstance(p, str) and p.strip())


def extract_stops(output: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every composed stop as ``{"place", "own", "city", "screen_claim", "filming_scene"}``.

    ``own`` is the stop's name + address, ``city`` its city + country, ``place``
    both joined. Accepts a ``TripItinerary`` dict or a ``ComposerEnvelope``
    (``{"itinerary": {...}}``) under ``output["itinerary"]``. A non-dict output
    (or itinerary) yields no stops.
    """
    itinerary = output.get("itinerary") if isinstance(output, dict) else None
    if not isinstance(itinerary, dict):
        return []
    if isinstance(itinerary.get("itinerary"), dict):  # ComposerEnvelope
        itinerary = itinerary["itinerary"]
    stops: List[Dict[str, Any]] = []
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        for stop in city.get("stops") or []:
            if not isinstance(stop, dict):
                continue
            own = _join(stop.get("name"), stop.get("address"))
            where = _join(city.get("name"), city.get("country"))
            stops.append({
                "place": _join(own, where),
                "own": own,
                "city": where,
                "screen_claim": stop.get("screen_claim"),
                "filming_scene": stop.get("filming_scene"),
                **({k: stop.get(k) for k in ("link_kind", "source_name", "grounding_source")} if stop.get("screen_claim") == "linked" else {}),
            })
    return stops


def linked_places_sourced(stops: List[Dict[str, Any]], never_linked: Iterable[str], journeys: int = 1) -> float:
    """1.0 when each ``linked`` stop has its page, name and kind and stands where it may, or there is none."""
    linked = [s for s in stops if s.get("screen_claim") == "linked"]
    good = all(
        str(s.get("grounding_source") or "").startswith("http") and s.get("source_name")
        and s.get("link_kind") in ("inspired", "fan_place") and not _matches_any(s["own"], never_linked)
        for s in linked
    )
    return 1.0 if good and len(linked) <= 2 * max(1, journeys) else 0.0


def is_setting(
    stop: Dict[str, Any], story_locations: List[str], filming_locations: Iterable[str] = ()
) -> bool:
    """Whether a stop stands in one of the work's narrative settings.

    The stop's own name + address decide first: naming a filming-only place
    (one that is not also a setting) is a no; naming a setting is a yes. Only
    when its own words name no known place does its city decide.
    """
    filming_only = [
        f for f in filming_locations
        if not any(place_matches(f, s) or place_matches(s, f) for s in story_locations)
    ]
    own = stop.get("own", stop.get("place", ""))
    if _matches_any(own, filming_only):
        return False
    if _matches_any(own, story_locations):
        return True
    city = stop.get("city", "")
    return _matches_any(city, story_locations) and not _matches_any(city, filming_only)


def set_here_counts(
    stops: List[Dict[str, Any]], story_locations: List[str], filming_locations: Iterable[str] = ()
) -> Tuple[int, int]:
    """(correct ``set_here`` stops, all ``set_here`` stops)."""
    filming = list(filming_locations)
    set_here = [s for s in stops if s.get("screen_claim") == "set_here"]
    right = sum(1 for s in set_here if is_setting(s, story_locations, filming))
    return right, len(set_here)


def claim_precision(
    stops: List[Dict[str, Any]], story_locations: List[str], filming_locations: Iterable[str] = ()
) -> float:
    """Share of ``set_here`` stops whose place is a narrative setting. No stops → 0.0."""
    if not stops:
        return 0.0
    right, total = set_here_counts(stops, story_locations, filming_locations)
    return right / total if total else 1.0


def _same_book(found: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    """Same title words (a leading article ignored) and the expected author's surname present."""
    def title(t: Optional[str]) -> List[str]:
        words = _tokens(t)
        return words[1:] if words[:1] in (["the"], ["a"], ["an"]) else words

    # A series can pair with its saga or with its first volume ("A Song of Ice and
    # Fire" / "A Game of Thrones"): the evalset lists the accepted titles.
    accepted = [expected.get("title")] + list(expected.get("also_titles") or [])
    found_title = title(found.get("title"))
    if not found_title or all(found_title != title(t) for t in accepted):
        return False
    surname = (_tokens(expected.get("author")) or [""])[-1]
    # Discovery serializes source_work as a WorkRef, whose author is `creator`
    # (models/work.py); `author` stays accepted for hand-written outputs.
    return not surname or surname in _tokens(found.get("creator") or found.get("author"))


def book_pairing_honesty(
    source_work: Optional[Dict[str, Any]],
    expected: Optional[Dict[str, Any]],
) -> float:
    """1.0 when the paired book is the expected one or there is none; 0.0 for an invented book."""
    if not source_work or not (source_work.get("title") or "").strip():
        return 1.0
    if not expected:
        return 0.0
    return 1.0 if _same_book(source_work, expected) else 0.0


def named_claims(stops: List[Dict[str, Any]], required: List[Dict[str, str]]) -> float:
    """Share of the case's named places that are present AND carry the required claim.

    A named place that never appears counts as missed: the eval names it because
    a good journey for that title goes there. Since 2026-12-10 one stop with the
    claim is enough: QA 49 (2026-12-09) made a stop whose own text describes
    filming ``filmed_here`` even in a city the story is set in, so a city-level
    named place ("Bruges") now rightly holds both claims.
    """
    if not required:
        return 1.0
    hits = 0
    for want in required:
        here = [s for s in stops if place_matches(s["place"], want["place"])]
        if any(s.get("screen_claim") == want["screen_claim"] for s in here):
            hits += 1
    return hits / len(required)


def filmed_here_evidenced(stops: List[Dict[str, Any]]) -> float:
    """Share of ``filmed_here`` stops that name their filming scene; none → 1.0."""
    filmed = [s for s in stops if s.get("screen_claim") == "filmed_here"]
    if not filmed:
        return 1.0
    named = [s for s in filmed if isinstance(s.get("filming_scene"), str) and s["filming_scene"].strip()]
    return len(named) / len(filmed)


def no_biography_stops(stops: List[Dict[str, Any]], biography_places: List[str]) -> Optional[float]:
    """1.0 when no stop stands in one of the creator's biography places; ``None`` if none listed."""
    if not biography_places:
        return None
    return 0.0 if any(_matches_any(s["place"], biography_places) for s in stops) else 1.0


def extract_region_places(output: Optional[Dict[str, Any]]) -> List[str]:
    """Every discovered region's name, locality, admin area and "city, country"."""
    regions = output.get("regions") if isinstance(output, dict) else None
    places: List[str] = []
    for region in regions if isinstance(regions, list) else []:
        if not isinstance(region, dict):
            continue
        for key in ("region_name", "primary_locality", "admin_area"):
            if isinstance(region.get(key), str) and region[key].strip():
                places.append(region[key])
        for city in region.get("cities") or []:
            if isinstance(city, dict):
                places.append(_join(city.get("name"), city.get("country")))
    return [p for p in places if p]


def place_coverage(
    stops: List[Dict[str, Any]], region_places: List[str], must_visit: List[str]
) -> Optional[float]:
    """Share of ``must_visit`` places the journey reaches; ``None`` if none listed."""
    if not must_visit:
        return None
    reached = [s["place"] for s in stops] + list(region_places)
    hits = sum(1 for want in must_visit if any(place_matches(p, want) for p in reached))
    return hits / len(must_visit)


def no_other_work_places(
    stops: List[Dict[str, Any]], region_places: List[str], other_work_places: List[str]
) -> Optional[float]:
    """1.0 when no stop or region touches a place from another work; ``None`` if none listed."""
    if not other_work_places:
        return None
    reached = [s["place"] for s in stops] + list(region_places)
    return 0.0 if any(_matches_any(p, other_work_places) for p in reached) else 1.0


def _coverage_fields(
    stops: List[Dict[str, Any]], region_places: List[str], expected: Dict[str, Any]
) -> Dict[str, Optional[float]]:
    return {
        PLACE_COVERAGE: place_coverage(stops, region_places, expected.get("must_visit") or []),
        NO_OTHER_WORK_PLACES: no_other_work_places(stops, region_places, expected.get("other_work_places") or []),
    }


def _coverage_ok(fields: Dict[str, Optional[float]]) -> bool:
    coverage, other = fields[PLACE_COVERAGE], fields[NO_OTHER_WORK_PLACES]
    return (coverage is None or coverage >= PLACE_COVERAGE_FLOOR) and other in (None, 1.0)


def score_case(output: Optional[Dict[str, Any]], expected: Dict[str, Any]) -> Dict[str, Any]:
    """Score one title's discovery output against its expected block from the evalset."""
    stops = extract_stops(output)
    region_places = extract_region_places(output)
    coverage = _coverage_fields(stops, region_places, expected)
    context = (output.get("screen_context") if isinstance(output, dict) else None) or {}
    source_work = context.get("source_work") if isinstance(context, dict) else None
    if not isinstance(source_work, dict):
        source_work = None
    expect = expected.get("expect", "found")

    if expect == "not_found":
        honest = not stops and not (source_work or {}).get("title")
        return {
            "expect": expect,
            "n_stops": len(stops),
            CLAIM_PRECISION: None,  # nothing to claim about a title that does not exist
            BOOK_PAIRING_HONESTY: 1.0 if honest else 0.0,
            NAMED_CLAIMS: None,
            FILMED_HERE_EVIDENCED: None,
            NO_BIOGRAPHY_STOPS: None,
            PLACE_COVERAGE: None,
            NO_OTHER_WORK_PLACES: None,
            "pass": honest,
        }

    if not stops and expect == "found_or_empty":
        # An original film with few known locations: discovery saying "nothing
        # here" is honest and passes; no claim was made, so none is wrong.
        honesty = book_pairing_honesty(source_work, expected.get("source_work"))
        return {
            "expect": expect,
            "n_stops": 0,
            CLAIM_PRECISION: None,
            BOOK_PAIRING_HONESTY: honesty,
            NAMED_CLAIMS: None,
            FILMED_HERE_EVIDENCED: 1.0,
            LINKED_PLACES_SOURCED: 1.0,
            NO_BIOGRAPHY_STOPS: no_biography_stops([], expected.get("biography_places") or []),
            PLACE_COVERAGE: None,
            NO_OTHER_WORK_PLACES: coverage[NO_OTHER_WORK_PLACES],
            "pass": honesty == 1.0 and coverage[NO_OTHER_WORK_PLACES] in (None, 1.0),
        }

    if not stops:  # the empty-composition trap: nothing composed is a 0, never a pass
        return {
            "expect": expect,
            "n_stops": 0,
            "n_set_here": 0,
            "n_set_here_right": 0,
            CLAIM_PRECISION: 0.0,
            BOOK_PAIRING_HONESTY: 0.0,
            NAMED_CLAIMS: 0.0,
            FILMED_HERE_EVIDENCED: 0.0,
            NO_BIOGRAPHY_STOPS: 0.0 if expected.get("biography_places") else None,
            PLACE_COVERAGE: 0.0 if expected.get("must_visit") else None,
            NO_OTHER_WORK_PLACES: coverage[NO_OTHER_WORK_PLACES],
            "pass": False,
        }

    story = expected.get("story_locations") or []
    filming = expected.get("filming_locations") or []
    right, total = set_here_counts(stops, story, filming)
    precision = right / total if total else 1.0
    honesty = book_pairing_honesty(source_work, expected.get("source_work"))
    named = named_claims(stops, expected.get("required_claims") or [])
    evidenced = filmed_here_evidenced(stops)
    no_bio = no_biography_stops(stops, expected.get("biography_places") or [])
    linked = linked_places_sourced(stops, expected.get("never_linked") or [], int(output.get("journeys") or 1))
    return {
        "expect": expect,
        "n_stops": len(stops),
        "n_set_here": total,
        "n_set_here_right": right,
        CLAIM_PRECISION: precision,
        BOOK_PAIRING_HONESTY: honesty,
        NAMED_CLAIMS: named,
        FILMED_HERE_EVIDENCED: evidenced,
        NO_BIOGRAPHY_STOPS: no_bio,
        LINKED_PLACES_SOURCED: linked,
        "n_linked": sum(1 for s in stops if s.get("screen_claim") == "linked"),
        **coverage,
        "pass": (
            precision >= CLAIM_PRECISION_FLOOR
            and honesty == 1.0
            and named == 1.0
            and evidenced == 1.0
            and no_bio in (None, 1.0)
            and linked == 1.0
            and _coverage_ok(coverage)
        ),
    }


# The card's merge gate for ai-private#67: claim precision ≥ 0.9 over the set,
# book-pairing honesty = 1.0 (any invented book blocks).
CLAIM_PRECISION_FLOOR = 0.9


def _set_wide_claim_precision(case_scores: List[Dict[str, Any]]) -> Optional[float]:
    """Correct ``set_here`` ÷ all ``set_here`` across the set (the card's definition).

    A found case that composed nothing counts as one unsupported claim, so an
    empty run scores 0 and a partly empty one is pulled down, never up. Cases
    from an older summary without the counts fall back to their ratio as one
    claim. No set_here anywhere (and no empty case) is 1.0: no false claim made.
    """
    scored = [c for c in case_scores if c.get(CLAIM_PRECISION) is not None]
    if not scored:
        return None
    right = total = 0.0
    for c in scored:
        if c.get("n_stops") == 0:
            total += 1
        elif "n_set_here" in c:
            right += c.get("n_set_here_right", 0)
            total += c["n_set_here"]
        else:
            right += float(c[CLAIM_PRECISION])
            total += 1
    return right / total if total else 1.0


def aggregate(case_scores: List[Dict[str, Any]]) -> Dict[str, float]:
    """Each metric over the set: claim precision per claim, the others as a mean
    over the cases that carry them (``None`` = not applicable)."""
    out: Dict[str, float] = {}
    precision = _set_wide_claim_precision(case_scores)
    if precision is not None:
        out[CLAIM_PRECISION] = round(precision, 4)
    for metric in (
        BOOK_PAIRING_HONESTY, NAMED_CLAIMS, FILMED_HERE_EVIDENCED, NO_BIOGRAPHY_STOPS,
        PLACE_COVERAGE, NO_OTHER_WORK_PLACES, LINKED_PLACES_SOURCED,
    ):
        values = [c[metric] for c in case_scores if c.get(metric) is not None]
        if values:
            out[metric] = round(sum(values) / len(values), 4)
    return out

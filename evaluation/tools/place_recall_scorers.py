"""Place recall and filler rate for book→place discovery (storyland-ai-private#109).

Two numbers, measured against the gold lists in ``place_recall_v1.evalset.json``:

- **place recall** — the share of a book's gold places that our output names.
  Reported over IN_BOOK gold (places the novel itself puts a scene in — the
  headline number) and over all gold (IN_BOOK + MODEL: prototypes, author
  sites, film locations).
- **filler rate** — the share of our stops whose only link to the book is
  mood ("reflects the themes"), as labelled by the pinned judge.

Both are computed per stage, so a place found by discovery and dropped by the
composer shows up as *lost*, not as never found:

- ``discovery`` — the landmark researcher's landmarks plus the author sites;
- ``route`` — the stops of the composed itineraries (one compose per region,
  as the MCP route and the site compose them).

Matching a gold place to a returned stop is two-pass. A deterministic pass
first: every token of one of the gold place's names (its name or an alias)
appears in the stop's name + address, and the cities do not contradict. Then
the pinned judge (``llm_scorer._DEFAULT_JUDGE_MODEL``) sees only the gold
places still unmatched, so aliases the alias list misses ("Herzen House" =
"Griboyedov House") still count. The judge pass is optional (``judge=None``)
so unit tests and a key-less dry run stay offline.

Everything here is pure except the two ``*_judge`` helpers, which take the
model call as an injected callable.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from evaluation.tools.judge_prompts import (
    PLACE_RECALL_ALIAS_JUDGE_VERSION,
    PLACE_RECALL_FILLER_JUDGE_VERSION,
    load_judge,
)

IN_BOOK = "IN_BOOK"
MODEL = "MODEL"
STAGES = ("discovery", "route")

# Judge labels for one returned stop. Only "mood" counts as filler.
STOP_LABELS = ("scene", "author", "adaptation", "mood")
FILLER_LABEL = "mood"

# Words that carry no identity on their own. Dropped before token matching so
# "The Sherlock Holmes Museum" and "Sherlock Holmes Museum" agree.
_STOPWORDS = {
    "the", "a", "an", "of", "and", "in", "at", "on", "to",
    "de", "del", "della", "dei", "di", "da", "des", "du", "la", "le", "les",
    "el", "els", "l", "d", "s", "dos", "das", "do",
}

# A Callable that takes a prompt and returns the model's text answer.
JudgeFn = Callable[[str], str]


# ---------------------------------------------------------------------------
# Normalization and extraction
# ---------------------------------------------------------------------------

def normalize(text: Optional[str]) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def tokens(text: Optional[str]) -> List[str]:
    return [t for t in normalize(text).split() if t not in _STOPWORDS]


def _as_dict(value: Any) -> Any:
    """Session state may hold a payload as a JSON string; decode it if so."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return {}
    return value or {}


def discovery_stops(landmark_discovery: Any, author_sites: Any = None) -> List[Dict[str, Any]]:
    """Discovery-stage candidates: landmarks + author sites, as flat dicts."""
    out: List[Dict[str, Any]] = []
    landmarks = _as_dict(landmark_discovery)
    if isinstance(landmarks, dict):
        landmarks = landmarks.get("landmarks", [])
    for lm in landmarks or []:
        if not isinstance(lm, dict) or not lm.get("name"):
            continue
        out.append({
            "name": lm.get("name"),
            "city": lm.get("city") or "",
            "address": "",
            "why": lm.get("connection") or "",
            "kind": lm.get("landmark_type") or "",
            "source": "landmark",
        })
    sites = _as_dict(author_sites)
    if isinstance(sites, dict):
        sites = sites.get("author_sites", [])
    for site in sites or []:
        if not isinstance(site, dict) or not site.get("name"):
            continue
        out.append({
            "name": site.get("name"),
            "city": site.get("city") or "",
            "address": "",
            "why": site.get("type") or "",
            "kind": "author_site",
            "source": "author_site",
        })
    return out


def route_stops(itineraries: Iterable[Any]) -> List[Dict[str, Any]]:
    """Route-stage candidates: every stop of every composed itinerary.

    Accepts a TripItinerary dict or a ComposerEnvelope (``{"itinerary": ...}``).
    """
    out: List[Dict[str, Any]] = []
    for itin in itineraries or []:
        itin = _as_dict(itin)
        if isinstance(itin, dict) and "itinerary" in itin and "cities" not in itin:
            itin = itin.get("itinerary") or {}
        for city in (itin or {}).get("cities", []) or []:
            for stop in city.get("stops", []) or []:
                if not stop.get("name"):
                    continue
                out.append({
                    "name": stop.get("name"),
                    "city": city.get("name") or "",
                    "address": stop.get("address") or "",
                    "why": stop.get("reason") or "",
                    "kind": stop.get("match_type") or "",
                    "source": "route",
                })
    return out


# ---------------------------------------------------------------------------
# Deterministic matching
# ---------------------------------------------------------------------------

def _names(gold: Dict[str, Any]) -> List[str]:
    return [gold.get("name", "")] + list(gold.get("aliases") or [])


def _cities_compatible(gold_city: str, stop_city: str) -> bool:
    """Unknown on either side never contradicts; otherwise one must contain the other.

    Kept loose on purpose: "Saint Petersburg" vs "St Petersburg" and
    "Ischia" vs "Barano d'Ischia" must agree, while "Plaka" (Athens) vs
    "Plaka" (Crete) is left to the city a stop states.
    """
    g, s = normalize(gold_city), normalize(stop_city)
    if not g or not s:
        return True
    g, s = g.replace("saint ", "st "), s.replace("saint ", "st ")
    return g in s or s in g


def match_strength(gold: Dict[str, Any], stop: Dict[str, Any]) -> int:
    """Tokens in the longest gold name fully contained in the stop's name + address (0 = no match).

    The length is the tie-breaker of ``match_places``: when a broad gold place
    ("Tibidabo") and a specific one ("Avinguda del Tibidabo 32") both fit one
    stop, the specific one gets it.
    """
    if not _cities_compatible(gold.get("city", ""), stop.get("city", "")):
        return 0
    return _longest_name_in(gold, set(tokens(f"{stop.get('name', '')} {stop.get('address', '')}")))


def _longest_name_in(gold: Dict[str, Any], haystack: set) -> int:
    """Tokens in the longest name of ``gold`` whose every token is in ``haystack``."""
    if not haystack:
        return 0
    best = 0
    for name in _names(gold):
        needle = tokens(name)
        if needle and set(needle) <= haystack:
            best = max(best, len(set(needle)))
    return best


def deterministic_match(gold: Dict[str, Any], stop: Dict[str, Any]) -> bool:
    """True when one of the gold names is fully contained in the stop's name + address."""
    return match_strength(gold, stop) > 0


def match_places(
    gold_places: Sequence[Dict[str, Any]],
    stops: Sequence[Dict[str, Any]],
    judge: Optional[JudgeFn] = None,
    book: str = "",
) -> Dict[str, Optional[int]]:
    """Map each gold place name to the index of the stop that names it, or None."""
    # One-to-one: a returned stop counts for at most one gold place, so a single
    # stop never inflates recall twice. Strongest (most specific) pairs first; at
    # equal strength, a stop whose own name holds the gold name goes before one
    # that needs its address (ai-private#162: "The Moscow Kremlin" stands on "Red
    # Square", and must not be used up by the gold place Red Square).
    matches: Dict[str, Optional[int]] = {g["name"]: None for g in gold_places}
    pairs = []
    for gi, g in enumerate(gold_places):
        for si, stop in enumerate(stops):
            strength = match_strength(g, stop)
            by_name = _longest_name_in(g, set(tokens(stop.get("name", "")))) == strength
            pairs.append((strength, by_name, gi, si))
    pairs.sort(key=lambda p: (-p[0], not p[1], p[2], p[3]))
    used: set = set()
    for strength, _by_name, gi, si in pairs:
        name = gold_places[gi]["name"]
        if strength == 0:
            break
        if matches[name] is None and si not in used:
            matches[name] = si
            used.add(si)
    unmatched = [g for g in gold_places if matches[g["name"]] is None]
    free = [si for si in range(len(stops)) if si not in used]
    if judge is not None and unmatched and free:
        free_stops = [stops[si] for si in free]
        judged = judge_alias_matches(judge, book, unmatched, free_stops)
        for name, idx in judged.items():
            if name in matches and matches[name] is None and idx is not None and free[idx] not in used:
                matches[name] = free[idx]
                used.add(free[idx])
    return matches


# ---------------------------------------------------------------------------
# Judge helpers (the model call is injected)
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return json.loads(text)


def build_alias_prompt(book: str, unmatched: Sequence[Dict[str, Any]], stops: Sequence[Dict[str, Any]]) -> str:
    judge = load_judge(PLACE_RECALL_ALIAS_JUDGE_VERSION)
    gold_lines = "\n".join(
        judge["gold_line"].format(
            index=i, name=g["name"], aliases=", ".join(g.get("aliases") or []) or judge["no_aliases"],
            city=g.get("city", ""),
        )
        for i, g in enumerate(unmatched)
    )
    stop_lines = "\n".join(
        judge["stop_line"].format(
            index=j, name=s["name"], city=s.get("city", ""),
            address=judge["stop_address"].format(address=s["address"]) if s.get("address") else "",
        )
        for j, s in enumerate(stops)
    )
    return judge["prompt"].format(book=book, gold_lines=gold_lines, stop_lines=stop_lines)


def judge_alias_matches(
    judge: JudgeFn, book: str, unmatched: Sequence[Dict[str, Any]], stops: Sequence[Dict[str, Any]]
) -> Dict[str, Optional[int]]:
    """Ask the judge which returned stop (if any) is each unmatched gold place."""
    answer = _parse_json(judge(build_alias_prompt(book, unmatched, stops)))
    out: Dict[str, Optional[int]] = {}
    for row in answer.get("matches", []) if isinstance(answer, dict) else []:
        try:
            ref, stop = int(row.get("ref")), row.get("stop")
        except (TypeError, ValueError, AttributeError):
            continue
        if 0 <= ref < len(unmatched):
            valid = isinstance(stop, int) and 0 <= stop < len(stops)
            out[unmatched[ref]["name"]] = stop if valid else None
    return out


def build_filler_prompt(book: str, author: str, stops: Sequence[Dict[str, Any]]) -> str:
    judge = load_judge(PLACE_RECALL_FILLER_JUDGE_VERSION)
    stop_lines = "\n".join(
        judge["stop_line"].format(
            index=j, name=s["name"], city=s.get("city", ""), why=s.get("why", "")[: judge["why_max_chars"]]
        )
        for j, s in enumerate(stops)
    )
    return judge["prompt"].format(book=book, author=author, stop_lines=stop_lines)


def judge_stop_labels(judge: JudgeFn, book: str, author: str, stops: Sequence[Dict[str, Any]]) -> List[Optional[str]]:
    """One label per stop (None where the judge gave no valid label)."""
    if not stops:
        return []
    answer = _parse_json(judge(build_filler_prompt(book, author, stops)))
    labels: List[Optional[str]] = [None] * len(stops)
    for row in answer.get("labels", []) if isinstance(answer, dict) else []:
        try:
            idx = int(row.get("stop"))
        except (TypeError, ValueError, AttributeError):
            continue
        label = str(row.get("label", "")).strip().lower()
        if 0 <= idx < len(stops) and label in STOP_LABELS:
            labels[idx] = label
    return labels


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den else None


def score_stage(
    gold_places: Sequence[Dict[str, Any]],
    stops: Sequence[Dict[str, Any]],
    labels: Optional[Sequence[Optional[str]]] = None,
    matches: Optional[Dict[str, Optional[int]]] = None,
) -> Dict[str, Any]:
    """Recall and filler numbers for one stage of one book.

    ``labels`` are the judge's stop labels (None → filler rate not measured).
    ``matches`` comes from ``match_places``; without it the deterministic pass runs.
    """
    if matches is None:
        matches = match_places(gold_places, stops)
    in_book = [g for g in gold_places if g.get("label") == IN_BOOK]
    found = [g["name"] for g in gold_places if matches.get(g["name"]) is not None]
    found_in_book = [g["name"] for g in in_book if matches.get(g["name"]) is not None]
    labelled = [lab for lab in (labels or []) if lab is not None]
    filler = sum(1 for lab in labelled if lab == FILLER_LABEL)
    return {
        "stops": len(stops),
        "gold": len(gold_places),
        "gold_in_book": len(in_book),
        "found": len(found),
        "found_in_book": len(found_in_book),
        "recall_all": _ratio(len(found), len(gold_places)),
        "recall_in_book": _ratio(len(found_in_book), len(in_book)),
        "found_names": found,
        "missed_in_book": [g["name"] for g in in_book if matches.get(g["name"]) is None],
        "matched_stop": {name: stops[idx]["name"] for name, idx in matches.items() if idx is not None},
        "labelled_stops": len(labelled),
        "filler_stops": filler,
        "filler_rate": _ratio(filler, len(labelled)) if labels is not None else None,
        "filler_names": [stops[i]["name"] for i, lab in enumerate(labels or []) if lab == FILLER_LABEL],
        "stop_labels": {lab: sum(1 for x in labelled if x == lab) for lab in STOP_LABELS} if labels is not None else None,
    }


def score_case(
    case: Dict[str, Any],
    output: Dict[str, Any],
    judge: Optional[JudgeFn] = None,
) -> Dict[str, Any]:
    """Score one book's discovery and route output against its gold list.

    ``output`` = ``{"landmark_discovery": ..., "author_sites": ..., "itineraries": [...]}``.
    """
    gold = case["expected_output"]["gold_places"]
    book, author = case["book_title"], case.get("author", "")
    stages = {
        "discovery": discovery_stops(output.get("landmark_discovery"), output.get("author_sites")),
        "route": route_stops(output.get("itineraries") or []),
    }
    result: Dict[str, Any] = {"book_title": book}
    for stage, stops in stages.items():
        matches = match_places(gold, stops, judge=judge, book=book)
        labels = judge_stop_labels(judge, book, author, stops) if judge is not None else None
        result[stage] = score_stage(gold, stops, labels=labels, matches=matches)
    disc, route = set(result["discovery"]["found_names"]), set(result["route"]["found_names"])
    # Lost between the stages: discovery had it, the composed route does not.
    result["lost_in_compose"] = sorted(disc - route)
    result["added_in_compose"] = sorted(route - disc)
    result["filming_only_problems"] = filming_only_problems(case, output)
    return result


_SAYS_FILMED = re.compile(
    r"\b(?:film(?:s|ed|ing)?|movies?|miniseries|series|adaptations?|shot|shooting|television|tv)\b", re.IGNORECASE
)


def filming_only_problems(case: Dict[str, Any], output: Dict[str, Any]) -> Optional[List[str]]:
    """Every way the output shows a filming-only city as a place of the story (ai-private#85).

    ``None`` when the case names no such city. A stop there must be typed
    ``filming_location`` with no ``literal`` or ``historical`` claim, and the city's
    overview and any region highlight that names the city must say that it was filmed there.
    """
    cities = case["expected_output"].get("filming_only_cities")
    if not cities:
        return None
    problems: List[str] = []
    for expected in cities:
        names = [normalize(n).replace("saint ", "st ") for n in _names(expected)]

        def is_it(name: Any) -> bool:
            return normalize(name).replace("saint ", "st ") in names

        for itinerary in output.get("itineraries") or []:
            itinerary = _as_dict(itinerary)
            for city in (itinerary.get("itinerary") or itinerary).get("cities") or []:
                if not is_it(city.get("name")):
                    continue
                for stop in city.get("stops") or []:
                    if stop.get("match_type") in ("literal", "historical") or stop.get("type") != "filming_location":
                        problems.append(f"{city['name']}: {stop.get('name')} is {stop.get('type')}, {stop.get('match_type')}")
                if not _SAYS_FILMED.search(city.get("overview") or ""):
                    problems.append(f"{city['name']}: the overview does not say that it was filmed there")
        for region in output.get("regions") or []:
            for sentence in re.split(r"(?<=[.!?;])\s+(?=[A-Z])", region.get("highlights") or ""):
                said = f" {normalize(sentence).replace('saint ', 'st ')} "
                if any(f" {n} " in said for n in names) and not _SAYS_FILMED.search(sentence):
                    problems.append(f"{expected['name']}: highlight \"{sentence.strip()}\"")
    return problems


def aggregate(case_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pooled (micro) and per-book mean (macro) numbers per stage.

    Micro = all found / all gold across books, so a book with many places
    weighs more; macro = the mean of per-book ratios. Both are reported because
    a prompt that only helps the address-dense city novels moves them apart.
    """
    out: Dict[str, Any] = {}
    for stage in STAGES:
        rows = [c[stage] for c in case_results if stage in c]
        if not rows:
            continue

        def macro(key: str) -> Optional[float]:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        filler_rows = [r for r in rows if r.get("filler_rate") is not None]
        out[stage] = {
            "books": len(rows),
            "stops": sum(r["stops"] for r in rows),
            "recall_in_book": _ratio(sum(r["found_in_book"] for r in rows), sum(r["gold_in_book"] for r in rows)),
            "recall_all": _ratio(sum(r["found"] for r in rows), sum(r["gold"] for r in rows)),
            "recall_in_book_macro": macro("recall_in_book"),
            "recall_all_macro": macro("recall_all"),
            "filler_rate": _ratio(
                sum(r["filler_stops"] for r in filler_rows), sum(r["labelled_stops"] for r in filler_rows)
            ) if filler_rows else None,
            "filler_rate_macro": macro("filler_rate"),
        }
    checked = [c["filming_only_problems"] for c in case_results if c.get("filming_only_problems") is not None]
    if checked:
        out["filming_only_clean"] = _ratio(sum(1 for problems in checked if not problems), len(checked))
    out["lost_in_compose"] = sum(len(c.get("lost_in_compose", [])) for c in case_results)
    return out

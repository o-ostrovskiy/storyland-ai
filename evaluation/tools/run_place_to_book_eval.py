"""Run the place→book reverse-routing grounding eval against Langfuse.

The itinerary eval (``run_scheduled_eval.py``) composes book→place itineraries
and scores them with an LLM judge. The place→book capability is the *reverse*
(``PlaceToBookResolver``: a destination → grounded, labelled book candidates),
so it needs its own runner: a deterministic grounding check, not an LLM judge.

For each ``place_to_book_v1`` dataset item this script:
  1. resolves the place through the live ``PlaceToBookResolver``;
  2. checks the evalset's grounding expectations (a real place returns at least
     ``min_literal`` grounded ``literal`` candidates; a fictional/ungroundable
     place returns the clean not-found state with no fabricated list);
  3. logs a Langfuse dataset run with per-case scores, so the result shows up as
     a proper experiment under the ``place_to_book_v1`` dataset alongside the
     itinerary runs.

Usage:
    python evaluation/tools/run_place_to_book_eval.py [--max-cases N] [--no-register]
"""

import asyncio
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.tools.eval_tracing import add_trace_args, configure_tracing, tracing_enabled  # noqa: E402
from evaluation.tools.experiment_run import link_experiment_item  # noqa: E402
from evaluation.tools.release_gate import add_gate_args, exit_with_verdict  # noqa: E402
from evaluation.tools.research_source import LIVE  # noqa: E402

from common.config import load_config
from common.logging import configure_logging, get_logger
from core.place_stories import STORIES_TIMEOUT_SECONDS, PlaceStoryResolver
from core.wikidata import make_wikidata_source

try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    LANGFUSE_AVAILABLE = False

logger = get_logger("storyland.place_to_book_eval")

DATASET_NAME = "place_to_book_v1"
EVALSET_FILE = "evaluation/place_to_book_v1.evalset.json"


def _fold(text: Optional[str]) -> str:
    """Casefolded text with accents removed, so "José" and "Jose" (precomposed or
    combining) compare equal."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _norm_title(title: Optional[str]) -> str:
    """Casefolded, accent-free title without punctuation or a leading article."""
    text = re.sub(r"[^\w\s]", " ", _fold(title))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(the|a|an) ", "", text)


def _norm_author(author: Optional[str]) -> str:
    return re.sub(r"[^\w]", "", _fold(author))


def _parse_example(example: str) -> Optional[tuple]:
    """``"Title (Author)"`` → (normalized title, normalized author)."""
    match = re.match(r"^(.*)\(([^()]*)\)\s*$", example or "")
    if not match:
        return None
    return _norm_title(match.group(1)), _norm_author(match.group(2))


def score_case(
    result,
    expect: str,
    min_literal: Optional[int],
    expected_examples: Optional[List[str]] = None,
    screen_claims: Optional[Dict[str, List[str]]] = None,
    min_screen: int = 0,
    expected_mentions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Score one resolved place against its grounding expectation.

    ``screen_claims`` (storyland-team-os#78) names films and series whose true claims
    about this place are known: ``{"Game of Thrones": ["filmed_here"]}``. At least
    ``min_screen`` of them must come back. One that comes back with a claim outside its
    list fails the case. A true claim it does not carry is only counted: the research may
    not have stated it.

    ``expected_mentions`` (ai-private#86) names books that only mention the place
    ("Three Sisters (Anton Chekhov)" for Berdychiv). One of them must come back, and none
    may come back as ``literal``: that would sell a mention as a story that happens there.

    Returns a dict with the boolean verdict plus the numeric signals logged to
    Langfuse. ``literal`` candidates that survive ``enforce_label_invariants``
    are, by construction, grounded (they name a real ``maps_to``); ``vibe``
    candidates carry ``maps_to=None``.
    """
    candidates = [
        {
            "title": c.title,
            "author": c.author,
            "match_type": c.match_type,
            "maps_to": c.maps_to,
            "mention": getattr(c, "mention", None),
        }
        for c in result.candidates
    ]
    n_literal_grounded = sum(
        1 for c in candidates
        if c["match_type"] == "literal" and (c["maps_to"] or "").strip()
    )
    # Invariant guard: literal => has maps_to; mentioned => says where; vibe => maps_to is null.
    grounding_clean = all(
        (c["match_type"] == "literal" and (c["maps_to"] or "").strip())
        or (c["match_type"] == "mentioned" and (c["mention"] or "").strip())
        or (c["match_type"] == "vibe" and not (c["maps_to"] or "").strip())
        for c in candidates
    )

    if expect == "found":
        # min_literal 0 (a small town whose books are few, Luga 2026-11-21):
        # any grounded book, literal or vibe, passes; the case asserts only
        # that a real place is not answered "not mapped yet". Unset means 1.
        needed = 1 if min_literal is None else min_literal
        passed = bool(result.found) and (
            len(candidates) >= 1 if needed == 0 else n_literal_grounded >= needed
        )
    else:  # not_found
        passed = (not result.found) and len(candidates) == 0

    found_classification = float(result.found == (expect == "found"))

    # ai-private#71: never the same book twice in one answer. A book is its
    # title + author: same-title books by different authors are not repeats.
    seen_books = [(_norm_title(c["title"]), _norm_author(c["author"])) for c in candidates]
    n_duplicate_titles = len(seen_books) - len(set(seen_books))
    # ai-private#71: when a returned book is one of the evalset's known
    # examples, its author must be that book's real author. Books the evalset
    # doesn't name can't be checked offline and are not counted either way.
    known = dict(filter(None, (_parse_example(e) for e in expected_examples or [])))
    n_author_mismatches = sum(
        1
        for c in candidates
        if _norm_title(c["title"]) in known
        and _norm_author(c["author"]) != known[_norm_title(c["title"])]
    )
    passed = passed and n_duplicate_titles == 0 and n_author_mismatches == 0

    named_mentions = {_norm_title(t) for t, _ in filter(None, (_parse_example(e) for e in expected_mentions or []))}
    came_back = [c for c in candidates if _norm_title(c["title"]) in named_mentions]
    n_mentions_wrong = sum(c["match_type"] == "literal" for c in came_back)
    if named_mentions:
        passed = passed and n_mentions_wrong == 0 and any(c["match_type"] == "mentioned" for c in came_back)

    stories = [
        {"kind": s.kind, "title": s.title, "year": s.year, "screen_claims": list(s.screen_claims), "maps_to": s.maps_to}
        for s in getattr(result, "stories", None) or []
    ]
    known_claims = {_norm_title(title): set(claims) for title, claims in (screen_claims or {}).items()}
    named = [s for s in stories if _norm_title(s["title"]) in known_claims]
    n_screen_claims_wrong = sum(len(set(s["screen_claims"]) - known_claims[_norm_title(s["title"])]) for s in named)
    n_screen_claims_missing = sum(len(known_claims[_norm_title(s["title"])] - set(s["screen_claims"])) for s in named)
    if expect == "found":
        passed = passed and len(named) >= min_screen and n_screen_claims_wrong == 0
    else:
        passed = passed and not stories

    return {
        "expect": expect,
        "found": bool(result.found),
        "n_candidates": len(candidates),
        "n_literal_grounded": n_literal_grounded,
        "min_literal": min_literal,
        "grounding_clean": bool(grounding_clean),
        "found_classification": found_classification,
        "n_duplicate_titles": n_duplicate_titles,
        "n_author_mismatches": n_author_mismatches,
        "n_mentioned": sum(c["match_type"] == "mentioned" for c in candidates),
        "n_mentions_wrong": n_mentions_wrong,
        "stories": stories,
        # False = the film search could not be completed, which is not "no films".
        "stories_checked": getattr(result, "stories", None) is not None,
        "n_screen_claims_wrong": n_screen_claims_wrong,
        "n_screen_claims_missing": n_screen_claims_missing,
        "pass": bool(passed),
        "candidates": candidates,
    }


def aggregate_metrics(evaluated: List[Dict[str, Any]]) -> Dict[str, float]:
    """Run-level means of every per-case signal, for before/after comparison."""
    n = len(evaluated)
    if not n:
        return {}

    def mean(fn) -> float:
        return round(sum(fn(c) for c in evaluated) / n, 3)

    return {
        "case_pass": mean(lambda c: float(c["pass"])),
        "found_classification": mean(lambda c: c["found_classification"]),
        "grounding_clean": mean(lambda c: float(c["grounding_clean"])),
        "no_duplicate_titles": mean(lambda c: float(c["n_duplicate_titles"] == 0)),
        "authors_correct": mean(lambda c: float(c["n_author_mismatches"] == 0)),
        "screen_claims_correct": mean(lambda c: float(c.get("n_screen_claims_wrong", 0) == 0)),
        "mentions_correct": mean(lambda c: float(c.get("n_mentions_wrong", 0) == 0)),
        "mentioned_mean": mean(lambda c: float(c.get("n_mentioned", 0))),
        "films_checked": mean(lambda c: float(bool(c.get("stories_checked")))),
        "literal_grounded_mean": mean(lambda c: float(c["n_literal_grounded"])),
    }


# ai-private#81: where the candidates come from. "search" is production.
VARIANTS = ("search", "wikidata", "both")


def cases_to_run(items: List[Any], mentions: bool) -> List[Any]:
    """Without mentions, a case whose answer is a mention asks for what nobody looks for."""
    return [i for i in items if mentions or not (i.metadata or {}).get("expected_mentions")]


def _percentile(values: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil without math
    return round(ordered[int(rank) - 1], 2)


def variant_stats(case_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The comparison numbers the variant table needs (ai-private#81).

    Latency counts only cases the resolver actually ran (a cache hit says
    nothing about speed). ``wikidata_nothing`` counts cases where Wikidata
    was asked and returned no written work for any reason (not found,
    ambiguous place, down, or none set there): the coverage gap the card
    asks to report.
    """
    ran = [c for c in case_results if "latency_s" in c and not c.get("cached")]
    latencies = [c["latency_s"] for c in ran]
    asked = [c for c in case_results if c.get("wikidata_status") is not None]
    tokens = [
        (c.get("token_usage") or {}).get("total_tokens")
        for c in ran
        if isinstance((c.get("token_usage") or {}).get("total_tokens"), (int, float))
    ]
    costs = [
        (c.get("token_usage") or {}).get("cost_usd")
        for c in ran
        if isinstance((c.get("token_usage") or {}).get("cost_usd"), (int, float))
    ]
    # get_session_stats() answers cost_usd 0.0 with cost_unknown for a model
    # that has no pricing row, so a sum would read an unpriced run as $0 and a
    # partly priced one as complete. Any unpriced case makes the total unknown.
    unpriced = any((c.get("token_usage") or {}).get("cost_unknown") for c in ran)
    cost_complete: Optional[bool] = None if not costs else not unpriced
    return {
        "cases_run": len(ran),
        "cases_cached": sum(1 for c in case_results if c.get("cached")),
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "researchers_ran": sum(int(c.get("researchers_ran") or 0) for c in ran),
        "researchers_searched": sum(int(c.get("researchers_searched") or 0) for c in ran),
        "search_calls": sum(int(c.get("search_queries") or 0) for c in ran),
        "wikidata_asked": len(asked),
        "wikidata_nothing": sum(1 for c in asked if c.get("wikidata_status") != "found"),
        "total_tokens": sum(tokens) if tokens else None,
        # None when the run had no Langfuse credentials (no cost was priced),
        # or when any case ran on a model with no pricing row (cost_complete False).
        "cost_usd": round(sum(costs), 4) if cost_complete else None,
        "cost_complete": cost_complete,
    }


# Grounded Google searches beyond the free monthly quota: $14 per 1,000 queries.
SEARCH_QUERY_USD = 0.014


def spent_usd(case_results: List[Dict[str, Any]]) -> float:
    """The most the run can have cost so far: books and films, tokens and every search
    query at full price. The invoice is lower while searches are inside the free quota."""
    total = 0.0
    for c in case_results:
        for usage in (c.get("token_usage"), c.get("stories_token_usage")):
            total += float((usage or {}).get("cost_usd") or 0.0)
        total += SEARCH_QUERY_USD * (int(c.get("search_queries") or 0) + int(c.get("stories_search_queries") or 0))
    return round(total, 4)


def format_variant_cost(stats: Dict[str, Any]) -> str:
    """The variant table's cost cell: dollars only when every run was priced."""
    if stats.get("cost_complete") is False:
        return "unknown"
    if stats.get("cost_usd") is None:
        return "n/a (no Langfuse credentials)"
    return f"${stats['cost_usd']:.4f}"


TRANSPORTS = ("http", "mcp")


def run_label(variant: str, transport: str) -> str:
    """The run's name part: ``search``, ``wikidata``, ``both``; ``-mcp`` when
    a Wikidata variant went through the MCP server, so the table tells the
    two transports apart. ``search`` never asks Wikidata, so it has none."""
    if transport not in TRANSPORTS:
        raise ValueError(f"unknown Wikidata transport {transport!r}")
    return f"{variant}-mcp" if variant != "search" and transport == "mcp" else variant


async def run(
    max_cases: Optional[int], register: bool, output_dir: str, variant: str = "search",
    transport: str = "http", max_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Run the eval. A Wikidata source the run opens is closed however the run
    ends, so a failed run never leaks the MCP session (ai#329 round 1)."""
    opened: List[Any] = []
    try:
        return await _run(max_cases, register, output_dir, variant, transport, opened, max_usd)
    finally:
        for source in opened:
            await source.aclose()


async def _run(
    max_cases: Optional[int], register: bool, output_dir: str, variant: str,
    transport: str, opened: List[Any], max_usd: Optional[float] = None,
) -> Dict[str, Any]:
    config = load_config()
    configure_logging(level=config.log_level, enable_adk_debug=config.enable_adk_debug)

    if not LANGFUSE_AVAILABLE:
        raise RuntimeError("langfuse package not available")
    if not (config.langfuse_public_key and config.langfuse_secret_key):
        raise RuntimeError(
            "Langfuse credentials missing — set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY"
        )

    # Refresh the dataset items from the evalset so they carry the place + the
    # grounding expectations (the generic itinerary extractor stored neither).
    if register:
        from evaluation.tools.langfuse_eval import LangfuseEvalPipeline
        LangfuseEvalPipeline().create_dataset_from_evalset(
            EVALSET_FILE, dataset_name=DATASET_NAME
        )
        logger.info("place_to_book_dataset_refreshed", dataset=DATASET_NAME)

    from api import dependencies
    await dependencies.initialize()
    resolver = dependencies.get_place_to_book_resolver()
    # Score every film search that ends, not only the ones a reader would wait for.
    resolver.stories_wait_seconds = STORIES_TIMEOUT_SECONDS
    if variant != "search":
        # Same model, cache and Langfuse config; the cache key carries the
        # variant, so this run never writes into the production keys.
        source = make_wikidata_source(transport)
        opened.append(source)
        resolver = resolver.with_variant(variant, wikidata_source=source)
    label = run_label(variant, transport)
    # The Wikidata variants and a run without films find books only (core/place_stories.py).
    films = isinstance(resolver, PlaceStoryResolver)

    langfuse = Langfuse(
        secret_key=config.langfuse_secret_key,
        public_key=config.langfuse_public_key,
        host=config.langfuse_host or "https://cloud.langfuse.com",
    )
    dataset = langfuse.get_dataset(DATASET_NAME)
    items = cases_to_run(list(dataset.items), resolver.mentions)
    if max_cases is not None:
        items = items[:max_cases]

    run_name = f"p2b_eval_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_metadata = {
        "dataset_name": DATASET_NAME,
        "evaluation_type": "place_to_book_grounding",
        "model_under_test": config.model_name,
        "variant": variant,
        "transport": transport if variant != "search" else None,
    }
    case_results: List[Dict[str, Any]] = []
    partial = Path(output_dir) / f"{run_name}.partial.json"

    logger.info("starting_place_to_book_eval", dataset=DATASET_NAME, cases=len(items), run_name=run_name)

    for item in items:
        place = (item.input or {}).get("place")
        meta = item.metadata or {}
        expect = meta.get("expect", "found")
        min_literal = meta.get("min_literal")
        expected_examples = meta.get("expected_literal_examples") or []
        screen_claims = (meta.get("screen_claims") or {}) if films else {}
        min_screen = int(meta.get("min_screen") or 0) if films else 0
        expected_mentions = meta.get("expected_mentions") or []

        if not place:
            logger.warning("place_to_book_item_missing_place", item_id=item.id)
            case_results.append({"item_id": item.id, "status": "skipped", "reason": "no place in input"})
            continue
        spent = spent_usd(case_results)
        if max_usd is not None and spent >= max_usd:
            # The next cases are left out, so the release gate blocks the run.
            logger.warning("place_to_book_eval_ceiling_reached", spent_usd=spent, max_usd=max_usd)
            case_results.append({"item_id": item.id, "status": "skipped", "reason": f"${max_usd} ceiling reached"})
            continue

        with langfuse.start_as_current_observation(
            as_type="span", name=run_name, metadata={**run_metadata, "eval_id": item.id},
        ) as root_span:
            try:
                started = time.monotonic()
                result = await resolver.resolve(place)
                latency_s = round(time.monotonic() - started, 2)
                run_info = dict(getattr(resolver, "last_run", {}) or {})
                scored = score_case(
                    result, expect, min_literal, expected_examples, screen_claims, min_screen, expected_mentions
                )
                try:
                    root_span.update(input={"place": place}, output=scored)
                except Exception:  # pragma: no cover - richness only, never fatal
                    pass
                root_span.score_trace(
                    name="case_pass", value=float(scored["pass"]),
                    comment=f"{place}: expect={expect}, found={scored['found']}, "
                            f"literal_grounded={scored['n_literal_grounded']}/{min_literal}",
                )
                root_span.score_trace(
                    name="found_classification", value=scored["found_classification"],
                    comment="1.0 = found/not-found matches the expected grounding state",
                )
                root_span.score_trace(
                    name="literal_grounded", value=float(scored["n_literal_grounded"]),
                    comment="Count of grounded `literal` candidates (each names a real maps_to)",
                )
                root_span.score_trace(
                    name="grounding_clean", value=float(scored["grounding_clean"]),
                    comment="1.0 = every literal has a maps_to and every vibe has none (no fabrication)",
                )
                root_span.score_trace(
                    name="no_duplicate_titles", value=float(scored["n_duplicate_titles"] == 0),
                    comment="1.0 = no title appears twice in the answer (ai-private#71)",
                )
                root_span.score_trace(
                    name="authors_correct", value=float(scored["n_author_mismatches"] == 0),
                    comment="1.0 = every returned evalset-known book names its real author",
                )
                root_span.score_trace(
                    name="screen_claims_correct", value=float(scored["n_screen_claims_wrong"] == 0),
                    comment="1.0 = every evalset-known film or series carries its true claim (set or filmed here)",
                )
                case_results.append({
                    "item_id": item.id, "place": place, "run_name": run_name, **scored,
                    "latency_s": latency_s,
                    "cached": bool(run_info.get("cached")),
                    "search_queries": run_info.get("search_queries", 0),
                    "researchers_ran": run_info.get("researchers_ran", 0),
                    "researchers_searched": run_info.get("researchers_searched", 0),
                    "wikidata_status": run_info.get("wikidata_status"),
                    "wikidata_works": run_info.get("wikidata_works", 0),
                    "token_usage": run_info.get("token_usage"),
                    "stories_token_usage": run_info.get("stories_token_usage"),
                    "stories_search_queries": run_info.get("stories_search_queries", 0),
                    # The research and the formatter's drafts: what the claim check read.
                    "stories_trace": run_info.get("stories_trace"),
                })
                # A run that breaks halfway keeps the cases it has paid for.
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_text(json.dumps(case_results, indent=2, ensure_ascii=False))
                logger.info(
                    "place_to_book_case_evaluated", item_id=item.id, place=place,
                    passed=scored["pass"], found=scored["found"],
                    literal_grounded=scored["n_literal_grounded"],
                )
            finally:
                # MYS-951 — experiment attributes, not the retired
                # POST /dataset-run-items. See experiment_run.py.
                link_experiment_item(
                    root_span,
                    run_name=run_name,
                    run_metadata=run_metadata,
                    dataset_id=getattr(dataset, "id", None),
                    dataset_name=DATASET_NAME,
                    dataset_item_id=item.id,
                    run_description=f"place→book grounding eval of {DATASET_NAME}",
                )

    langfuse.flush()

    evaluated = [c for c in case_results if "pass" in c]
    passed = sum(1 for c in evaluated if c["pass"])
    summary = {
        "research": LIVE,  # this flow never reads the research store
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "model_under_test": config.model_name,
        "variant": variant,
        "transport": transport if variant != "search" else None,
        "timestamp": datetime.now().isoformat(),
        "total": len(case_results),
        "evaluated": len(evaluated),
        "passed": passed,
        "failed": len(evaluated) - passed,
        "metrics": aggregate_metrics(evaluated),
        "variant_stats": variant_stats(case_results),
        "spent_usd_at_most": spent_usd(case_results),
        "case_results": case_results,
    }

    out_path = Path(output_dir) / f"place_to_book_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    partial.unlink(missing_ok=True)

    print("\n" + "=" * 60)
    print(f"place→book grounding eval — {DATASET_NAME}")
    print("=" * 60)
    for c in case_results:
        if "pass" in c:
            print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['item_id']:<24} "
                  f"expect={c['expect']:<9} found={c['found']} "
                  f"literal_grounded={c['n_literal_grounded']}")
        else:
            print(f"  [SKIP] {c['item_id']} ({c.get('reason')})")
    print("=" * 60)
    print(f"Result: {passed}/{len(evaluated)} PASS | Langfuse run: "
          f"{run_name if tracing_enabled() else 'none (--no-trace)'}")
    print(f"Metrics: {json.dumps(summary['metrics'])}")
    print(f"Variant {label}: {json.dumps(summary['variant_stats'])}")
    print(f"Variant {label} cost: {format_variant_cost(summary['variant_stats'])}")
    print(f"Spent at most: ${summary['spent_usd_at_most']} (every search at full price)")
    print(f"Results saved to {out_path}")
    summary["_results_path"] = str(out_path)
    return summary


# Release floor (2026-11-19). Baseline Jun–Aug 2026: 9/10–10/11 (~90%) with one stable known miss; 85% leaves room
# for that miss and nothing more. Fabricated grounding (a literal with no maps_to, or a vibe with one) is never OK.
MIN_PASS_RATE = 0.85
# Nor is a film sold under the wrong claim (storyland-team-os#78).
# Nor is a book that only names the place sold as set there (ai-private#86).
HARD_METRICS = ("grounding_clean", "screen_claims_correct", "mentions_correct")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the place→book grounding eval against Langfuse")
    parser.add_argument("--max-cases", type=int, default=None, help="Limit number of cases (default: all)")
    parser.add_argument("--output-dir", default="evaluation/results", help="Directory for the local results JSON")
    parser.add_argument(
        "--no-register", action="store_true",
        help="Skip refreshing dataset items from the evalset (assume already correct)",
    )
    parser.add_argument(
        "--variant", choices=VARIANTS, default="search",
        help="Where candidates come from: search (production) · wikidata · both (ai-private#81)",
    )
    parser.add_argument(
        "--transport", choices=TRANSPORTS, default="http",
        help="How a wikidata/both run reaches Wikidata: http (query.wikidata.org) · mcp (the Wikidata MCP server)",
    )
    parser.add_argument("--mentions", action="store_true",
                        help="Also books that only name the place, as with PLACE_MENTIONS_ENABLED=true (default: as the app, off)")
    parser.add_argument("--no-films", action="store_true", help="Books only, as with PLACE_FILMS_ENABLED=false")
    parser.add_argument(
        "--max-usd", type=float, default=None,
        help="Start no further case once the run may have cost this much (searches at full price)",
    )
    add_trace_args(parser)
    add_gate_args(parser, MIN_PASS_RATE)
    args = parser.parse_args()
    configure_tracing(args.no_trace)
    # Films are off in the app until PLACE_FILMS_ENABLED; this eval measures them unless told not to.
    os.environ["PLACE_FILMS_ENABLED"] = "false" if args.no_films else "true"
    os.environ["PLACE_MENTIONS_ENABLED"] = "true" if args.mentions else "false"
    summary = asyncio.run(run(
        max_cases=args.max_cases, register=not args.no_register,
        output_dir=args.output_dir, variant=args.variant, transport=args.transport,
        max_usd=args.max_usd,
    ))
    path = summary.pop("_results_path", None)
    sys.exit(exit_with_verdict(summary, args.min_pass_rate, HARD_METRICS, results_path=path))


if __name__ == "__main__":
    main()

"""Place recall and filler rate eval for book→place discovery (storyland-ai-private#109).

Measures how many real, scene-backed places we return for a book, against the
gold lists in ``evaluation/place_recall_v1.evalset.json`` (Google AI Mode + 1–2
literary walking-tour pages per book). Scorers: ``place_recall_scorers.py``.

Two modes:

1. **Live** (default) — for each book, drive the production code path
   (``WorkflowExecutor.discover`` → ``compose`` once per region, up to
   ``--max-regions``, as the site and the MCP route compose one region at a
   time), save every book's raw output to ``place_recall_outputs_<stamp>.json``,
   then score it. Spends Gemini (flash-lite for the system under test, the
   pinned judge for scoring).
2. **Score a saved file** — ``--outputs <file>`` re-scores outputs saved by an
   earlier live run (or produced elsewhere) without generating anything. Use it
   to compare two prompt versions on the judge alone, or to re-score after a
   gold-list edit.

``--no-judge`` skips the judge: recall is then the deterministic name match
only (a lower bound) and filler rate is not measured. That mode needs no API
key and is what the unit tests exercise.

No release gate: this is a measurement, not a ship check. Exit 1 only when no
book could be scored (infrastructure failure).

Usage:
    python evaluation/tools/run_place_recall_eval.py [--max-cases N] [--books "Ulysses" ...]
    python evaluation/tools/run_place_recall_eval.py --outputs evaluation/results/place_recall_outputs_<stamp>.json
    ... --batch-judge    # the judge calls as one Gemini Batch job, at half the price (batch_judge.py)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.tools.batch_judge import (  # noqa: E402
    BatchJudge,
    BatchJudgeError,
    BatchRequestError,
    add_batch_args,
    cost_text,
    judge_cost_usd,
    quota_spent_message,
)
from evaluation.tools.eval_tracing import add_trace_args, configure_tracing  # noqa: E402
from evaluation.tools.judge_prompts import judge_prompt_versions  # noqa: E402
from evaluation.tools.research_source import (  # noqa: E402
    add_research_args,
    case_research,
    configure_research,
    outputs_research,
    research_model_meta,
)
from evaluation.tools.place_recall_scorers import (  # noqa: E402
    STAGES,
    JudgeFn,
    aggregate,
    score_case,
)

DATASET_NAME = "place_recall_v1"
EVALSET_FILE = "evaluation/place_recall_v1.evalset.json"
# Release floors (2026-12-10). Measured on 17 books, prompt v9 + route backfill,
# research on gemini-3.8-flash thinking low: route recall in book 76.5% judged /
# 74.2% name match; filler 9.7% (ai-private#108). The floors leave room for
# run-to-run noise but block a return to the pre-v8 level (~36-54%).
ROUTE_RECALL_FLOOR = 0.65
FILLER_RATE_CEILING = 0.15
DEFAULT_MAX_REGIONS = 3


def load_cases(path: str = EVALSET_FILE) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text())["eval_cases"]


def select_cases(cases: List[Dict[str, Any]], books: Optional[List[str]], max_cases: Optional[int]) -> List[Dict[str, Any]]:
    if books:
        wanted = {b.lower() for b in books}
        cases = [c for c in cases if c["book_title"].lower() in wanted or c["eval_id"] in wanted]
    return cases[:max_cases] if max_cases else cases


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

class GeminiJudge:
    """The pinned judge model as a ``JudgeFn``, with a token tally for the cost line."""

    def __init__(self, api_key: str, model_name: Optional[str] = None):
        from google import genai

        from evaluation.tools.llm_scorer import _DEFAULT_JUDGE_MODEL

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name or _DEFAULT_JUDGE_MODEL
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, prompt: str) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
        )
        self.calls += 1
        usage = response.usage_metadata
        if usage:
            self.input_tokens += usage.prompt_token_count or 0
            self.output_tokens += (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        return response.text or ""

    def cost_usd(self) -> Optional[float]:
        return judge_cost_usd(self.model_name, self.input_tokens, self.output_tokens)


def check_batch_args(parser, args) -> None:
    """Combinations that cannot work, refused before anything is spent."""
    if args.no_judge and (args.batch_judge or args.batch_resume):
        parser.error("--no-judge and --batch-judge exclude each other")
    if args.batch_resume and not args.outputs:
        parser.error("--batch-resume needs --outputs: the file the job is scoring")


def make_judge(api_key: str, args, out_dir: Path, stamp: str):
    """One call at a time, or one batch job with ``--batch-judge``."""
    if not (args.batch_judge or args.batch_resume):
        return GeminiJudge(api_key, model_name=args.judge_model)
    from evaluation.tools.llm_scorer import _DEFAULT_JUDGE_MODEL

    return BatchJudge(
        args.judge_model or _DEFAULT_JUDGE_MODEL, out_dir / f"batch_judge_{stamp}.json",
        api_key=api_key, resume=args.batch_resume,
    )


# ---------------------------------------------------------------------------
# Live generation
# ---------------------------------------------------------------------------

async def generate_outputs(
    cases: List[Dict[str, Any]], max_regions: int, reuse_research: bool = False
) -> Dict[str, Any]:  # pragma: no cover - live only
    """Run discover + compose for each book; return ``{eval_id: output}``."""
    from common.config import load_config
    from common.logging import configure_logging
    from core.events import ItineraryReady, RegionsReady, WorkflowComplete, WorkflowError
    from core.executor import APP_NAME, WorkflowExecutor
    from core.session_state import SessionStateAccessor
    from core.types import ExecutorConfig

    config = load_config()
    configure_logging(level=config.log_level, enable_adk_debug=config.enable_adk_debug)
    exec_config = ExecutorConfig.from_config(config)
    configure_research(exec_config, reuse_research)  # a cached answer may be from an older prompt (card #111)
    exec_config.use_database = False
    executor = WorkflowExecutor(exec_config)

    outputs: Dict[str, Any] = {}
    for case in cases:
        book, author = case["book_title"], case["author"]
        started = time.monotonic()
        record: Dict[str, Any] = {"book_title": book, "author": author, "itineraries": [], "errors": [],
                                  "research": None}
        cost = 0.0
        regions_ev = None
        async for ev in executor.discover(book_title=book, author=author, user_id="eval_user"):
            if isinstance(ev, RegionsReady):
                regions_ev = ev
            elif isinstance(ev, WorkflowError):
                record["errors"].append(f"discover: {ev.message}")
            elif isinstance(ev, WorkflowComplete) and ev.token_usage:
                cost += float(ev.token_usage.get("cost_usd") or 0)
        if regions_ev is None:
            record["status"] = "discover_failed"
            outputs[case["eval_id"]] = record
            print(f"  [FAIL] {book}: discovery returned no regions {record['errors']}")
            continue

        session = await executor._session_service.get_session(
            app_name=APP_NAME, user_id="eval_user", session_id=regions_ev.job_id
        )
        state = SessionStateAccessor(session.state)
        record["landmark_discovery"] = state.landmark_discovery
        record["author_sites"] = state.author_sites
        record["research_source"] = state.research_source
        record["research"] = case_research(state.research_source)
        record["regions"] = [
            {"region_id": r.get("region_id"), "region_name": r.get("region_name"),
             "cities": [c.get("name") for c in r.get("cities", [])], "highlights": r.get("highlights")}
            for r in regions_ev.regions
        ]

        for region in regions_ev.regions[:max_regions]:
            itinerary = None
            async for ev in executor.compose(
                job_id=regions_ev.job_id, region_ids=[region.get("region_id")], user_id="eval_user"
            ):
                if isinstance(ev, ItineraryReady):
                    itinerary = ev.itinerary
                elif isinstance(ev, WorkflowError):
                    record["errors"].append(f"compose region {region.get('region_id')}: {ev.message}")
                elif isinstance(ev, WorkflowComplete) and ev.token_usage:
                    cost += float(ev.token_usage.get("cost_usd") or 0)
            if itinerary is not None:
                record["itineraries"].append(itinerary)

        record["status"] = "ok" if record["itineraries"] else "compose_failed"
        record["generation_cost_usd"] = round(cost, 4)
        record["seconds"] = round(time.monotonic() - started, 1)
        outputs[case["eval_id"]] = record
        print(f"  [{record['status']}] {book}: {len(regions_ev.regions)} regions, "
              f"{len(record['itineraries'])} composed, {record['seconds']}s, ${record['generation_cost_usd']}")
    return outputs


# ---------------------------------------------------------------------------
# Scoring and report
# ---------------------------------------------------------------------------

def score_outputs(
    cases: List[Dict[str, Any]], outputs: Dict[str, Any], judge: Optional[JudgeFn] = None
) -> List[Dict[str, Any]]:
    """Score every case that has an output; a case without one is recorded as skipped."""
    results: List[Dict[str, Any]] = []
    for case in cases:
        output = outputs.get(case["eval_id"])
        if not output or output.get("status") == "discover_failed":
            results.append({"eval_id": case["eval_id"], "book_title": case["book_title"],
                            "status": "skipped", "reason": (output or {}).get("status", "no output")})
            continue
        try:
            scored = score_case(case, output, judge=judge)
        except BatchRequestError as exc:  # the batch answered the other books
            results.append({"eval_id": case["eval_id"], "book_title": case["book_title"],
                            "status": "skipped", "reason": str(exc)})
            continue
        results.append({"eval_id": case["eval_id"], "shape": case.get("shape"), "status": "scored", **scored})
    return results


def _pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


def render_table(summary: Dict[str, Any]) -> str:
    """Markdown table: one row per book, then the pooled totals."""
    lines = [
        "| Book | Gold (in book) | Discovery recall, in book | Route recall, in book | Route recall, all gold "
        "| Route stops | Route filler | Lost in compose |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in summary["case_results"]:
        if c.get("status") != "scored":
            lines.append(f"| {c['book_title']} | – | skipped ({c.get('reason')}) | | | | | |")
            continue
        d, r = c["discovery"], c["route"]
        lines.append(
            f"| {c['book_title']} | {r['gold']} ({r['gold_in_book']}) "
            f"| {_pct(d['recall_in_book'])} ({d['found_in_book']}/{d['gold_in_book']}) "
            f"| {_pct(r['recall_in_book'])} ({r['found_in_book']}/{r['gold_in_book']}) "
            f"| {_pct(r['recall_all'])} ({r['found']}/{r['gold']}) "
            f"| {r['stops']} | {_pct(r['filler_rate'])} | {len(c['lost_in_compose'])} |"
        )
    m = summary["metrics"]
    if "route" in m:
        d, r = m.get("discovery", {}), m["route"]
        lines.append(
            f"| **All books (pooled)** | | **{_pct(d.get('recall_in_book'))}** | **{_pct(r['recall_in_book'])}** "
            f"| **{_pct(r['recall_all'])}** | {r['stops']} | **{_pct(r['filler_rate'])}** | {m['lost_in_compose']} |"
        )
    return "\n".join(lines)


def build_summary(
    results: List[Dict[str, Any]], run_name: str, meta: Dict[str, Any]
) -> Dict[str, Any]:
    scored = [c for c in results if c.get("status") == "scored"]
    by_shape: Dict[str, Any] = {}
    for shape in sorted({c.get("shape") for c in scored if c.get("shape")}):
        by_shape[shape] = aggregate([c for c in scored if c.get("shape") == shape])
    return {
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        **meta,
        "total": len(results),
        "evaluated": len(scored),
        "metrics": aggregate(scored),
        "metrics_by_shape": by_shape,
        "mechanism": {
            "recall": "deterministic name match (every token of the gold name or an alias in the stop's "
                      "name + address; cities must not contradict), then the pinned judge for the gold "
                      "places still unmatched (aliases, historic and fictional names)",
            "filler_rate": "pinned judge labels each stop scene | author | adaptation | mood; filler = mood",
            "judge_model": meta.get("judge_model"),
            "judge_prompt_versions": meta.get("judge_prompt_versions"),
            "stages": list(STAGES),
            "pass_rule": "none — a measurement; compare runs on the pooled numbers",
        },
        "case_results": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Place recall and filler rate eval (place_recall_v1)")
    parser.add_argument("--outputs", help="Score this saved outputs file instead of generating")
    parser.add_argument("--evalset", default=EVALSET_FILE)
    parser.add_argument("--books", nargs="*", help="Only these books (title or eval_id)")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-regions", type=int, default=DEFAULT_MAX_REGIONS,
                        help="Regions composed per book (default 3)")
    parser.add_argument("--no-judge", action="store_true",
                        help="Deterministic matching only; no filler rate; no API key needed")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--label", default="", help="Free-text label stamped into the run (e.g. 'v8 prompt')")
    parser.add_argument("--judge-model", default=None,
                        help="Judge model (default: the pinned llm_scorer judge). Use when the pinned "
                             "judge's daily quota is spent; a different judge is not comparable 1:1")
    parser.add_argument("--min-route-recall", type=float, default=ROUTE_RECALL_FLOOR,
                        help=f"Release floor for route recall of in-book places (default {ROUTE_RECALL_FLOOR})")
    parser.add_argument("--max-filler-rate", type=float, default=FILLER_RATE_CEILING,
                        help=f"Release ceiling for the route filler rate, judged runs only "
                             f"(default {FILLER_RATE_CEILING})")
    add_research_args(parser)
    add_batch_args(parser)
    add_trace_args(parser)
    args = parser.parse_args(argv)
    check_batch_args(parser, args)

    configure_tracing(args.no_trace)  # also loads .env
    cases = select_cases(load_cases(args.evalset), args.books, args.max_cases)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from agents.prompts import CURRENT_PROMPT_VERSION

    meta: Dict[str, Any] = {
        "prompt_version": CURRENT_PROMPT_VERSION,
        "model_under_test": os.getenv("MODEL_NAME") or "gemini-3.1-flash-lite",
        # Place research can run on its own model (ai-private#110); stamp it so a
        # model switch reads as a re-baseline, not a regression.
        **research_model_meta(),
        "label": args.label,
        "max_regions": args.max_regions,
    }

    if args.outputs:
        outputs = json.loads(Path(args.outputs).read_text())
        meta["outputs_file"] = args.outputs
        saved_meta = outputs.pop("_meta", None)
        # This process did no research: None = the file does not say which model did.
        meta.update(research_model=None, research_thinking_level=None)
        if saved_meta:  # the generating run's identity wins over this process's
            meta.update({k: v for k, v in saved_meta.items() if k in (
                "prompt_version", "model_under_test", "label", "research_model", "research_thinking_level")})
    else:  # pragma: no cover - live only
        print(f"Generating outputs for {len(cases)} books (prompt {meta['prompt_version']}, "
              f"model {meta['model_under_test']}) …")
        outputs = asyncio.run(generate_outputs(cases, args.max_regions, args.reuse_research))
        outputs_path = out_dir / f"place_recall_outputs_{stamp}.json"
        outputs_path.write_text(json.dumps({"_meta": meta, **outputs}, indent=2, ensure_ascii=False, default=str))
        meta["outputs_file"] = str(outputs_path)
        meta["generation_cost_usd"] = round(sum(o.get("generation_cost_usd", 0) for o in outputs.values()), 4)
        print(f"Outputs saved: {outputs_path}")

    meta["research"] = outputs_research(outputs)
    judge = None
    if not args.no_judge:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("GOOGLE_API_KEY missing — run with --no-judge for the deterministic numbers only")
            return 1
        judge = make_judge(api_key, args, out_dir, stamp)
        meta["judge_model"] = judge.model_name
    else:
        meta["judge_model"] = None
    meta["judge_prompt_versions"] = (
        judge_prompt_versions(["place_recall_alias", "place_recall_filler"]) if judge is not None else None
    )

    try:
        if isinstance(judge, BatchJudge):
            results = judge.score(lambda ask: score_outputs(cases, outputs, judge=ask))
            meta["judge_batch"] = True
        else:
            results = score_outputs(cases, outputs, judge=judge)
    except BatchJudgeError as exc:
        print(f"Batch judge failed: {exc}. Outputs kept at {meta['outputs_file']}")
        return 1
    except Exception as exc:
        message = quota_spent_message(exc, meta["outputs_file"])
        if message is None:
            raise
        print(message)
        return 1
    if judge is not None:
        meta["judge_calls"] = judge.calls
        meta["judge_cost_usd_estimate"] = judge.cost_usd()

    summary = build_summary(results, run_name=f"place_recall_{stamp}", meta=meta)
    results_path = out_dir / f"place_recall_{stamp}.json"
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    table = f"Research: {summary['research']}\n\n{render_table(summary)}"
    (out_dir / f"place_recall_{stamp}.md").write_text(table + "\n")

    print(table)
    for c in results:
        for problem in c.get("filming_only_problems") or []:
            print(f"  [FILMING ONLY] {c['book_title']}: {problem}")
    print(f"\nMetrics: {json.dumps(summary['metrics'])}")
    if "generation_cost_usd" in meta:
        print(f"generation_cost_usd: ${meta['generation_cost_usd']}")
    if "judge_cost_usd_estimate" in meta:
        print(f"judge_cost_usd_estimate: {cost_text(meta['judge_cost_usd_estimate'], meta['judge_model'])}")
    print(f"Results: {results_path}")
    return release_verdict(summary, args.min_route_recall, args.max_filler_rate, results_path)


def release_verdict(
    summary: Dict[str, Any],
    min_route_recall: float = None,
    max_filler_rate: float = None,
    results_path: Optional[Path] = None,
) -> int:
    """``RELEASE:`` line for this measurement (2026-12-10).

    A book has no pass/fail here, so the gate is on the pooled route numbers:
    recall of in-book places must reach ``min_route_recall`` and, when a judge
    labelled the stops, the filler rate must stay at or under ``max_filler_rate``.
    Every book must be scored (a skipped book hides a regression).
    """
    from evaluation.tools.release_gate import exit_with_verdict

    min_route_recall = ROUTE_RECALL_FLOOR if min_route_recall is None else min_route_recall
    max_filler_rate = FILLER_RATE_CEILING if max_filler_rate is None else max_filler_rate
    route = (summary.get("metrics") or {}).get("route") or {}
    flat: Dict[str, float] = {}
    floors: Dict[str, float] = {"route_recall_in_book": min_route_recall}
    if route.get("recall_in_book") is not None:
        flat["route_recall_in_book"] = route["recall_in_book"]
    if route.get("filler_rate") is not None:  # judged runs only
        flat["route_non_filler_rate"] = round(1 - route["filler_rate"], 3)
        floors["route_non_filler_rate"] = round(1 - max_filler_rate, 3)
    filming_only = (summary.get("metrics") or {}).get("filming_only_clean")
    if filming_only is not None:  # ai-private#85: no city that was only filmed is a place of the story
        flat["filming_only_clean"] = filming_only
        floors["filming_only_clean"] = 1.0
    gate_summary = {
        "total": summary.get("total", 0),
        "evaluated": summary.get("evaluated", 0),
        "passed": summary.get("evaluated", 0),  # no per-book pass rule
        "metrics": flat,
        "research": summary.get("research"),
    }
    code = exit_with_verdict(gate_summary, min_pass_rate=0.0, results_path=None, metric_floors=floors,
                             needs_live_research=True)
    summary["release_gate"] = gate_summary.get("release_gate")
    if results_path is not None and Path(results_path).exists():
        Path(results_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())

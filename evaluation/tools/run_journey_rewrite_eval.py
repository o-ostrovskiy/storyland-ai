"""Eval for the journey text rewrite (``core/journey_rewrite.py``, 2026-12-13).

The rewrite changes only the words of a saved journey (headline, opening, town
overviews, each stop's reason, hook and tip, the travel note) and must keep its
towns, stops, order and days. It runs for ``POST /api/v1/itinerary/rewrite-text``
and when a fresh composition breaks a text rule. This runner feeds it the saved
journeys in ``evaluation/journey_rewrite_v1.evalset.json`` and scores each answer
with deterministic checks only (no judge model):

* ``rewritten``: the rewrite returned a journey within its attempts (3), instead
  of RewriteError. A refused rewrite leaves the old text on the page.
* ``shape_kept``: the same towns, days and stops, in the same order.
* ``identity_kept``: every non-text field of every town and stop is unchanged
  (address, match_type, screen_claim, filming_scene, ...). A source line that
  cites nothing may be cleared, as the rewrite itself does (QA 168).
* ``text_clean``: ``text_problem`` finds no broken rule (stock words, old
  language, a stock opening, a filming claim on a story-only stop, ...).
* ``no_new_years``: no year that the old text does not give (QA 169).
* ``highlights_intact``: every reading highlight is a phrase of the text it
  marks, and no markdown star is left.
* ``attempts``: model calls used (1 = the first answer was accepted).

A case passes when it was rewritten and every check holds. The release gate
(``release_gate.py``): pass rate >= ``--min-pass-rate`` (default 0.875, so one
refused rewrite in 8 is tolerated) and the five checks are hard metrics over
the rewritten cases: any answer that breaks one blocks the release.

Modes:
    python evaluation/tools/run_journey_rewrite_eval.py --outputs path/to/outputs.json
        Re-score saved answers ``{eval_id: {"itinerary", "travel_note", "attempts"} | {"error", "attempts"}}``.
        No model call, free.
    python evaluation/tools/run_journey_rewrite_eval.py --live [--prompt-version journey_rewrite_v1]
        Run the rewrite on every case through the production call (``gemini_generate``
        with the configured model, temperature 0.4), save the answers, then score them.
        Spends Gemini: about 8-24 calls of ~4k input and ~1.5k output tokens on
        gemini-3.1-flash-lite, roughly $0.03-0.08 per run. The owner approves live runs.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.journey_rewrite import (  # noqa: E402
    JOURNEY_REWRITE_PROMPT_VERSION,
    RewriteError,
    _shape,
    clear_vague_sources,
    journey_rewrite_prompt_hash,
    new_years,
    rewrite_journey_text,
    text_problem,
)
from evaluation.tools.release_gate import add_gate_args, exit_with_verdict  # noqa: E402

DATASET_NAME = "journey_rewrite_v1"
EVALSET_FILE = "evaluation/journey_rewrite_v1.evalset.json"

SHAPE_KEPT = "shape_kept"
IDENTITY_KEPT = "identity_kept"
TEXT_CLEAN = "text_clean"
NO_NEW_YEARS = "no_new_years"
HIGHLIGHTS_INTACT = "highlights_intact"
CHECKS = (SHAPE_KEPT, IDENTITY_KEPT, TEXT_CLEAN, NO_NEW_YEARS, HIGHLIGHTS_INTACT)

MIN_PASS_RATE = 0.875
HARD_METRICS = CHECKS

#: Price used for the live cost line (USD per 1M tokens, gemini-3.1-flash-lite,
#: as in plugins/langfuse_plugin.py). Tokens are estimated as characters / 4:
#: an estimate, printed as such, never a gate.
PRICE_PER_M = {"input": 0.25, "output": 1.50}

#: Text fields of a town and of a stop; everything else must not change.
_CITY_TEXT = {"overview", "overview_highlights", "stops"}
_STOP_TEXT = {"reason", "book_hook", "notes", "highlights"}
_HIGHLIGHT_FIELDS = (("summary_highlights", "summary_text"),)
_MARKDOWN = re.compile(r"\*|__")

Generate = Callable[[str], Awaitable[str]]


def load_cases(path: str = EVALSET_FILE) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["eval_cases"]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _identity(itinerary: dict) -> list:
    """Every non-text field of every town and stop, in order."""
    out = []
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        out.append({k: v for k, v in city.items() if k not in _CITY_TEXT})
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                out.append({k: v for k, v in stop.items() if k not in _STOP_TEXT})
    return out


def _highlights_intact(itinerary: dict, travel_note: str) -> bool:
    def marks(text: Any, phrases: Any) -> bool:
        if not phrases:
            return True
        return isinstance(text, str) and all(isinstance(p, str) and p.lower() in text.lower() for p in phrases)

    if not marks(itinerary.get("summary_text"), itinerary.get("summary_highlights")):
        return False
    prose = [itinerary.get("headline"), itinerary.get("summary_text"), travel_note]
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        if not marks(city.get("overview"), city.get("overview_highlights")):
            return False
        prose.append(city.get("overview"))
        for stop in city.get("stops") or []:
            if not isinstance(stop, dict):
                continue
            if not marks(stop.get("reason"), stop.get("highlights")):
                return False
            prose += [stop.get(k) for k in ("reason", "book_hook", "notes")]
    return not any(isinstance(t, str) and _MARKDOWN.search(t) for t in prose)


def score_case(case: Dict[str, Any], output: Dict[str, Any]) -> Dict[str, Any]:
    """One case's checks. ``output`` is the rewrite's answer or ``{"error": ...}``."""
    result: Dict[str, Any] = {
        "item_id": case["eval_id"],
        "title": case["title"],
        "attempts": output.get("attempts"),
    }
    new = output.get("itinerary")
    if output.get("error") or not isinstance(new, dict):
        result.update({"rewritten": False, "error": output.get("error") or "no itinerary in the output", "pass": False})
        return result
    old = case["itinerary"]
    old_note = case.get("travel_note") or ""
    note = output.get("travel_note") or ""
    cleared_old = copy.deepcopy(old)
    clear_vague_sources(cleared_old)
    problem = text_problem(copy.deepcopy(new), note, case["title"])
    added = new_years(old, old_note, new, note)
    checks = {
        SHAPE_KEPT: _shape(new) == _shape(old),
        IDENTITY_KEPT: _identity(new) == _identity(cleared_old),
        TEXT_CLEAN: problem is None,
        NO_NEW_YEARS: not added,
        HIGHLIGHTS_INTACT: _highlights_intact(new, note),
    }
    result.update({"rewritten": True, **checks, "pass": all(checks.values())})
    if problem:
        result["text_problem"] = problem
    if added:
        result["new_years"] = added
    return result


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Rates over the evaluated cases; the five checks over the rewritten ones."""
    if not results:
        return {}
    rewritten = [r for r in results if r.get("rewritten")]
    metrics: Dict[str, float] = {"rewritten": round(len(rewritten) / len(results), 3)}
    if rewritten:
        for check in CHECKS:
            metrics[check] = round(sum(1 for r in rewritten if r[check]) / len(rewritten), 3)
    attempts = [r["attempts"] for r in results if isinstance(r.get("attempts"), int)]
    if attempts:
        metrics["mean_attempts"] = round(sum(attempts) / len(attempts), 3)
    return metrics


def score_outputs(
    cases: List[Dict[str, Any]], outputs: Dict[str, Any], run_name: str, meta: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Summary in the shape ``release_gate`` reads. A case with no output is unscored (blocks the release)."""
    results: List[Dict[str, Any]] = []
    for case in cases:
        if case["eval_id"] not in outputs:
            results.append({"item_id": case["eval_id"], "status": "skipped", "reason": "no output"})
            continue
        results.append(score_case(case, outputs[case["eval_id"]]))
    evaluated = [r for r in results if "pass" in r]
    passed = sum(1 for r in evaluated if r["pass"])
    return {
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        **(meta or {}),
        "total": len(results),
        "evaluated": len(evaluated),
        "passed": passed,
        "failed": len(evaluated) - passed,
        "metrics": aggregate(evaluated),
        "case_results": results,
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

class CountingGenerate:
    """Wraps a ``generate`` to count calls and estimate tokens (characters / 4)."""

    def __init__(self, generate: Generate):
        self._generate = generate
        self.calls = 0
        self.input_chars = 0
        self.output_chars = 0

    async def __call__(self, prompt: str) -> str:
        self.calls += 1
        self.input_chars += len(prompt)
        answer = await self._generate(prompt)
        self.output_chars += len(answer or "")
        return answer

    def cost_usd_estimate(self) -> float:
        return round(
            self.input_chars / 4 / 1e6 * PRICE_PER_M["input"] + self.output_chars / 4 / 1e6 * PRICE_PER_M["output"], 4
        )


async def generate_outputs(
    cases: List[Dict[str, Any]], generate: Generate, prompt_version: str = JOURNEY_REWRITE_PROMPT_VERSION
) -> Dict[str, Any]:
    """Run the rewrite on each case; ``{eval_id: answer or error}``, plus ``_meta`` with the call tally."""
    counter = CountingGenerate(generate)
    outputs: Dict[str, Any] = {}
    for case in cases:
        before = counter.calls
        try:
            answer = await rewrite_journey_text(
                copy.deepcopy(case["itinerary"]),
                title=case["title"],
                creator=case["creator"],
                kind=case["kind"],
                generate=counter,
                travel_note=case.get("travel_note"),
                version=prompt_version,
            )
            outputs[case["eval_id"]] = {**answer, "attempts": counter.calls - before}
        except RewriteError as exc:
            outputs[case["eval_id"]] = {"error": str(exc), "attempts": counter.calls - before}
    outputs["_meta"] = {
        "prompt_version": prompt_version,
        "calls": counter.calls,
        "cost_usd_estimate": counter.cost_usd_estimate(),
    }
    return outputs


def main(argv: Optional[List[str]] = None, generate: Optional[Generate] = None) -> int:
    """``generate`` lets a test run ``--live`` with a fake model."""
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="Score the journey text rewrite against journey_rewrite_v1")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs", help="JSON file: {eval_id: rewrite answer}")
    source.add_argument("--live", action="store_true", help="Run the rewrite first (spends Gemini)")
    parser.add_argument("--prompt-version", default=JOURNEY_REWRITE_PROMPT_VERSION,
                        help=f"Rewrite prompt version file to run (default {JOURNEY_REWRITE_PROMPT_VERSION})")
    parser.add_argument("--evalset", default=EVALSET_FILE)
    parser.add_argument("--output-dir", default="evaluation/results")
    add_gate_args(parser, MIN_PASS_RATE)
    args = parser.parse_args(argv)

    cases = load_cases(args.evalset)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {
        "prompt_version": args.prompt_version,
        "prompt_hash": journey_rewrite_prompt_hash(args.prompt_version),
        "research": "none",  # rewrites saved text; no researcher runs
    }
    if args.live:
        if generate is None:  # pragma: no cover - live only
            from dotenv import load_dotenv

            from common.config import load_config
            from core.journey_rewrite import gemini_generate

            load_dotenv()
            config = load_config()
            generate = gemini_generate(config.google_api_key, config.model_name)
            meta["model_under_test"] = config.model_name
        outputs = asyncio.run(generate_outputs(cases, generate, args.prompt_version))
        gen_path = out_dir / f"journey_rewrite_outputs_{stamp}.json"
        gen_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False))
        print(f"Outputs saved: {gen_path} | {outputs['_meta']['calls']} calls, "
              f"about ${outputs['_meta']['cost_usd_estimate']} (estimate)")
    else:
        outputs = json.loads(Path(args.outputs).read_text(encoding="utf-8"))
        meta["outputs_file"] = args.outputs
    saved_meta = outputs.pop("_meta", None) or {}
    # The generating run's prompt version wins over this process's flag.
    for key in ("prompt_version", "calls", "cost_usd_estimate"):
        if key in saved_meta:
            meta[key] = saved_meta[key]
    meta["prompt_hash"] = journey_rewrite_prompt_hash(meta["prompt_version"])

    summary = score_outputs(cases, outputs, run_name=f"journey_rewrite_{stamp}", meta=meta)
    out_path = out_dir / f"journey_rewrite_{stamp}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in summary["case_results"]:
        if "pass" not in r:
            print(f"  [SKIP] {r['item_id']} ({r['reason']})")
        elif not r["rewritten"]:
            print(f"  [FAIL] {r['item_id']:<48} refused after {r.get('attempts')} call(s): {r['error'][:120]}")
        else:
            checks = " ".join(f"{c}={int(r[c])}" for c in CHECKS)
            print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['item_id']:<48} attempts={r.get('attempts')} {checks}")
    print(f"Prompt {meta['prompt_version']} | Metrics: {json.dumps(summary['metrics'])} | results: {out_path}")
    return exit_with_verdict(summary, args.min_pass_rate, HARD_METRICS, results_path=out_path)


if __name__ == "__main__":
    sys.exit(main())

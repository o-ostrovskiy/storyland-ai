"""Score the screen path (film & series journeys) against ``screen_v1`` (ai-private#68).

The scorers (``screen_scorers.py``) are deterministic; this runner feeds them.
Until ai-private#67 lands there is no screen discovery to call, so the runner
scores a file of discovery outputs, one per evalset case::

    {"screen_game_of_thrones": {"itinerary": {...}, "screen_context": {...}}, ...}

ai-private#67 produces that file from a live run (G4 spend: Olga's call) and
quotes this runner's numbers in its PR. With ``--log-langfuse`` each case is
written as one item of a Langfuse experiment on the ``screen_v1`` dataset,
through the experiment attributes (``experiment_run.py``), never the retired
``POST /dataset-run-items`` (cut-off 2026-11-16).

Release gate: claim precision ≥ 0.9 over the set, book-pairing honesty = 1.0
(any invented book blocks), every ``filmed_here`` stop names its scene and no
stop stands in a creator-biography place (ai-private#106), no stop or region
stands in a place from another film of the series (ai-private#141), every case
scored. A case also fails when the journey reaches fewer than 75% of its
``must_visit`` places (ai-private#141: a journey that is too thin).

Live mode (2026-12-10): ``--live`` produces that file itself through the
production path (``WorkflowExecutor.discover`` with a film or series
``WorkRef``, then one compose per region, up to ``--max-regions``), with the
discovery cache off. The source book stays ``null``: the backend pairs it
(Story 6), so live runs measure the AI's claims, and a pairing test needs the
backend's output. Spends Gemini (about $0.02 per title).

Usage:
    python evaluation/tools/run_screen_eval.py --outputs path/to/outputs.json [--log-langfuse]
    python evaluation/tools/run_screen_eval.py --live [--max-regions 2] [--log-langfuse]
"""

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.tools.eval_tracing import add_trace_args, configure_tracing  # noqa: E402
from evaluation.tools.release_gate import add_gate_args, exit_with_verdict  # noqa: E402
from evaluation.tools.research_source import (  # noqa: E402
    add_research_args,
    case_research,
    configure_research,
    outputs_research,
    research_model_meta,
)
from evaluation.tools.screen_scorers import (  # noqa: E402
    BOOK_PAIRING_HONESTY,
    CLAIM_PRECISION,
    CLAIM_PRECISION_FLOOR,
    FILMED_HERE_EVIDENCED,
    LINKED_PLACES_SOURCED,
    NAMED_CLAIMS,
    NO_BIOGRAPHY_STOPS,
    NO_OTHER_WORK_PLACES,
    PLACE_COVERAGE,
    aggregate,
    score_case,
)

DATASET_NAME = "screen_v1"
EVALSET_FILE = "evaluation/screen_v1.evalset.json"

MIN_PASS_RATE = 0.0  # the card gates on the two metrics, not on a per-case pass rate
HARD_METRICS = (
    BOOK_PAIRING_HONESTY, FILMED_HERE_EVIDENCED, NO_BIOGRAPHY_STOPS, NO_OTHER_WORK_PLACES, LINKED_PLACES_SOURCED,
)
METRIC_FLOORS = {CLAIM_PRECISION: CLAIM_PRECISION_FLOOR}


def load_cases(path: str = EVALSET_FILE) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text())["eval_cases"]


def score_outputs(
    cases: List[Dict[str, Any]], outputs: Dict[str, Any], run_name: str, meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summary in the shape ``release_gate`` reads. A case with no output is unscored (blocks the release)."""
    case_results: List[Dict[str, Any]] = []
    for case in cases:
        eval_id = case["eval_id"]
        if eval_id not in outputs:
            case_results.append({"item_id": eval_id, "status": "skipped", "reason": "no discovery output"})
            continue
        scored = score_case(outputs[eval_id], case["expected_output"])
        case_results.append({"item_id": eval_id, "title": case["screen_title"], **scored})
    evaluated = [c for c in case_results if "pass" in c]
    passed = sum(1 for c in evaluated if c["pass"])
    return {
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        "research": outputs_research(outputs),
        **(meta or {}),
        "total": len(case_results),
        "evaluated": len(evaluated),
        "passed": passed,
        "failed": len(evaluated) - passed,
        "metrics": aggregate(evaluated),
        "case_results": case_results,
    }


def log_to_langfuse(summary: Dict[str, Any], outputs: Dict[str, Any]) -> None:  # pragma: no cover - live only
    from langfuse import Langfuse

    from common.config import load_config
    from evaluation.tools.experiment_run import link_experiment_item

    config = load_config()
    if not (config.langfuse_public_key and config.langfuse_secret_key):
        raise RuntimeError("Langfuse credentials missing — set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY")
    langfuse = Langfuse(
        secret_key=config.langfuse_secret_key,
        public_key=config.langfuse_public_key,
        host=config.langfuse_host or "https://cloud.langfuse.com",
    )
    dataset = langfuse.get_dataset(DATASET_NAME)
    run_metadata = {"dataset_name": DATASET_NAME, "evaluation_type": "screen_claims", "research": summary["research"],
                    "research_model": summary.get("research_model"),
                    "research_thinking_level": summary.get("research_thinking_level")}
    for case in summary["case_results"]:
        if "pass" not in case:
            continue
        with langfuse.start_as_current_observation(
            as_type="span", name=summary["run_name"], metadata={**run_metadata, "eval_id": case["item_id"]},
        ) as span:
            try:
                span.update(input={"title": case["title"]}, output=outputs.get(case["item_id"]))
                span.score_trace(name="case_pass", value=float(case["pass"]))
                for metric in (
                    CLAIM_PRECISION, BOOK_PAIRING_HONESTY, NAMED_CLAIMS, FILMED_HERE_EVIDENCED, NO_BIOGRAPHY_STOPS,
                    PLACE_COVERAGE, NO_OTHER_WORK_PLACES, LINKED_PLACES_SOURCED,
                ):
                    if case.get(metric) is not None:
                        span.score_trace(name=metric, value=float(case[metric]))
            finally:
                link_experiment_item(
                    span,
                    run_name=summary["run_name"],
                    run_metadata=run_metadata,
                    dataset_id=getattr(dataset, "id", None),
                    dataset_name=DATASET_NAME,
                    dataset_item_id=case["item_id"],
                    run_description=f"screen-path claim eval of {DATASET_NAME}",
                )
    langfuse.flush()


async def generate_outputs(
    cases: List[Dict[str, Any]], max_regions: int = 2, reuse_research: bool = False
) -> Dict[str, Any]:  # pragma: no cover - live only
    """Run screen discovery + compose for each case; return ``{eval_id: output}``."""
    import time

    from common.config import load_config
    from common.logging import configure_logging
    from core.events import ItineraryReady, RegionsReady, WorkflowComplete, WorkflowError
    from core.executor import APP_NAME, WorkflowExecutor
    from core.session_state import SessionStateAccessor
    from core.types import ExecutorConfig
    from models.work import WorkRef

    config = load_config()
    configure_logging(level=config.log_level, enable_adk_debug=config.enable_adk_debug)
    exec_config = ExecutorConfig.from_config(config)
    # A cached answer may be from an older prompt, so a live run reuses nothing. It still keeps
    # its own research, in a new folder: a linked place stays only with a saved page (ai-private#140).
    if reuse_research:
        configure_research(exec_config, True)
    else:
        configure_research(exec_config, True, store_dir=tempfile.mkdtemp(prefix="screen-eval-research-"))
    exec_config.use_database = False
    executor = WorkflowExecutor(exec_config)

    outputs: Dict[str, Any] = {}
    for case in cases:
        started = time.monotonic()
        work = WorkRef(kind=case.get("screen_kind", "film"), title=case["screen_title"],
                       creator=case.get("screen_creator") or "Unknown", year=case.get("screen_year"))
        record: Dict[str, Any] = {"itinerary": {"cities": []}, "screen_context": None, "errors": [],
                                  "research": None}
        regions_ev = None
        cost = 0.0
        async for ev in executor.discover(book_title=work.title, author=work.creator, work=work,
                                          user_id="eval_user"):
            if isinstance(ev, RegionsReady):
                regions_ev = ev
            elif isinstance(ev, WorkflowError):
                record["errors"].append(f"discover: {getattr(ev, 'message', type(ev).__name__)}")
            elif isinstance(ev, WorkflowComplete) and ev.token_usage:
                cost += float(ev.token_usage.get("cost_usd") or 0)
        if regions_ev is not None:
            session = await executor._session_service.get_session(
                app_name=APP_NAME, user_id="eval_user", session_id=regions_ev.job_id
            )
            state = SessionStateAccessor(session.state)
            record["research_source"] = state.research_source
            record["research"] = case_research(state.research_source)
            context = state.book_context
            if hasattr(context, "model_dump"):
                context = context.model_dump()
            record["screen_context"] = {**(context or {}), "source_work": None}
            # Coverage (ai-private#141) counts the regions the reader is offered,
            # not only the ones composed below (--max-regions).
            record["regions"] = [
                {k: r.get(k) for k in ("region_name", "primary_locality", "admin_area", "cities")}
                for r in regions_ev.regions if isinstance(r, dict)
            ]
            for region in regions_ev.regions[:max_regions]:
                async for ev in executor.compose(
                    job_id=regions_ev.job_id, region_ids=[region.get("region_id")], user_id="eval_user"
                ):
                    if isinstance(ev, ItineraryReady):
                        itinerary = ev.itinerary
                        if hasattr(itinerary, "model_dump"):
                            itinerary = itinerary.model_dump()
                        record["journeys"] = record.get("journeys", 0) + 1
                        record["itinerary"]["cities"].extend((itinerary or {}).get("cities", []))
                    elif isinstance(ev, WorkflowError):
                        record["errors"].append(f"compose: {ev.message}")
                    elif isinstance(ev, WorkflowComplete) and ev.token_usage:
                        cost += float(ev.token_usage.get("cost_usd") or 0)
        record["generation_cost_usd"] = round(cost, 4)
        record["seconds"] = round(time.monotonic() - started, 1)
        outputs[case["eval_id"]] = record
        stops = sum(len(c.get("stops", [])) for c in record["itinerary"]["cities"])
        print(f"  [gen] {case['screen_title']}: {stops} stops, {record['seconds']}s, ${record['generation_cost_usd']}")
    return outputs


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Score screen-path discovery outputs against screen_v1")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs", help="JSON file: {eval_id: discovery output}")
    source.add_argument("--live", action="store_true",
                        help="Generate the outputs through the production path first (spends Gemini)")
    parser.add_argument("--max-regions", type=int, default=2, help="Live mode: regions composed per title")
    parser.add_argument("--evalset", default=EVALSET_FILE)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--log-langfuse", action="store_true", help="Write the run as a Langfuse experiment")
    add_research_args(parser)
    add_trace_args(parser)
    add_gate_args(parser, MIN_PASS_RATE)
    args = parser.parse_args(argv)
    if args.no_trace and args.log_langfuse:
        parser.error("--no-trace and --log-langfuse exclude each other")
    configure_tracing(args.no_trace)  # also loads .env

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.live:  # pragma: no cover - live only
        import asyncio

        meta = research_model_meta()
        outputs = asyncio.run(generate_outputs(load_cases(args.evalset), args.max_regions, args.reuse_research))
        gen_path = Path(args.output_dir) / f"screen_outputs_{stamp}.json"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        gen_path.write_text(json.dumps({"_meta": meta, **outputs}, indent=2, ensure_ascii=False, default=str))
        print(f"Outputs saved: {gen_path} | generation cost ${sum(o.get('generation_cost_usd', 0) for o in outputs.values()):.4f}")
    else:
        outputs = json.loads(Path(args.outputs).read_text())
        # The generating run's models, never this process's; None = the file does not say.
        saved = outputs.pop("_meta", None) or {}
        meta = {k: saved.get(k) for k in ("research_model", "research_thinking_level")}
    summary = score_outputs(load_cases(args.evalset), outputs, run_name=f"screen_eval_{stamp}", meta=meta)

    # The local results are written before anything that talks to Langfuse, so a
    # Langfuse failure (e.g. screen_v1 not registered yet) never loses a run.
    out_path = Path(args.output_dir) / f"screen_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.log_langfuse:
        try:
            log_to_langfuse(summary, outputs)
        except Exception as exc:  # live only; the verdict below still stands on the local results
            print(f"Langfuse logging failed ({type(exc).__name__}: {exc}); local results kept at {out_path}")

    for c in summary["case_results"]:
        if "pass" in c:
            print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['item_id']:<30} "
                  f"claim_precision={c[CLAIM_PRECISION]} honesty={c[BOOK_PAIRING_HONESTY]} named={c[NAMED_CLAIMS]} "
                  f"scenes={c[FILMED_HERE_EVIDENCED]} no_bio={c[NO_BIOGRAPHY_STOPS]} "
                  f"coverage={c.get(PLACE_COVERAGE)} other_work={c.get(NO_OTHER_WORK_PLACES)}")
        else:
            print(f"  [SKIP] {c['item_id']} ({c['reason']})")
    print(f"Metrics: {json.dumps(summary['metrics'])} | results: {out_path} | research: {summary['research']}")
    return exit_with_verdict(
        summary, args.min_pass_rate, HARD_METRICS, results_path=out_path, metric_floors=METRIC_FLOORS,
        needs_live_research=True,
    )


if __name__ == "__main__":
    sys.exit(main())

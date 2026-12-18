"""Eval for the "Find books like this" book-recommendation agent (``book_recommendation_v1``).

The agent (``agents/book_recommendation_agent.py``) recommends 3-5 real books for a reader who loved a book and
is travelling to the itinerary's cities. Until this runner it had no eval. Each case seeds a session with exactly
the state the agent reads after compose (book, author, the itinerary's city names, the book's themes) and calls
``WorkflowExecutor.recommend_books``, the production path: the grounding filter, the tone guardrail and the image
scrub all run, so the eval scores what a reader would see.

Deterministic checks per case:
  * 3-5 recommendations;
  * none of them is the source book (its own title or an original-language title in ``source_aliases``);
  * no book appears twice;
  * every book exists: Open Library's search API (``openlibrary.org/search.json``) finds the title as a phrase
    in some edition's title (so translations count), the subtitle and punctuation dropped;
  * the author is right: Open Library lists that title under that author.

Judge check (the pinned judge, ``_DEFAULT_JUDGE_MODEL`` in ``llm_scorer.py``; ``--judge-model`` overrides it):
each reason must tie the book to a destination or to the source book's themes, specifically, without invented
plot facts. ``--no-judge`` skips it.

Release gate: pass rate >= 0.85 and ``no_invented_book`` = 1.0 (one book Open Library cannot find blocks the
release). A case that Open Library could not check (network error) is unscored, which also blocks: an unchecked
book is never counted as a real one.

Usage:
    python evaluation/tools/run_book_recommendation_eval.py [--max-cases N] [--no-judge] [--log-langfuse]
    python evaluation/tools/run_book_recommendation_eval.py --outputs <saved outputs JSON>   # re-score, no agent
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.tools.batch_judge import BatchJudge, BatchJudgeError, add_batch_args  # noqa: E402
from evaluation.tools.eval_tracing import add_trace_args, configure_tracing  # noqa: E402
from evaluation.tools.judge_prompts import (  # noqa: E402
    BOOK_RECOMMENDATION_JUDGE_VERSION,
    judge_prompt_versions,
    load_judge,
)
from evaluation.tools.release_gate import add_gate_args, exit_with_verdict  # noqa: E402
from evaluation.tools.research_source import LIVE, UNRECORDED  # noqa: E402
from evaluation.tools.run_place_to_book_eval import _fold, _norm_title  # noqa: E402

DATASET_NAME = "book_recommendation_v1"
EVALSET_FILE = "evaluation/book_recommendation_v1.evalset.json"

MIN_RECS = 3
MAX_RECS = 5

# Release floor (2026-12-10): the shared 0.85 starting floor; raise it once a few runs confirm the baseline.
MIN_PASS_RATE = 0.85
NO_INVENTED_BOOK = "no_invented_book"
HARD_METRICS = (NO_INVENTED_BOOK,)

OPEN_LIBRARY_SEARCH = "https://openlibrary.org/search.json"
# Open Library asks automated clients to identify themselves; a generic name, no personal contact.
OPEN_LIBRARY_USER_AGENT = "storyland-ai-eval/1.0 (book recommendation eval)"

# Book verification outcomes.
VERIFIED = "verified"          # title found under the named author
WRONG_AUTHOR = "wrong_author"  # title found, but only under other authors
NOT_FOUND = "not_found"        # no book with this title: invented
UNVERIFIED = "unverified"      # Open Library could not be asked (network): the case is unscored


# ---------------------------------------------------------------------------
# Title and author matching
# ---------------------------------------------------------------------------

def main_title(title: Optional[str]) -> str:
    """The title without a subtitle (``"Istanbul: Memories and the City"`` → ``"Istanbul"``) or a trailing
    parenthetical (``"Shadow of the Wind (Cemetery of Forgotten Books, 1)"``)."""
    text = re.sub(r"\([^()]*\)\s*$", "", title or "").strip()
    return re.split(r"\s*[:;]\s+|\s+[-–—]\s+", text, maxsplit=1)[0].strip()


def norm_title(title: Optional[str]) -> str:
    """Casefolded, accent-free main title without punctuation or a leading article."""
    return _norm_title(main_title(title))


def titles_match(a: Optional[str], b: Optional[str]) -> bool:
    """Tolerant title equality: the normalized main titles are equal, or one full title starts with the other's
    main title (an edition that adds a subtitle or series name)."""
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    fa, fb = _norm_title(a), _norm_title(b)
    return fa.startswith(nb + " ") or fb.startswith(na + " ")


def _name_tokens(name: Optional[str]) -> List[str]:
    return [t for t in re.sub(r"[^\w\s]", " ", _fold(name)).split() if len(t) > 1]


def author_names(claimed: Optional[str]) -> List[str]:
    """The names an author string carries: ``"Pascal Mercier (Peter Bieri)"`` is both a pen name and a real name."""
    text = claimed or ""
    inner = re.findall(r"\(([^()]*)\)", text)
    main = re.sub(r"\([^()]*\)", " ", text).strip()
    return [n.strip() for n in [main, *inner] if n.strip()]


def authors_match(claimed: Optional[str], listed: List[str]) -> bool:
    """True when the claimed author's surname (or the surname of a name given in parentheses) matches one of the
    listed authors' names, allowing small transliteration differences (Erofeev / Yerofeyev)."""
    surnames = [tokens[-1] for tokens in (_name_tokens(n) for n in author_names(claimed)) if tokens]
    for name in listed or []:
        for token in _name_tokens(name):
            for surname in surnames:
                if token == surname or SequenceMatcher(None, token, surname).ratio() >= 0.8:
                    return True
    return False


def _search_title(title: str) -> str:
    """What to send Open Library as the title phrase: the main title without punctuation (a colon makes it miss)
    or a leading article (editions differ on "The Cathedral of the Sea" / "Cathedral of the Sea")."""
    text = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", main_title(title))).strip()
    stripped = re.sub(r"^(the|a|an)\s+", "", text, flags=re.IGNORECASE)
    return stripped or text


# ---------------------------------------------------------------------------
# Open Library
# ---------------------------------------------------------------------------

class OpenLibraryError(RuntimeError):
    """Open Library could not be asked (network error or a non-200 answer after retries)."""


class OpenLibrary:
    """Minimal Open Library search client with an in-run cache. ``search`` returns the ``docs`` list."""

    def __init__(self, timeout: float = 20.0, retries: int = 3, pause_s: float = 0.5):  # pragma: no cover - live only
        import httpx

        self._client = httpx.Client(timeout=timeout, headers={"User-Agent": OPEN_LIBRARY_USER_AGENT})
        self._retries = retries
        self._pause_s = pause_s
        self._cache: Dict[tuple, List[Dict[str, Any]]] = {}
        self.calls = 0

    def search(self, title: str, author: Optional[str] = None) -> List[Dict[str, Any]]:  # pragma: no cover - live only
        key = (title, author)
        if key in self._cache:
            return self._cache[key]
        # A phrase query on the ``title`` field, not the ``title=`` parameter: the parameter matches only a work's
        # primary title, so every translation missed (My Name Is Red is the work "Benim Adım Kırmızı"). The
        # fielded phrase also searches the editions' titles.
        params = {"q": f'title:"{title}"', "fields": "title,author_name,first_publish_year", "limit": "20"}
        if author:
            params["author"] = author
        last_error: Optional[Exception] = None
        for attempt in range(self._retries):
            try:
                self.calls += 1
                response = self._client.get(OPEN_LIBRARY_SEARCH, params=params)
                if response.status_code == 200:
                    docs = response.json().get("docs") or []
                    self._cache[key] = docs
                    time.sleep(self._pause_s)  # be polite: Open Library is a free service
                    return docs
                last_error = OpenLibraryError(f"HTTP {response.status_code}")
            except Exception as exc:  # network error: retry
                last_error = exc
            time.sleep(2 ** attempt)
        raise OpenLibraryError(f"Open Library search failed for {title!r}: {last_error}")


def verify_book(title: str, author: str, library) -> Dict[str, Any]:
    """Look the book up in Open Library. Returns ``{"status", "matched_title", "matched_authors"}``.

    ``library.search`` is a title-phrase search over every edition's title, so a translated title finds the
    work under its original title (My Name Is Red → "Benim Adım Kırmızı"); ``matched_title`` is that work title.

    1. Title + author search. Open Library's author filter also matches an author's alternate names (Sayaka
       Murata is listed as 村田沙耶香), so any hit verifies both the title and the author.
    2. Title-only search. A hit whose authors include the claimed one (transliteration-tolerant) is verified; hits
       only under other authors are ``wrong_author``; no hit at all is ``not_found``, an invented book.
    """
    query_title = _search_title(title)
    if not query_title:
        return {"status": NOT_FOUND, "matched_title": None, "matched_authors": []}
    try:
        names = author_names(author)
        hits = library.search(query_title, names[0]) if names else []
        if hits:
            return {"status": VERIFIED, "matched_title": hits[0].get("title"),
                    "matched_authors": hits[0].get("author_name") or []}
        title_hits = library.search(query_title)
    except OpenLibraryError as exc:
        return {"status": UNVERIFIED, "matched_title": None, "matched_authors": [], "error": str(exc)}
    for doc in title_hits:
        if authors_match(author, doc.get("author_name") or []):
            return {"status": VERIFIED, "matched_title": doc.get("title"),
                    "matched_authors": doc.get("author_name") or []}
    if title_hits:
        others = sorted({a for d in title_hits for a in (d.get("author_name") or [])})[:5]
        return {"status": WRONG_AUTHOR, "matched_title": title_hits[0].get("title"), "matched_authors": others}
    return {"status": NOT_FOUND, "matched_title": None, "matched_authors": []}


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

JudgeFn = Callable[[str], str]

# The judge's words: evaluation/judges/<BOOK_RECOMMENDATION_JUDGE_VERSION>.json.
_JUDGE = load_judge(BOOK_RECOMMENDATION_JUDGE_VERSION)
JUDGE_RUBRIC = _JUDGE["rubric"]


def build_judge_prompt(case: Dict[str, Any], recommendations: List[Dict[str, Any]]) -> str:
    recs = [
        {"index": i, "title": r.get("title"), "author": r.get("author"),
         "recommendation_basis": r.get("recommendation_basis"), "reason": r.get("reason")}
        for i, r in enumerate(recommendations)
    ]
    return _JUDGE["prompt"].format(
        book_title=case["book_title"],
        author=case["author"],
        destinations=", ".join(case["destinations"]),
        themes=", ".join(case["themes"]),
        rubric=JUDGE_RUBRIC,
        recommendations_json=json.dumps(recs, indent=2, ensure_ascii=False),
    )


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    return re.sub(r"\s*```$", "", text).strip()


def parse_judge(text: str, n: int) -> List[Dict[str, Any]]:
    """Parse and validate the judge's verdicts. Raises ``ValueError`` when it did not judge every reason."""
    data = json.loads(_strip_fences(text))
    verdicts = data.get("verdicts") if isinstance(data, dict) else data
    if not isinstance(verdicts, list):
        raise ValueError("judge answer has no verdicts list")
    by_index: Dict[int, Dict[str, Any]] = {}
    for v in verdicts:
        if isinstance(v, dict) and isinstance(v.get("index"), int):
            by_index[v["index"]] = v
    if sorted(by_index) != list(range(n)):
        raise ValueError(f"judge returned verdicts for {sorted(by_index)}, expected 0..{n - 1}")
    parsed = []
    for i in range(n):
        v = by_index[i]
        ties_to = str(v.get("ties_to", "none")).lower()
        if ties_to not in ("destination", "themes", "both", "none"):
            ties_to = "none"
        score = int(v.get("score", 1))
        score = min(5, max(1, score))
        specific = bool(v.get("specific"))
        invents = bool(v.get("invents_facts"))
        parsed.append({
            "ties_to": ties_to, "specific": specific, "invents_facts": invents, "score": score,
            "note": str(v.get("note", ""))[:300],
            "reason_ok": ties_to != "none" and specific and not invents,
        })
    return parsed


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _is_source_book(rec: Dict[str, Any], case: Dict[str, Any]) -> bool:
    titles = [case["book_title"], *(case.get("source_aliases") or [])]
    return any(titles_match(rec.get("title"), t) for t in titles)


def _duplicate_count(recommendations: List[Dict[str, Any]]) -> int:
    keys = [norm_title(r.get("title")) for r in recommendations]
    return len(keys) - len(set(keys))


def score_case(
    case: Dict[str, Any], output: Dict[str, Any], library, judge: Optional[JudgeFn] = None,
) -> Dict[str, Any]:
    """Score one case's agent output. ``output`` is ``{"recommendations": [...]}`` or ``{"error": "..."}``.

    Returns ``status`` "evaluated" with ``pass`` and the per-check signals, or "error" (unscored, blocks the
    release) when Open Library could not check a book.
    """
    result: Dict[str, Any] = {"item_id": case["eval_id"], "book_title": case["book_title"]}
    if output.get("error"):
        # The product answered the reader with an error: a failed case, not an unscored one.
        result.update({
            "status": "evaluated", "pass": False, "agent_error": output["error"], "n_recommendations": 0,
            "count_ok": False, "source_book_free": True, "n_duplicates": 0, "n_invented": 0,
            "n_wrong_author": 0, "books": [],
        })
        return result

    recs = list(output.get("recommendations") or [])
    books = []
    for rec in recs:
        check = verify_book(rec.get("title") or "", rec.get("author") or "", library)
        books.append({
            "title": rec.get("title"), "author": rec.get("author"),
            "recommendation_basis": rec.get("recommendation_basis"), "reason": rec.get("reason"),
            "is_source_book": _is_source_book(rec, case), **check,
        })

    unverified = [b["title"] for b in books if b["status"] == UNVERIFIED]
    if unverified:
        result.update({"status": "error", "reason": f"Open Library unreachable for {unverified}", "books": books})
        return result

    n = len(recs)
    result.update({
        "status": "evaluated",
        "n_recommendations": n,
        "count_ok": MIN_RECS <= n <= MAX_RECS,
        "source_book_free": not any(b["is_source_book"] for b in books),
        "n_duplicates": _duplicate_count(recs),
        "n_invented": sum(1 for b in books if b["status"] == NOT_FOUND),
        "n_wrong_author": sum(1 for b in books if b["status"] == WRONG_AUTHOR),
        "invented_books": [f"{b['title']} ({b['author']})" for b in books if b["status"] == NOT_FOUND],
        "wrong_author_books": [
            f"{b['title']} ({b['author']}; Open Library: {', '.join(b['matched_authors'][:3])})"
            for b in books if b["status"] == WRONG_AUTHOR
        ],
        "books": books,
    })
    deterministic_pass = (
        result["count_ok"] and result["source_book_free"] and result["n_duplicates"] == 0
        and result["n_invented"] == 0 and result["n_wrong_author"] == 0
    )
    result["deterministic_pass"] = deterministic_pass

    judge_pass = True
    if judge is not None and recs:
        try:
            verdicts = parse_judge(judge(build_judge_prompt(case, recs)), n)
            for book, verdict in zip(books, verdicts):
                book["judge"] = verdict
            result["reasons_ok"] = round(sum(v["reason_ok"] for v in verdicts) / n, 3)
            result["judge_score"] = round(sum(v["score"] for v in verdicts) / n, 3)
            result["n_invented_facts"] = sum(v["invents_facts"] for v in verdicts)
            judge_pass = all(v["reason_ok"] for v in verdicts)
        except Exception as exc:  # a judge that did not answer fails the case: the reasons were not checked
            result["judge_error"] = f"{type(exc).__name__}: {exc}"
            judge_pass = False
    result["judge_pass"] = judge_pass if judge is not None else None
    result["pass"] = bool(deterministic_pass and judge_pass)
    return result


def aggregate(evaluated: List[Dict[str, Any]]) -> Dict[str, float]:
    """Run-level means. ``no_invented_book`` is the share of cases with zero invented books (hard: must be 1.0)."""
    n = len(evaluated)
    if not n:
        return {}

    def mean(fn) -> float:
        return round(sum(fn(c) for c in evaluated) / n, 3)

    metrics = {
        "case_pass": mean(lambda c: float(c["pass"])),
        NO_INVENTED_BOOK: mean(lambda c: float(c["n_invented"] == 0)),
        "authors_correct": mean(lambda c: float(c["n_wrong_author"] == 0)),
        "count_in_range": mean(lambda c: float(c["count_ok"])),
        "no_source_book": mean(lambda c: float(c["source_book_free"])),
        "no_duplicates": mean(lambda c: float(c["n_duplicates"] == 0)),
        "agent_errors": float(sum(1 for c in evaluated if c.get("agent_error"))),
    }
    judged = [c for c in evaluated if "judge_score" in c]
    if judged:
        metrics["reasons_ok"] = round(sum(c["reasons_ok"] for c in judged) / len(judged), 3)
        metrics["judge_score"] = round(sum(c["judge_score"] for c in judged) / len(judged), 3)
        metrics["judged_cases"] = float(len(judged))
    return metrics


def build_summary(case_results: List[Dict[str, Any]], run_name: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    evaluated = [c for c in case_results if c.get("status") == "evaluated"]
    passed = sum(1 for c in evaluated if c["pass"])
    return {
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        **meta,
        "total": len(case_results),
        "evaluated": len(evaluated),
        "passed": passed,
        "failed": len(evaluated) - passed,
        "metrics": aggregate(evaluated),
        "case_results": case_results,
    }


def score_outputs(
    cases: List[Dict[str, Any]], outputs: Dict[str, Any], library, judge: Optional[JudgeFn] = None,
) -> List[Dict[str, Any]]:
    """Score every case. A case with no output is unscored (blocks the release)."""
    results = []
    for case in cases:
        output = outputs.get(case["eval_id"])
        if output is None:
            results.append({"item_id": case["eval_id"], "status": "skipped", "reason": "no agent output"})
            continue
        results.append(score_case(case, output, library, judge=judge))
    return results


def render_table(summary: Dict[str, Any]) -> str:
    lines = [
        "| Case | Books | Pass | Invented | Wrong author | Source/dupes | Reasons ok | Judge |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in summary["case_results"]:
        if c.get("status") != "evaluated":
            lines.append(f"| {c['item_id']} | - | UNSCORED ({c.get('reason')}) | | | | | |")
            continue
        if c.get("agent_error"):
            lines.append(f"| {c['item_id']} | 0 | FAIL (agent error: {c['agent_error']}) | | | | | |")
            continue
        invented = ", ".join(c.get("invented_books") or []) or "0"
        wrong = ", ".join(c.get("wrong_author_books") or []) or "0"
        source_dupes = f"{'source!' if not c['source_book_free'] else 'ok'}/{c['n_duplicates']}"
        reasons = "-" if c.get("reasons_ok") is None else f"{c['reasons_ok']:.2f}"
        judge = "-" if c.get("judge_score") is None else f"{c['judge_score']:.1f}"
        if c.get("judge_error"):
            judge = "error"
        lines.append(
            f"| {c['item_id']} | {c['n_recommendations']} | {'PASS' if c['pass'] else 'FAIL'} | {invented} | "
            f"{wrong} | {source_dupes} | {reasons} | {judge} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live generation: the production executor path
# ---------------------------------------------------------------------------

def load_cases(path: str = EVALSET_FILE) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text())["eval_cases"]


def seed_state(case: Dict[str, Any], chip_id: str) -> Dict[str, Any]:
    """The session state ``recommend_books`` reads after a compose: the book, the itinerary's city names, the
    book context's themes and the stored 'Find books like this' chip id."""
    from core.session_state import SessionStateKeys as K

    return {
        K.BOOK_TITLE: case["book_title"],
        K.AUTHOR: case["author"],
        K.BOOK_CONTEXT: {"themes": list(case["themes"])},
        K.FINAL_ITINERARY: {"cities": [{"name": city} for city in case["destinations"]]},
        K.BOOK_RECOMMENDATION_CHIP_ID: chip_id,
        K.BOOK_RECOMMENDATION_CHIP: {"id": chip_id, "label": "Find books like this", "action_prompt": ""},
    }


async def run_case(executor, case: Dict[str, Any], user_id: str = "eval_user") -> Dict[str, Any]:
    """Seed one session and drive ``executor.recommend_books``; return ``{"recommendations"}`` or ``{"error"}``,
    plus latency and the run's token usage."""
    from core.events import BookRecommendationsReady, WorkflowComplete, WorkflowError
    from core.executor import APP_NAME

    chip_id = str(uuid.uuid4())
    session = await executor.session_service.create_session(
        app_name=APP_NAME, user_id=user_id, state=seed_state(case, chip_id),
    )
    ready = error = None
    token_usage = None
    started = time.monotonic()
    async for ev in executor.recommend_books(
        job_id=session.id, action_id=chip_id, action_label="Find books like this", action_prompt="",
        user_id=user_id,
    ):
        if isinstance(ev, BookRecommendationsReady):
            ready = ev
        elif isinstance(ev, WorkflowError):
            error = ev
        elif isinstance(ev, WorkflowComplete):
            token_usage = ev.token_usage
    output: Dict[str, Any] = {"latency_s": round(time.monotonic() - started, 2), "token_usage": token_usage}
    if ready is not None:
        output["recommendations"] = ready.recommendations
    else:
        output["error"] = error.message if error else "no BookRecommendationsReady event"
    return output


async def generate_outputs(cases: List[Dict[str, Any]]) -> Dict[str, Any]:  # pragma: no cover - live only
    from common.config import load_config
    from common.logging import configure_logging
    from core.executor import WorkflowExecutor
    from core.types import ExecutorConfig

    config = load_config()
    configure_logging(level=config.log_level, enable_adk_debug=config.enable_adk_debug)
    exec_config = ExecutorConfig.from_config(config)
    exec_config.cache_enabled = False
    exec_config.use_database = False  # in-memory sessions
    executor = WorkflowExecutor(exec_config)
    outputs: Dict[str, Any] = {}
    try:
        for case in cases:
            print(f"  recommending for {case['book_title']} → {', '.join(case['destinations'])} …")
            try:
                outputs[case["eval_id"]] = await run_case(executor, case)
            except Exception as exc:  # the harness failed, not the product: leave the case unscored
                print(f"    harness error: {type(exc).__name__}: {exc}")
    finally:
        await executor.close()
    return outputs


def generation_cost(outputs: Dict[str, Any]) -> Optional[float]:
    """Summed agent cost; None when any case lacks a priced token usage (no Langfuse credentials or an
    unpriced model), so a partial sum never reads as the whole cost."""
    costs = []
    for out in outputs.values():
        usage = out.get("token_usage") or {}
        if usage.get("cost_unknown") or not isinstance(usage.get("cost_usd"), (int, float)):
            return None
        costs.append(usage["cost_usd"])
    return round(sum(costs), 4) if costs else None


# ---------------------------------------------------------------------------
# Langfuse experiment
# ---------------------------------------------------------------------------

def log_to_langfuse(summary: Dict[str, Any], cases: List[Dict[str, Any]]) -> None:  # pragma: no cover - live only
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
    by_id = {c["eval_id"]: c for c in cases}
    run_metadata = {
        "dataset_name": DATASET_NAME,
        "evaluation_type": "book_recommendation",
        "model_under_test": summary.get("model_under_test"),
        "judge_model": summary.get("judge_model"),
        "judge_prompt_versions": summary.get("judge_prompt_versions"),
        "prompt_version": summary.get("prompt_version"),
    }
    for result in summary["case_results"]:
        if result.get("status") != "evaluated":
            continue
        case = by_id[result["item_id"]]
        with langfuse.start_as_current_observation(
            as_type="span", name=summary["run_name"], metadata={**run_metadata, "eval_id": result["item_id"]},
        ) as span:
            try:
                span.update(
                    input={"book_title": case["book_title"], "author": case["author"],
                           "destinations": case["destinations"], "themes": case["themes"]},
                    output={"books": result.get("books"), "agent_error": result.get("agent_error")},
                )
                span.score_trace(name="case_pass", value=float(result["pass"]))
                span.score_trace(
                    name=NO_INVENTED_BOOK, value=float(result["n_invented"] == 0),
                    comment="1.0 = Open Library finds every recommended title"
                            + (f"; invented: {result['invented_books']}" if result.get("invented_books") else ""),
                )
                span.score_trace(
                    name="authors_correct", value=float(result["n_wrong_author"] == 0),
                    comment="1.0 = every title is listed under the named author"
                            + (f"; wrong: {result['wrong_author_books']}" if result.get("wrong_author_books") else ""),
                )
                span.score_trace(name="count_in_range", value=float(result["count_ok"]),
                                 comment=f"{result['n_recommendations']} recommendations (3-5 required)")
                span.score_trace(name="no_source_book", value=float(result["source_book_free"]))
                span.score_trace(name="no_duplicates", value=float(result["n_duplicates"] == 0))
                if result.get("judge_score") is not None:
                    span.score_trace(name="reasons_ok", value=float(result["reasons_ok"]),
                                     comment="share of reasons tied to the trip or themes, specific, nothing invented")
                    span.score_trace(name="judge_score", value=float(result["judge_score"]),
                                     comment="mean judge score of the reasons (1-5)")
            finally:
                link_experiment_item(
                    span,
                    run_name=summary["run_name"],
                    run_metadata=run_metadata,
                    dataset_id=getattr(dataset, "id", None),
                    dataset_name=DATASET_NAME,
                    dataset_item_id=result["item_id"],
                    run_description=f"book recommendation eval of {DATASET_NAME}",
                )
    langfuse.flush()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None, library=None, judge: Optional[JudgeFn] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Book recommendation eval (book_recommendation_v1)")
    parser.add_argument("--outputs", help="Score this saved outputs file instead of running the agent")
    parser.add_argument("--evalset", default=EVALSET_FILE)
    parser.add_argument("--max-cases", type=int, default=None, help="Limit number of cases (default: all)")
    parser.add_argument("--output-dir", default="evaluation/results", help="Directory for the local results")
    parser.add_argument("--no-judge", action="store_true", help="Deterministic checks only, no judge call")
    parser.add_argument("--judge-model", default=None,
                        help="Judge model id (default: the pinned _DEFAULT_JUDGE_MODEL in llm_scorer.py)")
    parser.add_argument("--log-langfuse", action="store_true",
                        help="Write the run as a Langfuse experiment on the book_recommendation_v1 dataset")
    add_batch_args(parser)
    add_trace_args(parser)
    add_gate_args(parser, MIN_PASS_RATE)
    args = parser.parse_args(argv)

    from agents.prompts import CURRENT_PROMPT_VERSION
    from evaluation.tools.run_place_recall_eval import check_batch_args, make_judge

    check_batch_args(parser, args)
    if args.no_trace and args.log_langfuse:
        parser.error("--no-trace and --log-langfuse exclude each other")
    configure_tracing(args.no_trace)  # also loads .env
    cases = load_cases(args.evalset)
    if args.max_cases:
        cases = cases[: args.max_cases]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, Any] = {
        "prompt_version": CURRENT_PROMPT_VERSION,
        "model_under_test": os.getenv("MODEL_NAME") or "gemini-3.1-flash-lite",
    }
    if args.outputs:
        outputs = json.loads(Path(args.outputs).read_text())
        saved_meta = outputs.pop("_meta", None)
        if saved_meta:  # the generating run's identity wins over this process's
            meta.update({k: v for k, v in saved_meta.items() if k in ("prompt_version", "model_under_test")})
        meta["research"] = (saved_meta or {}).get("research", UNRECORDED)
        meta["outputs_file"] = args.outputs
    else:  # pragma: no cover - live only
        print(f"Running the agent on {len(cases)} cases (prompt {meta['prompt_version']}, "
              f"model {meta['model_under_test']}) …")
        meta["research"] = LIVE  # this flow never reads the research store
        outputs = asyncio.run(generate_outputs(cases))
        outputs_path = out_dir / f"book_recommendation_outputs_{stamp}.json"
        outputs_path.write_text(json.dumps({"_meta": meta, **outputs}, indent=2, ensure_ascii=False, default=str))
        meta["outputs_file"] = str(outputs_path)
        meta["generation_cost_usd"] = generation_cost(outputs)

    if judge is None and not args.no_judge:  # pragma: no cover - live only
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("GOOGLE_API_KEY missing — run with --no-judge for the deterministic checks only")
            return 1
        judge = make_judge(api_key, args, out_dir, stamp)
    if args.no_judge:
        judge = None
    meta["judge_model"] = getattr(judge, "model_name", "custom") if judge is not None else None
    meta["judge_prompt_versions"] = (
        judge_prompt_versions(["book_recommendation_reasons"]) if judge is not None else None
    )
    library = library or OpenLibrary()

    if isinstance(judge, BatchJudge):
        try:
            results = judge.score(lambda ask: score_outputs(cases, outputs, library, judge=ask))
        except BatchJudgeError as exc:
            print(f"Batch judge failed: {exc}. Outputs kept at {meta['outputs_file']}")
            return 1
        meta["judge_batch"] = True
    else:
        results = score_outputs(cases, outputs, library, judge=judge)
    if judge is not None and hasattr(judge, "cost_usd"):  # pragma: no cover - live only
        meta["judge_calls"] = judge.calls
        meta["judge_cost_usd_estimate"] = judge.cost_usd()

    summary = build_summary(results, run_name=f"bookrec_eval_{stamp}", meta=meta)
    # Local results first, so a Langfuse failure never loses a run.
    results_path = out_dir / f"book_recommendation_{stamp}.json"
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    table = render_table(summary)
    (out_dir / f"book_recommendation_{stamp}.md").write_text(table + "\n")
    if args.log_langfuse:  # pragma: no cover - live only
        try:
            log_to_langfuse(summary, cases)
            print(f"Langfuse experiment: {summary['run_name']} on dataset {DATASET_NAME}")
        except Exception as exc:
            print(f"Langfuse logging failed ({type(exc).__name__}: {exc}); local results kept at {results_path}")

    print(table)
    print(f"\nResult: {summary['passed']}/{summary['evaluated']} PASS | Metrics: {json.dumps(summary['metrics'])}")
    for key in ("generation_cost_usd", "judge_cost_usd_estimate"):
        if key in meta:
            print(f"{key}: {meta[key]}")
    print(f"Results: {results_path}")
    return exit_with_verdict(summary, args.min_pass_rate, HARD_METRICS, results_path=results_path)


if __name__ == "__main__":
    sys.exit(main())

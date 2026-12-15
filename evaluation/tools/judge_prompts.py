"""Versioned judge prompts (2026-12-13: "every prompt we use must be versioned").

Every prompt an eval sends to a judge model lives in ``evaluation/judges/<name>_vN.json``,
not in code. The constants below name the version each judge uses; a wording change is a
new file and a bump here, never an edit of a published file. Each runner stamps
``judge_prompt_versions()`` (only the judges it uses) into its results JSON and its
Langfuse run metadata, so two runs are comparable only when their judge versions match.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable

JUDGES_DIR = Path(__file__).resolve().parents[1] / "judges"

ITINERARY_JUDGE_VERSION = "itinerary_quality_v1"
COVERAGE_JUDGE_VERSION = "criteria_coverage_v1"
BOOK_RECOMMENDATION_JUDGE_VERSION = "book_recommendation_reasons_v1"
PLACE_RECALL_ALIAS_JUDGE_VERSION = "place_recall_alias_v1"
PLACE_RECALL_FILLER_JUDGE_VERSION = "place_recall_filler_v1"

#: Judge name (stable, used as the key in results) -> current version.
JUDGE_VERSIONS: Dict[str, str] = {
    "itinerary_quality": ITINERARY_JUDGE_VERSION,
    "criteria_coverage": COVERAGE_JUDGE_VERSION,
    "book_recommendation_reasons": BOOK_RECOMMENDATION_JUDGE_VERSION,
    "place_recall_alias": PLACE_RECALL_ALIAS_JUDGE_VERSION,
    "place_recall_filler": PLACE_RECALL_FILLER_JUDGE_VERSION,
}


@lru_cache(maxsize=None)
def load_judge(version: str) -> dict:
    """The judge file ``evaluation/judges/<version>.json``. Raises FileNotFoundError if absent."""
    return json.loads((JUDGES_DIR / f"{version}.json").read_text(encoding="utf-8"))


def judge_prompt_hash(version: str) -> str:
    """Short content hash of a judge file; '' if unreadable, never raises."""
    try:
        return hashlib.sha1((JUDGES_DIR / f"{version}.json").read_bytes()).hexdigest()[:12]
    except OSError:
        return ""


def judge_prompt_versions(names: Iterable[str]) -> Dict[str, str]:
    """``{judge name: "<version>@<hash>"}`` for the judges a run uses, for its results and metadata."""
    return {name: f"{JUDGE_VERSIONS[name]}@{judge_prompt_hash(JUDGE_VERSIONS[name])}" for name in names}

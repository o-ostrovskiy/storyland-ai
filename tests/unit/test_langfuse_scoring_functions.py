"""ai-private#148: the scoring functions' names come from the versioned judge file.

`LangfuseEvalPipeline.create_scoring_functions` used to hold its own copy of the
six itinerary rubric texts (stale once they moved to
`evaluation/judges/itinerary_quality_v1.json`, storyland-ai#373). It never sent
them to a model; it only returned their names. It now reads the judge file.
"""
import json
from pathlib import Path

from evaluation.tools.langfuse_eval import LangfuseEvalPipeline

JUDGE = Path(__file__).resolve().parents[2] / "evaluation" / "judges" / "itinerary_quality_v1.json"


def _pipeline() -> LangfuseEvalPipeline:
    # The constructor checks Langfuse credentials over the network; this
    # method needs none of that.
    return object.__new__(LangfuseEvalPipeline)


def test_the_scoring_functions_are_the_judge_files_criteria_in_order():
    criteria = json.loads(JUDGE.read_text(encoding="utf-8"))["criteria"]
    assert _pipeline().create_scoring_functions() == list(criteria)


def test_a_criterion_added_to_the_judge_file_is_a_scoring_function(monkeypatch):
    from evaluation.tools import langfuse_eval

    monkeypatch.setitem(langfuse_eval.SCORING_CRITERIA, "pacing", "Evaluate the pacing.")
    assert _pipeline().create_scoring_functions()[-1] == "pacing"

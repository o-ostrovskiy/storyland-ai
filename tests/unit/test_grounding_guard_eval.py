"""Eval results say what the grounding guards caught (storyland-ai-private#30)."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.extraction import downgrade_ungrounded_match_types, filter_grounded_recommendations, grounding_token_set
from core.guard_counts import record_guard_counts
from evaluation.tools.grounding_guard import (
    aggregate_grounding_guard,
    grounding_guard_report_lines,
    probe_adversarial_stops,
    summarize_grounding_guard,
)

EVALUATION = Path(__file__).resolve().parents[2] / "evaluation"
RESEARCH = "Elizabeth walks to Meryton. The Pump Room in Bath still serves tea by the riverside, in two rooms."


def _itinerary():
    return {"cities": [{"stops": [
        {"name": "The Grand Pump Room", "match_type": "literal"},
        {"name": "Netherfield Lantern Museum", "match_type": "historical"},
    ]}]}


def test_the_guards_name_what_they_changed_only_while_someone_records():
    with record_guard_counts() as counts:
        downgrade_ungrounded_match_types(_itinerary(), RESEARCH)
        filter_grounded_recommendations(
            {"recommendations": [{"title": "Bath"}, {"title": "Emma"}]}, "Bath is a novel"
        )
    assert counts == {"stops_downgraded": ["Netherfield Lantern Museum"], "titles_dropped": ["Emma"]}
    downgrade_ungrounded_match_types(_itinerary(), RESEARCH)
    assert counts["stops_downgraded"] == ["Netherfield Lantern Museum"]


def test_the_probe_uses_the_production_rule_and_names_the_misses():
    """"Meryton Riverside Tea Rooms" is invented, and its words are all in the text,
    far apart. The guard lets it through today; the report has to say so."""
    probe = probe_adversarial_stops(["Meryton Riverside Tea Rooms", "Wickham's Old Coffee House"], RESEARCH)
    assert probe == {
        "measured": True, "stops": 2,
        "caught": ["Wickham's Old Coffee House"], "missed": ["Meryton Riverside Tea Rooms"],
    }


@pytest.mark.parametrize("text, disqualified", [("", False), (RESEARCH, True)], ids=["no research", "unverified"])
def test_a_run_without_usable_research_measures_nothing(text, disqualified):
    """There the guard passes or weakens everything, so a count would say nothing about names."""
    probe = probe_adversarial_stops(["Meryton Riverside Tea Rooms"], text, disqualified)
    assert (probe["measured"], probe["caught"], probe["missed"]) == (False, [], [])
    assert probe_adversarial_stops(None, RESEARCH) is None


def test_the_roll_up_and_the_report_lines():
    counts = {"stops_downgraded": ["A"], "titles_dropped": []}
    probe = probe_adversarial_stops(["Meryton Riverside Tea Rooms", "Wickham's Old Coffee House"], RESEARCH)
    unmeasured = probe_adversarial_stops(["X"], "")
    rolled = aggregate_grounding_guard([
        {"grounding_guard": summarize_grounding_guard(counts, probe)},
        {"grounding_guard": summarize_grounding_guard(counts, unmeasured)},
        {"status": "failed"},
    ])
    assert (rolled["stops_downgraded"], rolled["titles_dropped"]) == (2, None)
    assert grounding_guard_report_lines(rolled) == [
        "Grounding guard [deterministic]: 2 stop(s) weakened to vibe, no book recommendations in this run, in 2 case(s)",
        "  invented stops caught: 1/2; 1 case(s) had no research to check against",
        "  MISSED invented stop (file a card): Meryton Riverside Tea Rooms",
    ]
    assert aggregate_grounding_guard([{"status": "failed"}]) is None
    assert grounding_guard_report_lines(None) == []


def test_every_itinerary_case_has_long_invented_names():
    """Three words or more: only there does the rule let one word be missing."""
    for name in ("storyland_eval", "books_v1"):
        for case in json.loads((EVALUATION / f"{name}.evalset.json").read_text())["eval_cases"]:
            assert len(case["adversarial_stops"]) >= 2, case["eval_id"]
            assert all(len(grounding_token_set(stop)) >= 3 for stop in case["adversarial_stops"]), case["eval_id"]


def test_the_names_reach_the_langfuse_dataset_item(tmp_path):
    from evaluation.tools.langfuse_eval import LangfuseEvalPipeline

    sent = []
    pipeline = LangfuseEvalPipeline.__new__(LangfuseEvalPipeline)
    pipeline.client = SimpleNamespace(
        create_dataset=lambda **_: None, create_dataset_item=lambda **kw: sent.append(kw)
    )
    pipeline.create_dataset_from_evalset(str(EVALUATION / "storyland_eval.evalset.json"))
    assert sent[0]["metadata"]["adversarial_stops"] == ["Meryton Riverside Tea Rooms", "Wickham's Old Regiment Coffee House"]


async def test_an_itinerary_eval_run_writes_both_counts_and_the_probe(monkeypatch):
    """The real dataset loop and case path, so a dropped wiring line goes red."""
    import evaluation.tools.run_scheduled_eval as runner
    from tests.unit import test_invented_reason as fakes

    real_downgrade = runner.apply_production_grounding_downgrade
    fakes._fake_the_runner(monkeypatch, runner)
    monkeypatch.setattr(runner, "apply_production_grounding_downgrade", real_downgrade)
    state = SimpleNamespace(
        book_context=None, city_discovery=None, landmark_discovery=None, author_sites=None, user_preferences=None,
        present_discovery_keys=[], discovery_verification_ran=True, all_discovery_unverified=False,
        grounding_research_text=RESEARCH,
    )
    monkeypatch.setattr(runner, "SessionStateAccessor", lambda _state: state)
    monkeypatch.setattr(runner, "_run_evaluation_case", _with_names(runner._run_evaluation_case))
    config = SimpleNamespace(
        langfuse_secret_key="s", langfuse_public_key="p", langfuse_host=None,
        retry_attempts=1, retry_exp_base=2, retry_max_delay=1, model_name="m", google_api_key="k",
        discovery_research_model_name="m", discovery_research_thinking_level=None,
    )
    result = await runner.run_evaluation_on_dataset("itinerary_v1", config, max_cases=1)
    (case,) = result["case_results"]
    guard = case["grounding_guard"]
    assert guard["stops_downgraded"] == len(guard["downgraded_stops"])
    assert guard["titles_dropped"] is None  # this flow asks for no books
    assert guard["adversarial"]["missed"] == ["Meryton Riverside Tea Rooms"]
    assert result["grounding_guard"]["adversarial_missed"] == ["Meryton Riverside Tea Rooms"]


def _with_names(run_case):
    async def wrapped(**kwargs):
        kwargs["item_metadata"] = {**kwargs["item_metadata"], "adversarial_stops": ["Meryton Riverside Tea Rooms"]}
        return await run_case(**kwargs)

    return wrapped


def test_a_recommendation_run_names_the_dropped_titles():
    """Through run_case, the function the live runner drives."""
    from core.events import BookRecommendationsReady
    from evaluation.tools.run_book_recommendation_eval import run_case
    from tests.unit.test_book_recommendation_eval import CASE, GOOD, _FakeExecutor

    class _Filtering(_FakeExecutor):
        async def recommend_books(self, **kwargs):
            filter_grounded_recommendations({"recommendations": [{"title": "Bath"}, {"title": "Emma"}]}, "Bath")
            async for ev in super().recommend_books(**kwargs):
                yield ev

    executor = _Filtering([BookRecommendationsReady(recommendations=GOOD, book_recommendation_count=1)])
    output = asyncio.run(run_case(executor, CASE))
    assert (output["grounding_guard"]["titles_dropped"], output["grounding_guard"]["dropped_titles"]) == (1, ["Emma"])

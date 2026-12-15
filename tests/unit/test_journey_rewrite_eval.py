"""The journey-rewrite eval (evaluation/tools/run_journey_rewrite_eval.py): no model calls here."""

import copy
import json

import pytest

from core.journey_rewrite import JOURNEY_REWRITE_PROMPT_VERSION, build_prompt, rewrite_prompt_text
from evaluation.tools import run_journey_rewrite_eval as ev

CASES = ev.load_cases()
_MARKER = "Return only JSON with exactly the same structure and the same number of towns and stops:\n"


def _clean_answer(prompt: str) -> str:
    """A rule-abiding answer built from the skeleton at the end of the prompt."""
    skeleton, _ = json.JSONDecoder().raw_decode(prompt[prompt.index(_MARKER) + len(_MARKER):])
    answer = copy.deepcopy(skeleton)
    if "travel_note" in answer:
        answer["travel_note"] = "One day in each town."
    answer["headline"] = "Follow the story from town to town"
    answer["summary_text"] = "The story moves between the towns below, and each stop is a place from it."
    for city in answer["cities"]:
        city["overview"] = f"{city['name']} holds places from the story."
        for stop in city["stops"]:
            stop["reason"] = f"A scene of the story happens at {stop['name']}."
            stop["book_hook"] = ""
            stop["notes"] = "Check the opening hours before you go."
    return json.dumps(answer)


async def _fake_model(prompt: str) -> str:
    return _clean_answer(prompt)


def _outputs():
    import asyncio

    outputs = asyncio.run(ev.generate_outputs(CASES, _fake_model))
    outputs.pop("_meta")
    return outputs


def test_the_evalset_has_eight_saved_journeys_of_every_kind():
    assert len(CASES) == 8
    assert {c["kind"] for c in CASES} == {"book", "film", "series"}
    assert any(c["travel_note"] is None for c in CASES)
    for case in CASES:
        # every case renders a prompt under the current version
        assert build_prompt(case["itinerary"], case["title"], case["creator"], case["kind"], case["travel_note"])


def test_a_clean_rewrite_of_every_case_passes_and_allows_the_release(tmp_path, capsys):
    code = ev.main(["--live", "--output-dir", str(tmp_path)], generate=_fake_model)
    assert code == 0
    assert "RELEASE: ALLOWED" in capsys.readouterr().out
    result = json.loads(next(tmp_path.glob("journey_rewrite_2*.json")).read_text())
    assert result["prompt_version"] == JOURNEY_REWRITE_PROMPT_VERSION
    assert result["prompt_hash"]
    assert result["passed"] == 8 and result["metrics"]["mean_attempts"] == 1.0
    assert all(result["metrics"][c] == 1.0 for c in ev.CHECKS)
    assert result["release_gate"]["allowed"] is True


def test_outputs_mode_rescores_saved_answers(tmp_path):
    path = tmp_path / "outputs.json"
    path.write_text(json.dumps(_outputs()))
    assert ev.main(["--outputs", str(path), "--output-dir", str(tmp_path)]) == 0


def _first(outputs):
    eval_id = CASES[0]["eval_id"]
    return eval_id, outputs[eval_id]["itinerary"]


@pytest.mark.parametrize("breaks, check", [
    (lambda it: it["cities"][0]["stops"].pop(), ev.SHAPE_KEPT),
    (lambda it: it["cities"][0]["stops"][0].update(address="Elsewhere"), ev.IDENTITY_KEPT),
    (lambda it: it.update(summary_text="A vibrant scene unfolds."), ev.TEXT_CLEAN),
    (lambda it: it["cities"][0]["stops"][0].update(reason="Harry arrives here in 1999."), ev.NO_NEW_YEARS),
    (lambda it: it["cities"][0]["stops"][0].update(highlights=["a phrase that is not there"]), ev.HIGHLIGHTS_INTACT),
    (lambda it: it["cities"][0].update(overview="The **bridge** is here."), ev.HIGHLIGHTS_INTACT),
])
def test_each_broken_check_fails_the_case_and_blocks_the_release(breaks, check):
    outputs = _outputs()
    eval_id, itinerary = _first(outputs)
    breaks(itinerary)
    summary = ev.score_outputs(CASES, outputs, run_name="t")
    case = next(r for r in summary["case_results"] if r["item_id"] == eval_id)
    assert case[check] is False and case["pass"] is False
    from evaluation.tools.release_gate import verdict

    allowed, reasons = verdict(summary, ev.MIN_PASS_RATE, ev.HARD_METRICS)
    assert not allowed and any(check in r for r in reasons)


def test_a_refused_rewrite_fails_its_case_but_one_in_eight_still_passes_the_floor():
    outputs = _outputs()
    outputs[CASES[0]["eval_id"]] = {"error": "old language left: 'budget'", "attempts": 3}
    summary = ev.score_outputs(CASES, outputs, run_name="t")
    assert summary["metrics"]["rewritten"] == 0.875 and summary["passed"] == 7
    from evaluation.tools.release_gate import verdict

    assert verdict(summary, ev.MIN_PASS_RATE, ev.HARD_METRICS)[0] is True


def test_a_missing_output_blocks_the_release():
    outputs = _outputs()
    outputs.pop(CASES[-1]["eval_id"])
    summary = ev.score_outputs(CASES, outputs, run_name="t")
    from evaluation.tools.release_gate import verdict

    allowed, reasons = verdict(summary, ev.MIN_PASS_RATE, ev.HARD_METRICS)
    assert not allowed and any("skipped" in r for r in reasons)


def test_retries_are_counted():
    import asyncio

    calls = []

    async def first_answer_stale(prompt):
        calls.append(prompt)
        answer = json.loads(_clean_answer(prompt))
        if len(calls) == 1:
            answer["summary_text"] = "This itinerary explores Scotland."
        return json.dumps(answer)

    outputs = asyncio.run(ev.generate_outputs(CASES[:1], first_answer_stale))
    assert outputs[CASES[0]["eval_id"]]["attempts"] == 2
    assert outputs["_meta"]["calls"] == 2 and outputs["_meta"]["cost_usd_estimate"] > 0
    assert "Your previous answer was refused" in calls[1]


def test_the_prompt_version_flag_picks_the_file():
    assert rewrite_prompt_text(JOURNEY_REWRITE_PROMPT_VERSION)["version"] == JOURNEY_REWRITE_PROMPT_VERSION
    with pytest.raises(FileNotFoundError):
        rewrite_prompt_text("journey_rewrite_v999")

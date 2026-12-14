"""QA 186: a fresh composition gets the text-only rewrite's checks."""

import json
from types import SimpleNamespace

import pytest

from core.executor import WorkflowExecutor
from core.types import ExecutorConfig

BAD = {
    "headline": "Follow Harry north",
    "summary_text": "Follow Harry north. See the eerie, sinister viaduct.",
    "cities": [{"name": "Glenfinnan", "country": "UK", "days_suggested": 1, "overview": "A rugged glen.",
                "stops": [{"name": "Glenfinnan Viaduct", "reason": "The towering viaduct echoes Harry's isolation."}]}],
}
GOOD_ANSWER = {
    "travel_note": "",
    "headline": "Follow Harry north to the viaduct",
    "summary_text": "Harry rides the Hogwarts Express north over the Glenfinnan Viaduct.",
    "cities": [{"name": "Glenfinnan", "days": 1, "overview": "The glen where the train crosses.",
                "stops": [{"name": "Glenfinnan Viaduct", "reason": "The Hogwarts Express crosses this bridge in the films."}]}],
}


def _executor(generate, on=True):
    return SimpleNamespace(
        _config=ExecutorConfig(model_name="m", google_api_key="k", journey_text_check=on),
        _journey_text_generate=generate,
    )


def _gen(*answers):
    calls = []

    async def generate(prompt):
        calls.append(prompt)
        return json.dumps(answers[min(len(calls) - 1, len(answers) - 1)])

    return generate, calls


@pytest.mark.asyncio
async def test_a_journey_that_breaks_a_rule_is_rewritten_with_the_same_stops():
    generate, calls = _gen(GOOD_ANSWER)
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), json.loads(json.dumps(BAD)),
                                                     "Harry Potter", "J.K. Rowling", "book", "job-1234")
    assert out["summary_text"].startswith("Harry rides")
    assert [s["name"] for s in out["cities"][0]["stops"]] == ["Glenfinnan Viaduct"]
    assert len(calls) == 1 and "'eerie'" in calls[0] and "'towering'" in calls[0]


@pytest.mark.asyncio
async def test_a_clean_journey_makes_no_call():
    generate, calls = _gen(GOOD_ANSWER)
    clean = {**GOOD_ANSWER, "cities": [{"name": "Glenfinnan", "days_suggested": 1,
                                         "stops": [{"name": "Glenfinnan Viaduct", "reason": "The train crosses here."}]}]}
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), clean, "t", "c", "book", "job-1234")
    assert out is clean and calls == []


@pytest.mark.asyncio
async def test_a_failed_rewrite_keeps_the_composed_journey_and_off_means_off():
    generate, calls = _gen(BAD)  # the rewrite keeps breaking the rules
    bad = json.loads(json.dumps(BAD))
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), bad, "t", "c", "book", "job-1234")
    assert out is bad and len(calls) == 3
    generate, calls = _gen(GOOD_ANSWER)
    out = await WorkflowExecutor._clean_journey_text(_executor(generate, on=False), bad, "t", "c", "book", "job-1234")
    assert out is bad and calls == []


def test_the_app_turns_the_check_on():
    config = SimpleNamespace(model_name="m", google_api_key="k", workflow_timeout=1, database_url=None,
                             use_database=False, langfuse_secret_key=None, langfuse_public_key=None,
                             langfuse_host=None, environment="test")
    assert ExecutorConfig.from_config(config).journey_text_check is True
    assert ExecutorConfig(model_name="m", google_api_key="k").journey_text_check is False



@pytest.mark.asyncio
async def test_the_composer_rewrite_asks_for_no_travel_note_and_ignores_one():
    """QA 186 on staging: every retry was refused for a "This journey…" travel
    note the composed journey does not even have."""
    answer = {**GOOD_ANSWER, "travel_note": "This journey visits the glen."}
    generate, calls = _gen(answer)
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), json.loads(json.dumps(BAD)),
                                                     "Harry Potter", "J.K. Rowling", "book", "job-1234")
    assert out["summary_text"].startswith("Harry rides") and len(calls) == 1
    assert '"travel_note"' not in calls[0] and "travel_note, headline" not in calls[0]

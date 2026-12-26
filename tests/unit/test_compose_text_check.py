"""QA 186: a fresh composition gets the text-only rewrite's checks."""

import json
from types import SimpleNamespace

import pytest

from agents.prompts import load_prompts
from core.executor import WorkflowExecutor
from core.journey_rewrite import _checked_texts, merge, text_problem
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


def sent(prompt):
    """The sentences that a fix request asks for."""
    return json.loads(prompt.split("The sentences to fix:\n", 1)[1])["sentences"]


def _fix(*rounds):
    """A model that answers each request with a new sentence per field (or per stop and field)."""
    calls = []

    async def generate(prompt):
        texts = rounds[min(len(calls), len(rounds) - 1)]
        calls.append(prompt)
        return json.dumps({"sentences": [{"id": s["id"], "sentence": texts[s["field"]]} for s in sent(prompt) if s["field"] in texts]})

    return generate, calls


GOOD = {
    "headline": "Follow Harry north to the viaduct", "summary_text": "Harry rides the Hogwarts Express north.",
    "overview": "The Hogwarts Express crosses this glen.", "reason": "The Hogwarts Express crosses this bridge in the films.",
}


def _gen(*answers):
    calls = []

    async def generate(prompt):
        calls.append(prompt)
        return json.dumps(answers[min(len(calls) - 1, len(answers) - 1)])

    return generate, calls


@pytest.mark.asyncio
async def test_a_journey_that_breaks_a_rule_is_rewritten_with_the_same_stops():
    generate, calls = _fix(GOOD)
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), json.loads(json.dumps(BAD)),
                                                     "Harry Potter", "J.K. Rowling", "book", "job-1234")
    assert out["summary_text"].startswith("Harry rides") and text_problem(out) is None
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
    generate, calls = _fix({k: "The rugged glen." for k in GOOD})  # every answer breaks the rules
    bad = json.loads(json.dumps(BAD))
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), bad, "t", "c", "book", "job-1234")
    assert out == bad and len(calls) == 3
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
async def test_the_fix_never_asks_for_a_travel_note():
    """QA 186 on staging: every retry was refused for a "This journey…" travel
    note the composed journey does not even have."""
    generate, calls = _fix(GOOD)
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), json.loads(json.dumps(BAD)),
                                                     "Harry Potter", "J.K. Rowling", "book", "job-1234")
    assert out["summary_text"].startswith("Harry rides") and len(calls) == 1
    assert "travel_note" not in out and all(s["field"] != "travel_note" for s in sent(calls[0]))


# --- ai-private#183: no text says that a story is "set in" a place ---------------------------

SET_IN = [
    "Prague serves as the location for the scenes set in Zurich.",  # prod, 2026-12-24
    "The novel is set in the Dublin suburbs.", "The story, set in Paris, begins with a letter.",
    "This is the chapter that is mostly set on Capri.", "Emma is set in a small English town.",
    "Set in 1920s Paris, the book follows two friends.", "She sets her novel in Naples.", "Some scenes in the book are set in Lisbon.",
    "Much of the novel is set in a mill town.", "The second half of the story is set in 1944.",
    "The memoir, set in postwar Trieste, ends there.", "The story of the two sisters is set on the Isle of Skye.",
]
NOT_SET_IN = [
    "The chess set in the window is the one from the film.", "They set off at dawn.", "Harry and Ron set out for the lake.",
    "Visit the film set in Malta.", "A plaque set in the wall names the author.", "The scene set him on edge.",
    "The books set in motion a long quarrel.", "The table is set in the garden.", "The sun sets in the west.",
    "The story opens in Zurich.", "A tea set in the museum belonged to the author.", "Look for the stone set in gold.",
    # Review of 2026-12-26: each of these cost a rewrite.
    "Emma is set on finding a husband for Harriet.", "Rebecca was dead set against the marriage.",
    "Lines from the book are set in the pavement.", "A series of brass plaques is set in the pavement.",
    "The fog sets the scene in the first chapter.", "Emma is set in her ways.", "Gatsby sets the book in the library.",
    "A line of the poem is set in bronze above the door.",
]


def _journey(where, text):
    out = json.loads(json.dumps(GOOD_ANSWER))
    city = out["cities"][0]
    {"headline": out, "summary_text": out, "overview": city}.get(where, city["stops"][0])[where] = text
    return out


@pytest.mark.parametrize("text", SET_IN)
@pytest.mark.parametrize("where", ["headline", "summary_text", "overview", "reason", "book_hook", "notes"])
def test_set_in_is_refused_in_every_text(text, where):
    problem = text_problem(_journey(where, text), title="Emma")
    assert problem and "set" in problem.lower() and "takes place in" in problem


@pytest.mark.parametrize("text", NOT_SET_IN)
def test_other_sets_stay(text):
    for title in ("", "Emma", "Rebecca"):
        assert text_problem(_journey("reason", text), title=title) is None


def test_the_travel_note_is_checked_and_a_title_is_not():
    assert text_problem(_journey("reason", "The train crosses here."), "The scenes set in Zurich come first.")
    assert text_problem(_journey("reason", "The Scenes Set in Stone happens here."), title="The Scenes Set in Stone") is None


# --- ai-private#186: "trips" and an opening that is a command ---------------------------------

GROWN_UPS = "In Grown Ups, Jessie Casey organizes and pays for most of the family's trips."


@pytest.mark.parametrize("where", ["headline", "summary_text", "overview"])
async def test_a_composed_text_with_trips_is_written_again(where):
    generate, calls = _fix(GOOD)
    out = await WorkflowExecutor._clean_journey_text(
        _executor(generate), _composed(where, GROWN_UPS), "Grown Ups", "Marian Keyes", "book", "job-1234")
    assert len(calls) == 1 and "'trips'" in calls[0]
    assert "trip" not in json.dumps(out)


@pytest.mark.parametrize("command", ["Start in the Dublin suburb.", "Begin in Foxrock.", "Jessie pays for all. Start in Foxrock.",
                                     "Start at the gate.", "Begin with the harbor.", "Start your walk in Dún Laoghaire."])
async def test_an_opening_that_tells_the_reader_to_start_is_written_again(command):
    generate, calls = _fix(GOOD)
    out = await WorkflowExecutor._clean_journey_text(
        _executor(generate), _composed("summary_text", command), "Grown Ups", "Marian Keyes", "book", "job-1234")
    assert len(calls) == 1 and out["summary_text"].endswith(GOOD["summary_text"]) and "tart in" not in out["summary_text"]


@pytest.mark.parametrize("opening", ["Start of the war: Pierre stays in Moscow.", "Beginning in Foxrock, the Caseys quarrel.",
                                     "Start and end meet at the harbor."])
def test_a_sentence_that_only_opens_with_the_word_stays(opening):
    assert text_problem(_journey("summary_text", opening)) is None


def test_start_and_begin_inside_a_sentence_stay():
    assert text_problem(_journey("summary_text", "Jessie Casey starts in Foxrock. The quarrels begin in Killarney.")) is None


def _composed(where, text):
    """A composition as the model returns it: ``days_suggested``, no travel note."""
    out = _journey(where, text)
    out.pop("travel_note")
    out["cities"][0].update(days_suggested=1, country="Ireland")
    return out


def test_the_composer_is_told_both_rules():
    composer = load_prompts("v20").trip_composer
    for rule in ('is "set in" a place, in any text', 'Never write "trip" or "trips" in any text',
                 'never a command to the reader (not "Follow…", "Start in…"'):
        assert rule in composer
        assert rule not in load_prompts("v19").trip_composer
    assert "book set on" not in composer and "books set on" not in composer, "the prompt keeps its own rule"
    assert 'the story is "set in" a place' in load_prompts("v20").region_analyzer


# --- a text that the rewrite cannot change (Codex on ai#401) -----------------------------------------


@pytest.mark.parametrize("scene", ["The scenes set in Zurich were filmed here.", "The iconic chase was filmed here.", "A trip%20to the bank."])
async def test_the_filming_scene_never_pays_for_a_rewrite(scene):
    """The rewrite keeps ``filming_scene`` as it is, so a word in it was refused three times."""
    generate, calls = _gen(GOOD_ANSWER)
    journey = _composed("reason", "Bourne opens his safe deposit box.")
    journey["cities"][0]["stops"][0]["filming_scene"] = scene
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), journey, "The Bourne Identity", "Doug Liman", "film", "job-1234")
    assert out is journey and calls == []


async def test_a_bad_reason_beside_such_a_scene_is_rewritten_once():
    generate, calls = _fix(GOOD)
    journey = _composed("reason", "The towering bank.")
    journey["cities"][0]["stops"][0]["filming_scene"] = "The scenes set in Zurich were filmed here."
    out = await WorkflowExecutor._clean_journey_text(_executor(generate), journey, "The Bourne Identity", "Doug Liman", "film", "job-1234")
    stop = out["cities"][0]["stops"][0]
    assert len(calls) == 1 and stop["reason"] == GOOD["reason"]
    assert stop["filming_scene"] == "The scenes set in Zurich were filmed here."


def test_every_text_the_rewrite_can_change_is_checked_and_no_other():
    """What ``merge`` writes back and what ``check`` reads stay the same list."""
    answer = {"headline": "H", "summary_text": "S", "cities": [{"name": "Glenfinnan", "overview": "O", "stops": [
        {"name": "Glenfinnan Viaduct", "reason": "R", "book_hook": "B", "notes": "N", "filming_scene": "F"}]}]}
    old = _composed("reason", "x")
    old["cities"][0]["stops"][0].update(book_hook="b", notes="n", filming_scene="f")
    old["world_name"] = "w"
    new, _note = merge(old, answer)
    assert sorted(_checked_texts(new)) == ["B", "H", "N", "O", "R", "S"]

"""Only the bad sentences of a fresh journey are written again (ai-private#190, #161)."""

import copy
import json

import pytest

from agents.prompts import load_prompts
from agents.work_prompts import for_kind
from core.executor import WorkflowExecutor
from core.journey_rewrite import _MIRROR, _STOCK, refused_words, rewrite_prompt_text, sentence_spans
from core.journey_sentences import (
    _without_real, bad_sentences, build_fix_prompt, changed_texts, clean_text, drop_real, edit_text, fix_sentences, prepare,
    replay,
)
from tests.unit.test_compose_cache import AUTHOR, ENVELOPE, TITLE, _compose, _discover, _executor, _prime_discovery, _script_model


def is_fix(prompt):
    return "The sentences to fix:\n" in prompt


def sent(prompt):
    """The sentences that a fix request asks for."""
    return json.loads(prompt.split("The sentences to fix:\n", 1)[1])["sentences"]


def edit_answer(prompt, texts=None):
    """The whole journey of an edit request, with some texts replaced."""
    body = prompt[prompt.index("same number of towns and stops:\n") + len("same number of towns and stops:\n"):]
    body = json.JSONDecoder().raw_decode(body)[0]
    out = json.dumps(body, ensure_ascii=False)
    for old, new in (texts or {}).items():
        out = out.replace(old, new)
    return out


GOOD_FIRST = "Harry walks to St. James's Park at dawn."
JOURNEY = {
    "headline": "Follow Harry to the glen",
    "summary_text": "Harry rides north in 1991. He finds the glen.",
    "cities": [{"name": "Glenfinnan", "days_suggested": 1, "overview": "Harry's train crosses the glen.", "stops": [
        {"name": "Viaduct", "reason": f"{GOOD_FIRST} The bridge reflects his fear. He waits there.",
         "book_hook": "Where the train stops.", "notes": "Stand on the north side.", "highlights": ["St. James's Park"]},
        {"name": "Loch", "reason": "Harry swims in this iconic loch.", "book_hook": None, "notes": None},
    ]}],
}


def journey():
    return copy.deepcopy(JOURNEY)


def model(*rounds):
    """Answers an edit with the same texts. Each round maps a refused sentence to its answer."""
    calls, edits = [], []

    async def generate(prompt):
        answers = rounds[min(len(calls), len(rounds) - 1)]
        if not is_fix(prompt):
            edits.append(prompt)
            return edit_answer(prompt)
        calls.append(prompt)
        if isinstance(answers, (str, Exception)):
            if isinstance(answers, Exception):
                raise answers
            return answers
        return json.dumps({"sentences": [{"id": s["id"], "sentence": answers[s["sentence"]]} for s in sent(prompt)
                                         if s["sentence"] in answers]})

    return generate, calls


async def fix(generate, it=None, **kw):
    return await fix_sentences(it or journey(), title="Harry Potter", creator="J. K. Rowling", kind="book", generate=generate, **kw)


FIXED = {"The bridge reflects his fear.": "Harry is afraid to cross the bridge.",
         "Harry swims in this iconic loch.": "Harry swims in this loch."}


# --- the word list -----------------------------------------------------------------------------


def _writers():
    yield "composer", load_prompts().trip_composer
    yield "composer for a film", for_kind("film").trip_composer
    yield "near me", load_prompts().local_atmosphere_formatter
    yield "sentence fix", build_fix_prompt(journey(), bad_sentences(journey()), "t", "c", "book")


@pytest.mark.parametrize("name,text", list(_writers()), ids=lambda v: v if len(v) < 30 else "")
def test_every_refused_word_is_in_the_prompt(name, text):
    missing = [word for word in refused_words() if f'"{word}"' not in text]
    assert missing == [], f"{name} is not told about words that the check refuses"


def test_the_printed_word_is_one_that_its_pattern_refuses():
    import re

    for word, pattern in _STOCK + _MIRROR:
        assert re.fullmatch(pattern, word, re.IGNORECASE), word


def test_the_composer_has_no_example_that_the_check_refuses():
    for text in (load_prompts().trip_composer, for_kind("film").trip_composer):
        assert "The real painting" not in text and "are the real places where" not in text
        assert "is allowed ONLY for" not in text and "strongly embodies" not in text
    assert "The real painting" in load_prompts("v20").trip_composer


def test_only_the_two_journey_writers_changed_since_v20():
    from dataclasses import asdict

    old, new = asdict(load_prompts("v20")), asdict(load_prompts("v21"))
    assert sorted(k for k in new if new[k] != old[k]) == ["local_atmosphere_formatter", "trip_composer"]


# --- an empty "real" costs no model call ---------------------------------------------------------


@pytest.mark.parametrize("old,new", [
    ("The real mountain abbey that inspired the monastery.", "The mountain abbey that inspired the monastery."),
    ("The real-world model for the townhouse.", "The model for the townhouse."),
    ("This is the real-life model for the unnamed district.", "This is the model for the unnamed district."),
    ("Ana lives near a real abbey.", "Ana lives near an abbey."),
    ("Real places from the book.", "Places from the book."),
])
def test_an_empty_real_goes(old, new):
    assert _without_real(old) == new


@pytest.mark.parametrize("text", [
    "He finds the real murderer in the church.", "The real estate office is closed.", "Real estate offices line the road.",
    "The film used a studio, not the real house.", "A copy stands in for the real painting.", "The real name of the village is Kirk.",
])
def test_a_real_that_means_something_stays(text):
    assert _without_real(text) == text


def test_drop_real_leaves_the_draft_and_a_title_with_the_word_alone():
    it = journey()
    assert drop_real(it) is it
    it["cities"][0]["stops"][1]["reason"] = "The real loch house."
    out = drop_real(it)
    assert out["cities"][0]["stops"][1]["reason"] == "The loch house." and "real" in it["cities"][0]["stops"][1]["reason"]
    assert drop_real(it, "The Real Loch House") is it


# --- the fix ------------------------------------------------------------------------------------


def test_sentences_are_not_cut_at_an_abbreviation():
    text = "J. K. Rowling met Mr. Dursley. He left."
    assert [text[s:e] for s, e in sentence_spans(text)] == ["J. K. Rowling met Mr. Dursley.", "He left."]


async def test_only_the_bad_sentences_are_sent_and_changed():
    generate, calls = model(FIXED)
    out, left = await fix(generate)
    assert left == [] and len(calls) == 1 and [s["sentence"] for s in sent(calls[0])] == list(FIXED)
    want = journey()
    want["cities"][0]["stops"][0]["reason"] = f"{GOOD_FIRST} Harry is afraid to cross the bridge. He waits there."
    want["cities"][0]["stops"][1]["reason"] = "Harry swims in this loch."
    assert out == want


async def test_three_set_in_sentences_are_fixed_in_one_call():
    """Codex on ai#402: only the first was found, and each other one cost a call."""
    it = journey()
    bad = [f"The {n} chapter is set in Zurich." for n in ("first", "second", "third", "last")]
    it["cities"][0]["overview"] = " ".join(bad)
    generate, calls = model({**FIXED, **{b: b.replace("is set", "happens") for b in bad}})
    out, left = await fix(generate, it)
    assert left == [] and len(calls) == 1 and "is set in" not in out["cities"][0]["overview"]


# --- the edit of the whole text comes first ---------------------------------------------------------

ASK = {"title": "Harry Potter", "creator": "J. K. Rowling", "kind": "book"}


def editor(*answers):
    """Edit requests get these answers in turn (a dict of new texts, or raw text); a fix gets FIXED."""
    kinds = []

    async def generate(prompt):
        if is_fix(prompt):
            kinds.append("fix")
            return json.dumps({"sentences": [{"id": s["id"], "sentence": FIXED.get(s["sentence"], "")} for s in sent(prompt)]})
        kinds.append("edit")
        answer = answers[min(kinds.count("edit"), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else edit_answer(prompt, answer)

    return generate, kinds


async def test_the_edit_of_the_other_texts_is_kept_when_a_word_is_left():
    generate, kinds = editor({"He finds the glen.": "Then he finds the glen.", "The bridge reflects his fear. ": "",
                              "Stand on the north side.": "Take the path on the north side."})
    out, left = await clean_text(journey(), generate=generate, **ASK)
    first, second = out["cities"][0]["stops"]
    assert left == [] and kinds == ["edit", "fix"]
    assert out["summary_text"].endswith("Then he finds the glen.") and first["notes"] == "Take the path on the north side."
    assert first["reason"] == f"{GOOD_FIRST} He waits there." and "St. James's Park" in first["highlights"]
    assert second["reason"] == "Harry swims in this loch."
    assert replay(journey(), json.loads(json.dumps(changed_texts(journey(), out))), "Harry Potter", "J. K. Rowling") == out


async def test_a_clean_edit_needs_no_second_call_and_a_removed_tip_is_saved_as_removed():
    generate, kinds = editor({"reflects his fear": "is high", "iconic ": "", "Stand on the north side.": ""})
    out, left = await clean_text(journey(), generate=generate, **ASK)
    assert left == [] and kinds == ["edit"] and out["cities"][0]["stops"][0]["notes"] is None
    saved = changed_texts(journey(), out)
    assert [["cities", 0, "stops", 0, "notes"], None] in saved
    assert replay(journey(), saved, "Harry Potter", "J. K. Rowling") == out


@pytest.mark.parametrize("bad", ["not json", '{"cities": []}', {"He finds the glen.": "He finds the glen in 1887."}])
async def test_an_edit_that_loses_a_town_or_adds_a_year_is_asked_again_and_then_left_out(bad):
    generate, kinds = editor(bad, {"He finds the glen.": "Then he finds the glen."})
    assert (await edit_text(journey(), generate=generate, **ASK))["summary_text"].endswith("Then he finds the glen.")
    generate, kinds = editor(bad)
    out, left = await clean_text(journey(), generate=generate, **ASK)
    assert left == [] and kinds == ["edit", "edit", "fix"] and out["summary_text"] == JOURNEY["summary_text"]


async def test_a_failed_fix_call_keeps_the_edit():
    async def generate(prompt):
        if is_fix(prompt):
            raise RuntimeError("503")
        return edit_answer(prompt, {"He finds the glen.": "Then he finds the glen."})

    out, left = await clean_text(journey(), generate=generate, **ASK)
    assert out["summary_text"].endswith("Then he finds the glen.") and len(left) == 2
    with pytest.raises(RuntimeError):
        await clean_text(journey(), generate=editor(RuntimeError("503"))[0], **ASK)


def test_the_composer_still_asks_for_a_tip():
    """v21 as first written allowed no tip: 2 of 271 stops had one (paid run, 2026-12-26)."""
    composer = load_prompts().trip_composer
    assert "notes: Practical tip (opening hours, how to get there, what to look for)\n" in composer
    assert "Null when you have none" not in composer


async def test_a_good_sentence_is_kept_when_another_is_refused():
    """13 of 158 rewrites failed as a whole on 2026-12-26."""
    generate, calls = model({**FIXED, "Harry swims in this iconic loch.": "Harry swims in this majestic loch."})
    out, left = await fix(generate)
    assert "afraid to cross" in out["cities"][0]["stops"][0]["reason"]
    assert out["cities"][0]["stops"][1]["reason"] == JOURNEY["cities"][0]["stops"][1]["reason"]
    assert len(calls) == 3 and len(left) == 1 and "iconic" in left[0]
    again = sent(calls[1])
    assert len(again) == 1 and "majestic" in again[0]["refused_answer"], "only the refused one, and why"


async def test_two_bad_sentences_of_one_text_are_both_replaced():
    it = journey()
    it["summary_text"] = "Harry sees the eerie glen. He rests. The loch mirrors his mood."
    generate, _ = model({**FIXED, "Harry sees the eerie glen.": "Harry sees the dark glen at night.", "The loch mirrors his mood.": "He is sad."})
    out, left = await fix(generate, it)
    assert left == [] and out["summary_text"] == "Harry sees the dark glen at night. He rests. He is sad."


@pytest.mark.parametrize("answer", ["", None, "Harry swims here in 1887.", "Harry swims. " * 20])
async def test_an_answer_with_nothing_a_new_year_or_too_much_is_refused(answer):
    generate, _ = model({**FIXED, "Harry swims in this iconic loch.": answer})
    out, left = await fix(generate)
    assert len(left) == 1 and "iconic" in out["cities"][0]["stops"][1]["reason"]


@pytest.mark.parametrize("bad", ["not json", "[]", '{"sentences": 3}', '{"sentences": ["x"]}'])
async def test_an_unusable_answer_is_asked_again(bad):
    generate, calls = model(bad, FIXED)
    _out, left = await fix(generate)
    assert left == [] and len(calls) == 2


async def test_a_failed_call_keeps_what_was_fixed_and_is_raised_when_nothing_was():
    generate, _ = model({"The bridge reflects his fear.": "Harry is afraid."}, RuntimeError("503"))
    out, left = await fix(generate)
    assert "Harry is afraid." in out["cities"][0]["stops"][0]["reason"] and len(left) == 1
    with pytest.raises(RuntimeError):
        await fix(model(RuntimeError("503"))[0])


def test_a_word_in_a_text_that_nothing_can_change_asks_for_nothing():
    it = {**journey(), "extra_note": "An iconic loch."}
    it["cities"][0]["stops"][0]["filming_scene"] = "The iconic chase."
    assert len(bad_sentences(it)) == 2


def test_the_near_me_rule_is_only_for_an_outing():
    todo = bad_sentences(journey())
    rule = rewrite_prompt_text("sentence_fix_v1")["near_me"].format(work="book")
    assert rule in build_fix_prompt(journey(), todo, "t", "c", "book", near_me=True)
    assert rule not in build_fix_prompt(journey(), todo, "t", "c", "book")


# --- the fixed text is saved (#161) ----------------------------------------------------------------


@pytest.mark.parametrize("saved", [None, 3, [], [["x"]], [[["cities", 9, "overview"], "x"]], [[["cities", 0, "name"], "x"]],
                                   [[["headline"], 4]], [[["headline"], None]], [[["headline"], "The iconic glen"]]])
def test_saved_texts_that_do_not_fit_are_ignored(saved):
    assert replay(journey(), saved, "Harry Potter", "J. K. Rowling") is None


async def test_the_saved_texts_give_the_same_journey():
    out, _ = await clean_text(journey(), generate=model(FIXED)[0], **ASK)
    saved = json.loads(json.dumps(changed_texts(journey(), out)))
    assert len(saved) == 2 and replay(journey(), saved, "Harry Potter", "J. K. Rowling") == out


def _bad_envelope(reason="The Count lives in this iconic hotel."):
    envelope = copy.deepcopy(ENVELOPE)
    envelope["itinerary"]["cities"][0]["stops"][0]["reason"] = reason
    return envelope


async def _read(executor):
    from core.events import ItineraryReady

    events = await _compose(executor, await _discover(executor))
    return next(e for e in events if isinstance(e, ItineraryReady)).itinerary


async def test_two_readers_of_a_saved_journey_pay_for_one_fix(monkeypatch):
    composed = _script_model(monkeypatch, _bad_envelope())
    executor = _executor(journey_text_check=True)
    generate, calls = model({"The Count lives in this iconic hotel.": "The Count lives in this hotel."})
    executor._journey_text_generate = generate
    await _prime_discovery(executor)
    first, second = await _read(executor), await _read(executor)
    assert len(composed) == 1 and len(calls) == 1
    assert first == second and first["cities"][0]["stops"][0]["reason"] == "The Count lives in this hotel."


async def test_a_refused_fix_is_not_saved_and_a_broken_cache_costs_only_the_saving(monkeypatch):
    _script_model(monkeypatch, _bad_envelope())
    executor = _executor(journey_text_check=True)
    generate, calls = model({"The Count lives in this iconic hotel.": "The rugged hotel."})
    executor._journey_text_generate = generate
    await _prime_discovery(executor)
    await _read(executor)
    await _read(executor)
    assert len(calls) == 6

    class Broken:
        async def get(self, key):
            raise OSError("disk")

        set = get

    executor._compose_cache = Broken()
    executor._journey_text_generate, calls = model({"The Count lives in this iconic hotel.": "The Count lives here."})
    assert (await _read(executor))["cities"][0]["stops"][0]["reason"] == "The Count lives here."


async def test_a_draft_whose_only_fault_is_an_empty_real_costs_nothing(monkeypatch):
    _script_model(monkeypatch, _bad_envelope("The real hotel where the Count lives."))
    executor = _executor(journey_text_check=True)
    executor._journey_text_generate, calls = model({})
    await _prime_discovery(executor)
    assert (await _read(executor))["cities"][0]["stops"][0]["reason"] == "The hotel where the Count lives."
    assert calls == []


def test_the_key_moves_with_the_draft_the_rules_and_the_model(monkeypatch):
    executor = _executor(journey_text_check=True)
    it = prepare(journey())
    key = lambda it=it, near=False: WorkflowExecutor._text_fix_key(executor, it, bad_sentences(it), TITLE, AUTHOR, "book", near)  # noqa: E731
    other = journey()
    other["cities"][0]["stops"][1]["reason"] = "Harry sees the iconic loch."
    base = key()
    assert base == key() and len({base, key(other), key(near=True)}) == 3
    monkeypatch.setattr("core.journey_sentences.refused_words", lambda: ("new",))
    assert key() != base
    executor._cache_enabled = False
    assert key() is None

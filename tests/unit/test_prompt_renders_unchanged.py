"""Moving the fixed prompt text out of the code changed no byte a model sees (2026-12-13).

``fixtures/prompt_renders_origin_main.json`` holds the SHA-256 of every prompt
text that origin/main (532041e) rendered for the inputs in
``prompt_render_cases.py``: every agent instruction of v2-v14 for books, films
and series, the instructions the agent factories build, every flow's user
message, the Wikidata note, the journey-rewrite prompt and its retry line, and
every judge prompt. The texts that were inline in origin/main (three user
messages, the rewrite retry line, the judge's answer-format lines) were
captured from verbatim copies of that code. v13's own agent instructions and the
three factory texts it changed (``factory/*/book_recommendation_formatter``) were
captured from origin/main at e66a48f, where v13 was current. What v14 changed or
added (place-to-book, its story researchers and their search phrases) was
captured from origin/main at 747794e, where v14 was current.

This tree must render each of them identically at v15 (``RENDER_VERSION``),
whichever version is current: the cases pin v15 explicitly, so a later version
bump does not touch them. If a test here fails, v15's text changed: that needs a
new prompt version and a changelog entry, not a new fixture. Which version is
current is asserted in ``test_place_key.py``, the test a version bump updates.
"""

import json
from pathlib import Path

import pytest

from tests.unit.prompt_render_cases import render_all, sha

FIXTURE = Path(__file__).parent / "fixtures" / "prompt_renders_origin_main.json"


@pytest.fixture(scope="module")
def renders():
    return render_all()


def test_every_captured_prompt_is_still_rendered(renders):
    expected = json.loads(FIXTURE.read_text())
    assert sorted(renders) == sorted(expected)


def test_every_prompt_renders_byte_identical_to_origin_main(renders):
    expected = json.loads(FIXTURE.read_text())
    changed = sorted(name for name, text in renders.items() if sha(text) != expected.get(name))
    assert changed == []


def test_v15_renders_exactly_what_v14_did():
    """v15's agent prompts equal v14's for books, films and series."""
    import dataclasses

    from agents.prompts import load_prompts
    from agents.work_prompts import for_kind

    assert dataclasses.asdict(load_prompts("v15")) == dataclasses.asdict(load_prompts("v14"))
    for kind in ("film", "series"):
        assert dataclasses.asdict(for_kind(kind, "v15")) == dataclasses.asdict(for_kind(kind, "v14"))


def test_no_fixed_text_left_in_the_moved_places():
    """The sentences that moved are read from the files, not written in the code."""
    root = Path(__file__).resolve().parents[2]
    moved = {
        "agents/prompts.py": ["BOOK IDENTITY (explicit", "## WRITE FOR HUMAN UNDERSTANDING", "## WRITE FOR THE READER"],
        "agents/book_context_agent.py": ["Search queries to use", "BOOK: Read the book title"],
        "agents/wikidata_nodes.py": ["WIKIDATA RECORDS for", "No research"],
        "agents/place_to_book_agent.py": ["novels set in {place}", "books about {place}"],
        "core/prompts.py": ["Discover travel locations", "Researched places from web search", "Build an atmospheric"],
        "core/flows/expansion.py": ["Expand the itinerary for"],
        "core/flows/book_recommendations.py": ["Recommend 5 books for a reader"],
        "core/place_to_book.py": ["What should I read before travelling"],
        "core/guardrails/tone_guardrail.py": ["## READER-SAFETY GUARDRAIL"],
        "core/journey_rewrite.py": ["You rewrite the reader-facing text", "Your previous answer was refused"],
        "evaluation/tools/llm_scorer.py": ["Score 1-5 where", "Respond with ONLY a valid JSON"],
        "evaluation/tools/run_book_recommendation_eval.py": ["For EACH recommendation"],
        "evaluation/tools/place_recall_scorers.py": ["Label each travel stop", "Below are REFERENCE places"],
    }
    left = [(path, s) for path, needles in moved.items() for s in needles if s in (root / path).read_text()]
    assert left == []

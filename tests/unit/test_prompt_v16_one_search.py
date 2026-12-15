"""v16: the book-context, city and author researchers search once (ADR #51)."""

import dataclasses
import json
from pathlib import Path

import pytest

from agents.book_context_agent import create_book_context_agents
from agents.prompts import load_prompts
from agents.work_prompts import for_kind

ONE_SEARCH_AGENTS = {"book_context_researcher", "city_researcher", "author_researcher"}
CHANGED_BLOCKS = {"book_context_search_hint", "book_context_search_hint_from_history"}


def _file(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))


def _changed(old: dict, new: dict) -> set:
    assert old.keys() == new.keys()
    return {name for name in old if old[name] != new[name]}


def test_v16_is_v15_plus_the_three_researchers_only():
    v15, v16 = _file("v15"), _file("v16")
    assert _changed(v15["agents"], v16["agents"]) == ONE_SEARCH_AGENTS
    assert _changed(v15["blocks"], v16["blocks"]) == CHANGED_BLOCKS
    assert v15["messages"] == v16["messages"]


@pytest.mark.parametrize("name", sorted(ONE_SEARCH_AGENTS))
def test_each_researcher_must_search_and_only_once(name):
    text = getattr(load_prompts("v16"), name)
    assert "call google_search with ONE query before you write anything" in text
    assert "Never answer from memory alone" in text
    assert "Search a second time only if the first search returned nothing" in text
    assert "Search queries to" not in text


def test_the_landmark_researcher_keeps_its_several_searches():
    assert "Run SEVERAL searches, not one" in load_prompts("v16").landmark_researcher


def test_an_invented_world_still_redirects_to_real_cities():
    text = load_prompts("v16").city_researcher
    assert "not on Earth" in text and "do NOT return empty-handed" in text


def test_the_book_context_agent_gets_one_query():
    researcher, _ = create_book_context_agents("m", lambda: None, book_title="Dracula", author="Bram Stoker")
    assert '"Dracula Bram Stoker setting time period main characters themes"' in researcher.instruction
    assert researcher.instruction.count("Use this one query") == 1


@pytest.mark.parametrize("kind", ["film", "series"])
def test_films_and_series_are_unchanged(kind):
    assert dataclasses.asdict(for_kind(kind, "v16")) == dataclasses.asdict(for_kind(kind, "v15"))

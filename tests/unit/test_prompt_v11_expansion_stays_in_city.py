"""Prompt v11 (storyland-ai-private#103): expansions stay in the parent city.

On prod on 2026-12-03 the "More literary landmarks" chip for an Aracataca trip
added places in Bogotá and the town of Ciénaga. v11 asks the expansion agents
for places in the parent city or within about 30 km, and to leave out a place
in another city even when it fits the request. The code backstop is
core/extraction.py's drop_off_trip_expansion_places.
"""

import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts
from agents.work_prompts import for_kind

AGENTS = ("expansion_researcher", "expansion_formatter")


def _agents(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))["agents"]


def test_v11_rules_are_still_current():
    # v12 (2026-12-09) adds the clarity block on top; v11's expansion rules carry over.
    # v13 changes only the book-recommendation formatter, v14 only place-to-book; v15
    # moves fixed text out of the code and changes no rendered prompt.
    assert CURRENT_PROMPT_VERSION in ("v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21")


def test_v11_is_v10_plus_the_two_expansion_agents_only():
    v10, v11 = _agents("v10"), _agents("v11")
    assert v10.keys() == v11.keys()
    changed = sorted(a for a in v10 if v10[a] != v11[a])
    assert changed == sorted(AGENTS), "v11 must not quietly re-tune any other agent"


def test_both_expansion_agents_keep_places_in_the_parent_city():
    prompts = load_prompts("v11")
    for name in AGENTS:
        text = getattr(prompts, name)
        assert "{parent_city} or within" in text, name
        assert "about 30 km" in text, name
        assert "another city or town" in text, name


def test_the_researcher_no_longer_says_in_or_near():
    assert "in or near {parent_city}" not in load_prompts("v11").expansion_researcher
    assert "in or near {parent_city}" in load_prompts("v10").expansion_researcher


def test_the_templates_still_format():
    prompts = load_prompts("v11")
    prompts.expansion_researcher.format(
        book_title="B", author="A", parent_city="Aracataca", action_prompt="x", existing_places="-"
    )
    prompts.expansion_formatter.format(parent_city="Aracataca", action_prompt="x")


def test_films_and_series_get_the_same_rule():
    for kind in ("film", "series"):
        assert "about 30 km" in for_kind(kind).expansion_researcher, kind

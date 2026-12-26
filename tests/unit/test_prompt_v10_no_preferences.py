"""Prompt v10 (written as v8 in ai PR #343): no reader preferences, no brochure phrases (Olga, 2026-12-08).

Journeys kept saying "moderate pace" and "moderate budget": the composer was
told to fall back to those defaults and to mention one preference in the
summary. v10 removes every preference instruction from the two itinerary
writers and bans stock travel-brochure phrases.
"""

import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts, preferences_block

WRITERS = ("trip_composer", "local_atmosphere_formatter")


def test_v10_is_current_or_later():
    # v11 (ai-private#103) changes only the expansion agents and v12 (2026-12-09)
    # adds the clarity block on top; v13 changes only the book-recommendation
    # formatter, v14 only place-to-book, and v15 moves fixed text. v10's writer rules stand.
    assert CURRENT_PROMPT_VERSION in ("v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21")


def test_v10_is_v9_plus_the_two_itinerary_writers_only():
    v9 = json.loads(Path("agents/prompts/v9.json").read_text(encoding="utf-8"))
    v10 = json.loads(Path("agents/prompts/v10.json").read_text(encoding="utf-8"))
    assert v9["agents"].keys() == v10["agents"].keys()
    changed = sorted(a for a in v9["agents"] if v9["agents"][a] != v10["agents"][a])
    assert changed == sorted(WRITERS), "v10 must not quietly re-tune any other agent"


def test_writers_no_longer_read_or_echo_preferences():
    prompts = load_prompts("v10")
    for name in WRITERS:
        text = getattr(prompts, name)
        for gone in (
            "preferred_pace",
            "reader_profile",
            "Defaults: moderate budget",
            "use defaults: moderate budget",
            "mention one preference",
            "Mention one preference",
            "budget level",
            "pace mapping",
            "prefers_museums",
        ):
            assert gone not in text, (name, gone)


def test_writers_ban_brochure_phrases():
    prompts = load_prompts("v10")
    for name in WRITERS:
        text = getattr(prompts, name)
        for phrase in ("breathtaking", "nestled", "vibrant hub", "Experience the", '"moderate pace"', '"moderate budget"'):
            assert phrase in text, (name, phrase)


def test_v10_still_asks_for_every_highlight_field():
    composer = load_prompts("v10").trip_composer
    for field in ("headline", "summary_highlights", "overview_highlights", "book_hook", "highlights"):
        assert field in composer, field


def test_local_formatter_template_still_formats():
    load_prompts("v10").local_atmosphere_formatter.format(location_label="Salem, MA", radius_km=60)


def test_preferences_block_is_always_empty():
    assert preferences_block({"budget": "luxury", "preferred_pace": "relaxed"}) == ""
    assert preferences_block(None) == ""

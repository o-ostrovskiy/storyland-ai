"""Prompt v8: no reader preferences, no brochure phrases (Olga, 2026-12-08).

Journeys kept saying "moderate pace" and "moderate budget": the composer was
told to fall back to those defaults and to mention one preference in the
summary. v8 removes every preference instruction from the two itinerary
writers and bans stock travel-brochure phrases.
"""

import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts, preferences_block

WRITERS = ("trip_composer", "local_atmosphere_formatter")


def test_v8_is_current():
    assert CURRENT_PROMPT_VERSION == "v8"


def test_v8_is_v7_plus_the_two_itinerary_writers_only():
    v7 = json.loads(Path("agents/prompts/v7.json").read_text(encoding="utf-8"))
    v8 = json.loads(Path("agents/prompts/v8.json").read_text(encoding="utf-8"))
    assert v7["agents"].keys() == v8["agents"].keys()
    changed = sorted(a for a in v7["agents"] if v7["agents"][a] != v8["agents"][a])
    assert changed == sorted(WRITERS), "v8 must not quietly re-tune any other agent"


def test_writers_no_longer_read_or_echo_preferences():
    prompts = load_prompts("v8")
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
    prompts = load_prompts("v8")
    for name in WRITERS:
        text = getattr(prompts, name)
        for phrase in ("breathtaking", "nestled", "vibrant hub", "Experience the", '"moderate pace"', '"moderate budget"'):
            assert phrase in text, (name, phrase)


def test_v8_still_asks_for_every_highlight_field():
    composer = load_prompts("v8").trip_composer
    for field in ("headline", "summary_highlights", "overview_highlights", "book_hook", "highlights"):
        assert field in composer, field


def test_local_formatter_template_still_formats():
    load_prompts("v8").local_atmosphere_formatter.format(location_label="Salem, MA", radius_km=60)


def test_preferences_block_is_always_empty():
    assert preferences_block({"budget": "luxury", "preferred_pace": "relaxed"}) == ""
    assert preferences_block(None) == ""

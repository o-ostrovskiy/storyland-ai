"""Prompt v8: scene-level place discovery (storyland-ai-private#107, 2026-12-07).

Google AI Mode listed 8-11 scene-backed places for well-known novels where we
listed 4-5, some of them mood-only filler. The cause was the landmark prompt:
"find at least 3-5 landmarks across the cities" plus an open door for
"atmospheric locations". v8 changes only the two landmark agents.
"""

import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts
from models.discovery import LandmarkDiscovery, LandmarkInfo


def _agents(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))["agents"]


def _current_block(instruction: str) -> str:
    """An older version's instruction with the current version's clarity block (v11)."""
    from agents.prompts import READER_CLARITY_RULES, clarity_block

    return instruction.replace(READER_CLARITY_RULES, clarity_block())


def test_v8_landmark_agents_are_still_current():
    # v9 (ai-private#108) and v10 (ai#343) changed only the itinerary writers, so
    # the current landmark agents are v8's (pinned in test_prompt_v9_composer_keeps_book_places).
    # v12 (2026-12-09) swaps only the appended clarity block on the formatter.
    # v16 (2026-12-15) replaces only the researcher's search rules: the task before
    # them and everything from the labels on are still v8's.
    assert CURRENT_PROMPT_VERSION in ("v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16")
    now, v8 = load_prompts().landmark_researcher, load_prompts("v8").landmark_researcher
    assert now.split("Based on the book")[0] == v8.split("Based on the book")[0]
    assert now.split("LABEL each place:")[1] == v8.split("LABEL each place:")[1]
    assert load_prompts().landmark_formatter == _current_block(load_prompts("v8").landmark_formatter)


def test_v8_is_v7_plus_the_landmark_agents_only():
    v7, v8 = _agents("v7"), _agents("v8")
    assert v7.keys() == v8.keys()
    changed = sorted(a for a in v7 if v7[a] != v8[a])
    assert changed == ["landmark_formatter", "landmark_researcher"], (
        "v8 must not quietly re-tune any other agent (the composer is card #108)"
    )


def test_v8_researcher_drops_the_3_to_5_goal_and_asks_for_every_place():
    researcher = load_prompts("v8").landmark_researcher
    assert "3-5" not in researcher
    assert "EVERY real place" in researcher
    assert "not a number" in researcher
    # Several searches, including the original language and walking tours.
    assert "SEVERAL searches" in researcher
    assert "ORIGINAL LANGUAGE" in researcher
    assert "walking tour" in researcher
    assert "real places in" in researcher
    # Each place carries an address and its scene or character.
    assert "Street address" in researcher
    assert "specific scene or character" in researcher


def test_v8_researcher_keeps_in_book_and_model_labels():
    researcher = load_prompts("v8").landmark_researcher
    for label in ("IN_BOOK", "MODEL", "MOOD_ONLY", "SCENIC_STOP", "ROUTE_POINT"):
        assert label in researcher, label
    formatter = load_prompts("v8").landmark_formatter
    for label in ('"in_book"', '"model"', '"mood_only"', '"scenic_stop"', '"route_point"'):
        assert label in formatter, label


def test_v8_mood_only_places_are_gated_and_rank_last():
    researcher = load_prompts("v8").landmark_researcher
    assert "fewer than 3 IN_BOOK or MODEL places" in researcher
    assert "Never list a mood-only place for a city that already has 3 or more" in researcher
    # The v7 escape hatch that produced filler stops is gone.
    assert "suggest general atmospheric locations" not in researcher
    formatter = load_prompts("v8").landmark_formatter
    assert '"mood_only" places last' in formatter


def test_v8_formatter_has_no_cap_and_fills_the_address():
    formatter = load_prompts("v8").landmark_formatter
    assert "no maximum number of landmarks" in formatter
    assert "1-2 landmarks" not in formatter
    assert "address:" in formatter
    assert "Never guess an address" in formatter


def test_v8_landmark_prompts_carry_no_format_braces():
    # Not str.format templates; a stray brace would break a future template use.
    v8 = _agents("v8")
    for agent in ("landmark_researcher", "landmark_formatter"):
        assert "{" not in v8[agent] and "}" not in v8[agent], agent


def test_landmark_info_address_is_optional_so_v7_payloads_still_load():
    old = LandmarkDiscovery.model_validate(
        {"landmarks": [{"name": "Els Quatre Gats", "city": "Barcelona",
                        "connection": "Where Daniel meets Fermín.",
                        "landmark_type": "mentioned in book"}]}
    )
    assert old.landmarks[0].address is None
    new = LandmarkInfo(
        name="Casa Roviralta (the Aldaya mansion)",
        city="Barcelona",
        address="Avinguda del Tibidabo 31",
        connection="The model for the Aldaya mansion, where Julián meets Penélope.",
        landmark_type="model",
    )
    assert new.address == "Avinguda del Tibidabo 31"


def test_films_and_series_keep_the_v7_landmark_formatter():
    """Eng Lead on ai#337: the screen overlay replaces the landmark researcher, so
    the v8 book formatter (in_book/model labels, mood_only last) must not reach a
    film or series. The overlay pins v7's formatter for screen kinds."""
    from agents import work_prompts

    work_prompts._cache.clear()
    try:
        assert work_prompts.for_kind("book").landmark_formatter == _current_block(load_prompts("v8").landmark_formatter)
        for kind in ("film", "series"):
            formatter = work_prompts.for_kind(kind).landmark_formatter
            assert formatter == _current_block(load_prompts("v7").landmark_formatter), kind
            assert '"mood_only"' not in formatter, kind
    finally:
        work_prompts._cache.clear()


def test_v8_researcher_names_no_target_count():
    # Eng Lead on ai#337: "aim for completeness, not a number" with no range after it.
    researcher = load_prompts("v8").landmark_researcher
    assert "8-15" not in researcher
    assert "Aim for completeness, not a number." in researcher

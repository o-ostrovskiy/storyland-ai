"""Prompt v12 (written as v11, renumbered after ai#346 took v11): one shared clarity block for every reader-facing writer (Olga, 2026-12-09).

Two problems on 2026-12-09: a journey headline read "Trace the lavish world of
Jay Gatsby from Manhattan to the Gold Coast estates." (hard, brochure words),
and a summary showed literal ``**F. Scott Fitzgerald**`` stars on the page.
v12 = v11 + JOURNEY_CLARITY_BLOCK (defined once in agents/prompts.py, appended
at load time) + a no-markdown line in trip_composer's reading highlights.
"""

import json
from pathlib import Path

from agents.prompts import (
    CURRENT_PROMPT_VERSION,
    JOURNEY_CLARITY_BLOCK,
    READER_CLARITY_RULES,
    clarity_block,
    clarity_writers,
    load_prompts,
)
from agents.work_prompts import for_kind
from core.reading_highlights import (
    apply_reading_highlights,
    strip_itinerary_markdown,
    strip_markdown_emphasis,
)


def test_current_is_v21_which_keeps_the_v12_block():
    # v15 renders exactly what v14 does (test_prompt_renders_unchanged.py); v16
    # changes only landmark_researcher, which is not a writer. v19 changes only
    # the near-me location lines (test_location_label_is_data.py); the block is
    # added in code, so the local_atmosphere_formatter keeps it. v20 and v21 leave the block alone.
    assert CURRENT_PROMPT_VERSION == "v21"


def test_v12_json_is_v11_plus_the_composer_lines_only():
    v11 = json.loads(Path("agents/prompts/v11.json").read_text(encoding="utf-8"))["agents"]
    v12 = json.loads(Path("agents/prompts/v12.json").read_text(encoding="utf-8"))["agents"]
    assert v11.keys() == v12.keys()
    assert [a for a in v11 if v11[a] != v12[a]] == ["trip_composer"]
    assert "Never mark bold yourself" in v12["trip_composer"]
    assert "never with Trace" in v12["trip_composer"]
    assert "**" in v12["trip_composer"]  # it names the stars it forbids


def test_block_carries_her_rules_and_no_braces():
    text = JOURNEY_CLARITY_BLOCK
    for rule in (
        "Plain text only. No markdown",
        "main point first",
        "short, familiar words",
        '"follow" or "see", not "trace"',
        '"lavish"',
        '"leverage"',
        "No stock travel phrases",
        "noun stacks",
        "strained personification",
        "Add nothing",
        "American spelling",
    ):
        assert rule in text, rule
    # Several instructions are str.format templates: a brace would break them.
    assert "{" not in text and "}" not in text


def test_every_writer_carries_the_block_exactly_once():
    prompts = load_prompts()
    writers = clarity_writers()
    for name in (
        "trip_composer",
        "local_atmosphere_formatter",
        "expansion_formatter",
        "book_recommendation_formatter",
        "place_to_book_formatter",
        "city_formatter",
        "landmark_formatter",
        "region_analyzer",
    ):
        assert name in writers, name
        instruction = getattr(prompts, name)
        assert instruction.count(JOURNEY_CLARITY_BLOCK) == 1, name
        assert READER_CLARITY_RULES not in instruction, name


def test_researchers_do_not_carry_the_block():
    prompts = load_prompts()
    for name in ("city_researcher", "landmark_researcher", "place_to_book_researcher"):
        assert JOURNEY_CLARITY_BLOCK not in getattr(prompts, name), name


def test_older_versions_keep_their_old_block():
    assert clarity_block("v11") == READER_CLARITY_RULES
    assert clarity_block("v12") == JOURNEY_CLARITY_BLOCK
    v11 = load_prompts("v11")
    assert JOURNEY_CLARITY_BLOCK not in v11.trip_composer
    assert "region_analyzer" not in clarity_writers("v11")


def test_film_and_series_writers_carry_the_block_too():
    for kind in ("film", "series"):
        prompts = for_kind(kind)
        for name in ("trip_composer", "landmark_formatter", "region_analyzer"):
            assert getattr(prompts, name).count(JOURNEY_CLARITY_BLOCK) == 1, (kind, name)


def test_template_agents_still_format():
    prompts = load_prompts()
    prompts.place_to_book_formatter.format(place="West Egg")
    prompts.local_atmosphere_formatter.format(location_label="Great Neck", radius_km=40)


# --- Server-side net: markdown the model writes anyway ----------------------


def test_strip_removes_bold_italic_and_a_cut_bold():
    raw = (
        "Experience the world of **F. Scott Fitzgerald**. Explore **Great Neck** "
        "and the narrative of **Jay Gatsby*"
    )
    assert strip_markdown_emphasis(raw) == (
        "Experience the world of F. Scott Fitzgerald. Explore Great Neck "
        "and the narrative of Jay Gatsby"
    )
    assert strip_markdown_emphasis("a *quiet* street and __Tom's__ car") == "a quiet street and Tom's car"


def test_strip_leaves_plain_text_and_non_strings_alone():
    assert strip_markdown_emphasis("Room 14 at the Plaza") == "Room 14 at the Plaza"
    assert strip_markdown_emphasis("snake_case_word") == "snake_case_word"
    assert strip_markdown_emphasis(None) is None


def test_highlights_match_the_stripped_text():
    itinerary = {
        "headline": "**Follow** Gatsby",
        "summary_text": "See the **Valley of Ashes** in Queens.",
        "summary_highlights": ["**Valley of Ashes**"],
        "cities": [
            {
                "overview": "Where **Daisy** lived.",
                "stops": [{"reason": "Nick sees the *green light*.", "book_hook": "**Gatsby**'s dock", "notes": "Open **daily**"}],
            }
        ],
    }
    out = apply_reading_highlights(itinerary, ["Gatsby"])
    assert out["headline"] == "Follow Gatsby"
    assert out["summary_text"] == "See the Valley of Ashes in Queens."
    assert out["summary_highlights"] == ["Valley of Ashes"]
    stop = out["cities"][0]["stops"][0]
    assert out["cities"][0]["overview"] == "Where Daisy lived."
    assert stop["reason"] == "Nick sees the green light."
    assert stop["book_hook"] == "Gatsby's dock"
    assert stop["notes"] == "Open daily"
    assert "*" not in json.dumps(out)


def test_strip_itinerary_ignores_non_dicts():
    assert strip_itinerary_markdown(None) is None
    assert strip_itinerary_markdown({"cities": [None, {"stops": [None]}]}) == {"cities": [None, {"stops": [None]}]}

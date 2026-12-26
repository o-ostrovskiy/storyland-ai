"""Prompt v16: the landmark researcher writes one line per place (2026-12-17).

The landmark research step is the longest in a book's discovery, and its time
is the time the research model needs to write its answer. v16 asks for the same
places and the same six facts about each, on one line, with no introduction or
summary. Measured on the 17-book place recall eval: evaluation/PROMPT_CHANGELOG.md.
"""

import dataclasses
import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts
from agents.work_prompts import for_kind

_FIELDS_START = "For EACH place give:"
_FORMAT_START = "OUTPUT FORMAT:"
_NEXT_SECTION = "MOOD-ONLY PLACES:"


def _agents(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))["agents"]


def test_v16_landmark_research_stayed_until_v19():
    # v17 changed place_to_book only (test_place_text_is_data.py); v18 is in test_prompt_v18_reasons.py, v19 in test_location_label_is_data.py.
    # v20 adds the FILMED_ONLY label and the author's years; the one-line format stays (below).
    assert CURRENT_PROMPT_VERSION in ("v16", "v17", "v18", "v19", "v20")
    assert _agents("v19")["landmark_researcher"] == _agents("v16")["landmark_researcher"]


def test_v16_is_v15_plus_the_landmark_researcher_only():
    v15, v16 = _agents("v15"), _agents("v16")
    assert set(v15) == set(v16)
    assert [name for name in v15 if v15[name] != v16[name]] == ["landmark_researcher"]
    for part in ("blocks", "messages"):
        old = json.loads(Path("agents/prompts/v15.json").read_text(encoding="utf-8"))[part]
        new = json.loads(Path("agents/prompts/v16.json").read_text(encoding="utf-8"))[part]
        assert old == new


def test_only_the_answer_format_changed():
    """What to search for, the labels and the mood-only rule are v15's, word for word."""
    old, new = load_prompts("v15").landmark_researcher, load_prompts("v16").landmark_researcher
    assert old[: old.index(_FIELDS_START)] == new[: new.index(_FORMAT_START)]
    assert old[old.index(_NEXT_SECTION):] == new[new.index(_NEXT_SECTION):]
    assert _FIELDS_START not in new


def test_one_line_per_place_keeps_every_fact_the_formatter_reads():
    new = load_prompts().landmark_researcher
    fmt = new[new.index(_FORMAT_START): new.index(_NEXT_SECTION)]
    assert "ONE line per place and nothing else" in fmt
    assert "no introduction, no summary and no closing notes" in fmt
    # name, address, city or region, label, scene, source: LandmarkInfo's inputs.
    for fact in ("exact name of the place", "street address", "neighbourhood or district",
                 "city (or the region, for a non-urban stop)", "label",
                 "the specific scene or character it belongs to", "which place in the book it models",
                 "the source that ties it to the book"):
        assert fact in fmt
    assert fmt.count(" | ") >= 5
    assert "is NOT a scene" in fmt


def test_films_and_series_keep_their_own_landmark_researcher():
    """The screen overlay replaces this agent, so v16 does not reach films."""
    for kind in ("film", "series"):
        assert for_kind(kind, "v16").landmark_researcher == for_kind(kind, "v15").landmark_researcher
        assert _FORMAT_START not in for_kind(kind, "v16").landmark_researcher
    book15, book16 = dataclasses.asdict(for_kind("book", "v15")), dataclasses.asdict(for_kind("book", "v16"))
    assert [k for k in book15 if book15[k] != book16[k]] == ["landmark_researcher"]

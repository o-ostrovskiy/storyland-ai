"""Every prompt we use is versioned (2026-12-13): agent text, rewrite text and judge text live in files."""

import json
from pathlib import Path

import pytest

from agents.prompts import (
    CURRENT_PROMPT_VERSION,
    JOURNEY_CLARITY_BLOCK,
    READER_CLARITY_RULES,
    SAME_TITLE_RULE,
    clarity_block,
    prompt_block,
    prompt_content_hash,
    prompt_text,
)
from evaluation.tools.judge_prompts import JUDGE_VERSIONS, JUDGES_DIR, judge_prompt_versions, load_judge

PROMPTS = Path("agents/prompts")


def test_the_current_version_carries_its_own_blocks_and_messages():
    data = json.loads((PROMPTS / f"{CURRENT_PROMPT_VERSION}.json").read_text(encoding="utf-8"))
    assert data["version"] == CURRENT_PROMPT_VERSION
    assert data["blocks"] and data["messages"]
    assert prompt_text() == {"blocks": data["blocks"], "messages": data["messages"]}
    assert SAME_TITLE_RULE == data["blocks"]["same_title_rule"]
    assert JOURNEY_CLARITY_BLOCK == data["blocks"]["clarity_block"]


def test_versions_before_v13_read_the_frozen_legacy_text():
    legacy = json.loads((PROMPTS / "legacy_shared.json").read_text(encoding="utf-8"))
    for n in range(2, 13):
        assert prompt_text(f"v{n}")["blocks"] == legacy["blocks"]
    assert clarity_block("v11") == READER_CLARITY_RULES == legacy["blocks"]["clarity_block_before_v12"]
    assert clarity_block("v12") == legacy["blocks"]["clarity_block"]


def test_the_tone_guardrail_is_the_versioned_text():
    from core.guardrails import READER_TONE_GUARDRAIL

    assert READER_TONE_GUARDRAIL == prompt_block("tone_guardrail")


def test_every_message_template_formats_without_stray_braces():
    import string

    for name, text in {**prompt_text()["blocks"], **prompt_text()["messages"]}.items():
        list(string.Formatter().parse(text))  # raises on a stray brace


def test_moving_the_text_moved_the_content_hash_once():
    # v13's agents equal v12's, but the file differs, so the cache version moves once.
    assert prompt_content_hash("v13") != prompt_content_hash("v12")


@pytest.mark.parametrize("name", sorted(JUDGE_VERSIONS))
def test_every_judge_has_a_versioned_file(name):
    version = JUDGE_VERSIONS[name]
    assert (JUDGES_DIR / f"{version}.json").exists()
    assert load_judge(version)["version"] == version


def test_runs_stamp_judge_version_and_hash():
    stamp = judge_prompt_versions(["itinerary_quality"])
    version, digest = stamp["itinerary_quality"].split("@")
    assert version == JUDGE_VERSIONS["itinerary_quality"] and len(digest) == 12


def test_the_book_recommendation_run_records_its_judge_version(tmp_path):
    from evaluation.tools import run_book_recommendation_eval as br

    cases = br.load_cases()[:1]
    outputs = {cases[0]["eval_id"]: {"recommendations": []}}
    path = tmp_path / "out.json"
    path.write_text(json.dumps(outputs))

    class Library:
        def search(self, *a, **k):
            return []

    def judge(prompt):
        return json.dumps({"verdicts": []})

    br.main(["--outputs", str(path), "--output-dir", str(tmp_path), "--max-cases", "1"], library=Library(), judge=judge)
    result = json.loads(next(tmp_path.glob("book_recommendation_2*.json")).read_text())
    assert result["judge_prompt_versions"]["book_recommendation_reasons"].startswith("book_recommendation_reasons_v1@")

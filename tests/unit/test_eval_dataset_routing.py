"""Unit tests for eval dataset routing.

Pins the fix for the auto-discovery trap: the scheduled-eval CI workflow
regenerates evaluation/langfuse_datasets.json from a glob of ALL
*.evalset.json files, and run_scheduled_eval's auto-discovery used to feed
every registered dataset through the itinerary workflow — place→book cases
would all skip (failing CI) and local-atmosphere/expansion cases would run
through the WRONG flow, producing plausible-but-bogus judge scores silently.
Routing is now explicit via each evalset's top-level ``flow`` field.
"""

import json
from pathlib import Path

import pytest

from evaluation.tools.langfuse_eval import LangfuseEvalPipeline
from evaluation.tools.run_scheduled_eval import (
    DEDICATED_RUNNERS,
    select_itinerary_datasets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _registry(entries):
    return {"datasets": entries}


def test_ci_shaped_registry_selects_only_itinerary_datasets():
    # The exact registry the CI sync step produces once all five evalsets
    # exist in evaluation/ — the trap's regression test.
    registry = _registry([
        {"dataset_name": "book_recommendation_v1", "flow": "book_recommendation"},
        {"dataset_name": "books_v1", "flow": "itinerary"},
        {"dataset_name": "expansion_v1", "flow": "expansion"},
        {"dataset_name": "local_atmosphere_v1", "flow": "local_atmosphere"},
        {"dataset_name": "place_to_book_v1", "flow": "place_to_book"},
        {"dataset_name": "storyland_eval", "flow": "itinerary"},
    ])
    selected, routed = select_itinerary_datasets(registry)
    assert selected == ["books_v1", "storyland_eval"]
    assert {r["dataset_name"] for r in routed} == {
        "book_recommendation_v1", "expansion_v1", "local_atmosphere_v1", "place_to_book_v1"
    }
    # Every routed flow names a dedicated runner for the log message.
    for r in routed:
        assert r["flow"] in DEDICATED_RUNNERS


def test_missing_flow_defaults_to_itinerary():
    # Registries written before the flow field existed contain only
    # itinerary datasets — they must keep working unchanged.
    selected, routed = select_itinerary_datasets(_registry([
        {"dataset_name": "books_v1"},
        {"dataset_name": "storyland_eval"},
    ]))
    assert selected == ["books_v1", "storyland_eval"]
    assert routed == []


def test_empty_registry_yields_empty_split():
    assert select_itinerary_datasets(_registry([])) == ([], [])
    assert select_itinerary_datasets({}) == ([], [])


def test_all_committed_evalsets_declare_expected_flows():
    """Every non-itinerary evalset in evaluation/ must carry its flow field —
    a new evalset without one silently lands in the scheduled itinerary run."""
    expected = {
        "place_to_book_v1": "place_to_book",
        "local_atmosphere_v1": "local_atmosphere",
        "expansion_v1": "expansion",
        "screen_v1": "screen",
        "screen_linked_v1": "screen",
        "place_recall_v1": "place_recall",
        "book_recommendation_v1": "book_recommendation",
        "journey_rewrite_v1": "journey_rewrite",
    }
    for path in (REPO_ROOT / "evaluation").glob("*.evalset.json"):
        evalset = json.loads(path.read_text())
        eval_set_id = evalset.get("eval_set_id")
        if eval_set_id in expected:
            assert evalset.get("flow") == expected[eval_set_id], path.name
        else:
            assert evalset.get("flow", "itinerary") == "itinerary", path.name


# input extraction shapes (dataset sync)

def test_extract_input_place_shape():
    case = {"place": "Lisbon", "eval_id": "x"}
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {"place": "Lisbon"}


def test_extract_input_local_atmosphere_shape():
    case = {
        "book_title": "The Great Gatsby",
        "author": "F. Scott Fitzgerald",
        "location_label": "New York, NY",
        "lat": 40.7128,
        "lng": -74.006,
        "radius_km": 15,
    }
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {
        "book_title": "The Great Gatsby",
        "author": "F. Scott Fitzgerald",
        "location_label": "New York, NY",
        "lat": 40.7128,
        "lng": -74.006,
        "radius_km": 15,
    }


def test_extract_input_local_atmosphere_radius_defaults_to_80():
    case = {"book_title": "T", "author": "A", "location_label": "X", "lat": 1, "lng": 2}
    assert LangfuseEvalPipeline._extract_input_from_case(case)["radius_km"] == 80


def test_extract_input_itinerary_and_expansion_share_book_shape():
    case = {"book_title": "The Hobbit", "author": "J.R.R. Tolkien",
            "chip_keyword": "tea"}
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {
        "book_title": "The Hobbit", "author": "J.R.R. Tolkien"
    }


def test_extract_input_book_recommendation_shape():
    case = {"book_title": "Ali and Nino", "author": "Kurban Said",
            "destinations": ["Baku", "Tbilisi"], "themes": ["love across cultures"],
            "source_aliases": ["Ali und Nino"]}
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {
        "book_title": "Ali and Nino", "author": "Kurban Said",
        "destinations": ["Baku", "Tbilisi"], "themes": ["love across cultures"],
    }


def test_extract_input_journey_rewrite_keeps_the_saved_journey():
    # Codex P2 on ai#373: with no rewrite branch the synced input was {"book_title": "", "author": ""},
    # dropping the saved itinerary, the note, the title, the creator and the kind.
    evalset = json.loads((Path(__file__).resolve().parents[2] / "evaluation" / "journey_rewrite_v1.evalset.json").read_text())
    case = evalset["eval_cases"][0]
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {
        "itinerary": case["itinerary"],
        "travel_note": case["travel_note"],
        "title": case["title"],
        "creator": case["creator"],
        "kind": case["kind"],
    }


@pytest.mark.parametrize(
    ("note", "expected"),
    [({}, None), ({"travel_note": None}, None), ({"travel_note": ""}, "")],
    ids=["absent", "null", "empty"],
)
def test_extract_input_journey_rewrite_keeps_no_note_apart_from_an_empty_one(note, expected):
    """``None`` tells the rewrite prompt to ask for no travel note; ``""`` asks for one (Codex on ai#373)."""
    case = {"eval_id": "x", "itinerary": {"headline": "H"}, "title": "T", "creator": "C", "kind": "film", **note}
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {
        "itinerary": {"headline": "H"}, "travel_note": expected, "title": "T", "creator": "C", "kind": "film",
    }


def test_registry_lists_every_committed_evalset_with_its_flow():
    """evaluation/langfuse_datasets.json names every evalset and its flow, so a
    single-file --create-datasets run that rewrote it to one entry is caught."""
    registry = json.loads((REPO_ROOT / "evaluation" / "langfuse_datasets.json").read_text())
    entries = {e["dataset_name"]: e for e in registry["datasets"]}
    for path in (REPO_ROOT / "evaluation").glob("*.evalset.json"):
        evalset = json.loads(path.read_text())
        name = evalset["eval_set_id"]
        assert name in entries, f"{name} missing from langfuse_datasets.json"
        assert entries[name]["flow"] == evalset.get("flow", "itinerary"), name
        assert entries[name]["evalset_file"] == f"evaluation/{path.name}", name


def test_extract_input_place_takes_precedence_over_location_label():
    case = {"place": "Paris", "location_label": "Paris, France", "lat": 1, "lng": 2}
    assert LangfuseEvalPipeline._extract_input_from_case(case) == {"place": "Paris"}

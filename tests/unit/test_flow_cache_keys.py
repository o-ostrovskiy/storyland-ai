"""Each cache is keyed on the prompt texts its own flow sends (storyland-ai-private#187).

The test does not trust the lists in ``core/cache_version.py``. It edits every text of
the prompt version file, one at a time, renders everything each flow sends, and asks
that the flow's key moves exactly when what it sends has changed.
"""

import inspect
import json

import pytest
from google.adk.tools import google_search

import agents.prompts as prompts_module
import core.cache_version as cv
import core.prompts as core_prompts
from agents.orchestrator import (
    create_book_to_place_composition_workflow,
    create_book_to_place_discovery_workflow,
    create_expansion_workflow,
    create_local_atmosphere_workflow,
    create_place_to_book_workflow,
    create_place_to_story_workflow,
)
from agents.prompts import CURRENT_PROMPT_VERSION, prompt_message
from core.cache_version import compute_cache_version, compute_compose_cache_version, compute_side_flow_cache_version
from core.place_stories import story_cache_key
from core.place_to_book import cache_key
from core.prompts import (
    build_composition_prompt,
    build_discovery_prompt,
    build_expansion_prompt,
    build_local_atmosphere_prompt,
    build_place_to_book_prompt,
)

TASTE = {"titles": ["Dubliners"], "moods": ["quiet"]}
REAL = json.loads((prompts_module._PROMPTS_DIR / f"{CURRENT_PROMPT_VERSION}.json").read_text(encoding="utf-8"))
TEXTS = [(part, name) for part in ("agents", "blocks", "messages") for name in REAL[part]]
WIKIDATA_ONLY = ("wikidata_records_note", "place_to_book_no_evidence")


def _instructions(workflow):
    return [
        item.instruction
        for edge in workflow.edges for node in edge
        for item in (node if isinstance(node, tuple) else (node,)) if hasattr(item, "instruction")
    ]


# What a flow sends, with every option that adds a text.
SENDS = {
    "discovery": lambda: [
        *_instructions(create_book_to_place_discovery_workflow("m", "Ulysses", "James Joyce", vibe="calm", taste_context=TASTE)),
        *_instructions(create_book_to_place_discovery_workflow("m", "Ulysses", "")),
        build_discovery_prompt("Ulysses", "James Joyce", "calm", TASTE),
    ],
    "compose": lambda: [
        *_instructions(create_book_to_place_composition_workflow("m")),
        build_composition_prompt("Ulysses", "James Joyce", [{}], book_context={"a": 1}, city_discovery={"b": 1}),
    ],
    "place_to_book": lambda: [
        *_instructions(create_place_to_book_workflow("m", google_search, "Dublin")),
        build_place_to_book_prompt("Dublin"), prompt_message("place_to_book_no_research"),
    ],
    "place_to_book_mentions": lambda: [
        *_instructions(create_place_to_book_workflow("m", google_search, "Dublin", mentions=True)),
        build_place_to_book_prompt("Dublin"), prompt_message("place_to_book_no_research"),
    ],
    "place_to_story": lambda: [
        *_instructions(create_place_to_story_workflow("m", google_search, "Dublin")),
        prompt_message("place_to_story"), prompt_message("place_to_story_again"),
    ],
    "near_me": lambda: [
        *_instructions(create_local_atmosphere_workflow("m", "Ulysses", "James Joyce", "Boston", 20)),
        *_instructions(create_local_atmosphere_workflow("m", "Ulysses", "", "Boston", 20)),
        build_local_atmosphere_prompt("Ulysses", "James Joyce", "Boston", 20),
    ],
    "expand": lambda: [
        *_instructions(create_expansion_workflow("m", google_search, "Ulysses", "James Joyce", "Dublin", "pubs", "none")),
        build_expansion_prompt("Ulysses", "James Joyce", "Dublin", "pubs"),
    ],
}
KEYS = {
    "discovery": lambda: compute_cache_version("m"),
    "compose": lambda: compute_compose_cache_version("m", 100),
    "place_to_book": lambda: cache_key("Dublin"),
    "place_to_book_mentions": lambda: cache_key("Dublin", mentions=True),
    "place_to_story": lambda: story_cache_key("Dublin"),
    "near_me": lambda: compute_side_flow_cache_version("local_atmosphere", "m"),
    "expand": lambda: compute_side_flow_cache_version("expand", "m"),
}


@pytest.fixture
def version_file(tmp_path, monkeypatch):
    """Publish an edited copy of the prompt file, as the current version or as a new one."""
    for path in prompts_module._PROMPTS_DIR.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(prompts_module, "_PROMPTS_DIR", tmp_path)

    def publish(part=None, name=None):
        data = json.loads(json.dumps(REAL))
        if name:
            data[part][name] += " One more rule."
        (tmp_path / f"{CURRENT_PROMPT_VERSION}.json").write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(prompts_module, "_cache", {})
        monkeypatch.setattr(prompts_module, "_shared_cache", {})

    publish()
    return publish


def test_a_key_moves_exactly_when_its_flow_sends_something_else(version_file):
    sent = {flow: send() for flow, send in SENDS.items()}
    keys = {flow: key() for flow, key in KEYS.items()}
    wrong, moved = [], set()
    for part, name in TEXTS:
        version_file(part, name)
        for flow in SENDS:
            changed, new_key = SENDS[flow]() != sent[flow], KEYS[flow]() != keys[flow]
            if changed:
                moved.add(flow)
            # `expand` reads one text at import time, so an edit cannot show here.
            if changed != new_key and name != "expansion_no_existing_places":
                wrong.append(f"{flow}: {part}.{name} sent={changed} key={new_key}")
    assert not wrong, "\n".join(wrong)
    assert moved == set(SENDS), "every flow was exercised"


def test_a_near_me_edit_leaves_the_other_saved_answers_in_place(version_file):
    """storyland-ai#397: v19 changes only near-me texts, and used to empty everything."""
    before = {flow: key() for flow, key in KEYS.items()}
    version_file("agents", "local_atmosphere_researcher")
    assert {flow for flow, key in KEYS.items() if key() != before[flow]} == {"near_me"}


def test_a_new_version_number_alone_moves_no_key(version_file, monkeypatch, tmp_path):
    """The number and its history in agents/prompts.py are not sent to anyone."""
    before = {flow: key() for flow, key in KEYS.items()}
    real = prompts_module.load_prompts
    (tmp_path / "v999.json").write_text(json.dumps(REAL), encoding="utf-8")
    monkeypatch.setattr(prompts_module, "CURRENT_PROMPT_VERSION", "v999")
    monkeypatch.setattr(prompts_module, "load_prompts", lambda version="v999": real(version))
    # The number and its history are module text, so every read of a whole prompt
    # module now looks edited, and a read of one function in it does not.
    source = inspect.getsource
    edited = (prompts_module, core_prompts)
    monkeypatch.setattr(cv.inspect, "getsource", lambda thing: source(thing) + "#edit" * (thing in edited))
    assert {flow: key() for flow, key in KEYS.items()} == before
    # Control: a key that hashed a whole prompt module again would move here.
    for module in ("agents.prompts", "core.prompts"):
        whole = (*cv._PROMPT_MODULES, module)
        now = compute_cache_version("m", prompt_modules=whole)
        with monkeypatch.context() as patch:
            patch.setattr(cv.inspect, "getsource", source)
            assert compute_cache_version("m", prompt_modules=whole) != now, module


def test_the_wikidata_texts_move_only_the_wikidata_runs(version_file):
    production, both = cache_key("Dublin"), cache_key("Dublin", "both")
    for name in WIKIDATA_ONLY:
        version_file("messages", name)
        assert cache_key("Dublin") == production and cache_key("Dublin", "both") != both, name


def test_place_answers_saved_under_the_version_number_are_still_read():
    """The change of keys refills nothing by itself. When one of these goes red, the texts
    of that flow changed: its saved answers must refill, and its line here can go."""
    assert cache_key("Lisbon") == "place2book:v3:v18:lisbon"
    assert story_cache_key("Lisbon") == "place2story:v2:v18:lisbon"

"""The prompt builders render the messages of the version they are asked for.

Codex on ai#373 (core/prompts.py:88): an eval run with ``--prompt-version vN``
loaded vN's agent instructions but built its user messages from the current
version, so a candidate version's message edits could not be evaluated before
it was promoted. Each builder takes ``version`` (default: the current one), and
``run_scheduled_eval`` passes the version it loaded.
"""

import ast
import copy
from pathlib import Path

import pytest

import agents.prompts as agent_prompts
from core import prompts as core_prompts

CANDIDATE = "v99-candidate-test"
MARK = "CANDIDATE-MARK"

#: Every message each builder reads, so the candidate's edit is visible
#: whichever branch of the builder runs.
MESSAGES = (
    "discovery",
    "composition_header",
    "local_atmosphere",
    "expansion",
    "book_recommendation",
    "place_to_book",
)


@pytest.fixture
def candidate_version():
    current = agent_prompts.prompt_text(agent_prompts.CURRENT_PROMPT_VERSION)
    text = copy.deepcopy(current)
    for name in MESSAGES:
        text["messages"][name] = MARK + " " + text["messages"][name]
    agent_prompts._shared_cache[CANDIDATE] = text
    yield CANDIDATE
    agent_prompts._shared_cache.pop(CANDIDATE, None)


def _render(version=None):
    kw = {} if version is None else {"version": version}
    return {
        "discovery": core_prompts.build_discovery_prompt("Rebecca", "Daphne du Maurier", **kw),
        "composition": core_prompts.build_composition_prompt(
            "Rebecca", "Daphne du Maurier", [{"region_id": 1}], **kw
        ),
        "local_atmosphere": core_prompts.build_local_atmosphere_prompt(
            "Rebecca", "Daphne du Maurier", "Fowey", 30, **kw
        ),
        "expansion": core_prompts.build_expansion_prompt(
            "Rebecca", "Daphne du Maurier", "Fowey", "Find harbor walks", **kw
        ),
        "book_recommendation": core_prompts.build_book_recommendation_prompt(
            "Rebecca", "Daphne du Maurier", "Fowey", **kw
        ),
        "place_to_book": core_prompts.build_place_to_book_prompt("Fowey", **kw),
    }


def test_each_builder_renders_the_version_it_is_given(candidate_version):
    rendered = _render(candidate_version)
    for flow, prompt in rendered.items():
        assert prompt.startswith(MARK), f"{flow} ignored version={candidate_version}"


def test_without_a_version_each_builder_renders_the_current_one(candidate_version):
    assert _render() == _render(agent_prompts.CURRENT_PROMPT_VERSION)
    for flow, prompt in _render().items():
        assert MARK not in prompt, f"{flow} rendered the candidate without being asked"


def test_the_scheduled_eval_composes_with_the_version_it_loaded():
    source = Path("evaluation/tools/run_scheduled_eval.py").read_text(encoding="utf-8")
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "build_composition_prompt"
    ]
    assert calls, "run_scheduled_eval no longer builds the composition prompt"
    for call in calls:
        version = {kw.arg: kw.value for kw in call.keywords}.get("version")
        assert isinstance(version, ast.Name) and version.id == "prompt_version", (
            f"run_scheduled_eval.py:{call.lineno} builds the composition prompt "
            "without version=prompt_version"
        )

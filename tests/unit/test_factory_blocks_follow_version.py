"""Every agent factory reads the fixed blocks of its prompts' own version.

storyland-ai-private#153 (Codex P2 on ai#373): ``--prompt-version vN`` sent
vN's agent instructions and user messages, but the fixed blocks (book identity
and facts, the book-context reference and search hints, the place-to-book story
searches) still came from ``CURRENT_PROMPT_VERSION``, so an eval of a candidate
that edits ``blocks`` tested a mix of two versions. The loaded prompts now carry
their version (``AgentPrompts.version``) and every factory reads its blocks
from it. Messages have their own test: ``test_prompt_builders_follow_version.py``.
"""

import copy
import dataclasses

import pytest

import agents.prompts as agent_prompts
from agents.orchestrator import create_book_to_place_discovery_workflow, create_place_to_book_workflow
from agents.place_to_book_agent import STORY_SEARCHES
from agents.work_prompts import for_kind
from google.adk.tools import google_search

CANDIDATE = "v99-candidate-blocks-test"
MARK = "CANDIDATE-BLOCK-MARK"
MODEL = "gemini-test"
TITLE, AUTHOR = "Rebecca", "Daphne du Maurier"

#: The blocks the factories read. Each gets the mark, so whichever branch a
#: factory takes, a block from the wrong version shows up as a missing mark.
FACTORY_BLOCKS = (
    "book_identity",
    "book_facts",
    "book_context_ref",
    "book_context_ref_with_author",
    "book_context_search_hint",
    "book_context_ref_from_history",
    "book_context_search_hint_from_history",
    "screen_context_ref",
    "screen_context_search_hint",
    *STORY_SEARCHES.values(),
)


@pytest.fixture
def candidate():
    """A candidate version: the current agent instructions, marked blocks."""
    text = copy.deepcopy(agent_prompts.prompt_text(agent_prompts.CURRENT_PROMPT_VERSION))
    for name in FACTORY_BLOCKS:
        text["blocks"][name] = MARK + " " + text["blocks"][name]
    agent_prompts._shared_cache[CANDIDATE] = text
    book = agent_prompts.with_version(dataclasses.replace(agent_prompts.load_prompts()), CANDIDATE)
    screen = agent_prompts.with_version(dataclasses.replace(for_kind("film")), CANDIDATE)
    yield {"book": book, "film": screen}
    agent_prompts._shared_cache.pop(CANDIDATE, None)


def _agents(workflow) -> dict:
    found: dict = {}
    for edge in workflow.edges:
        for node in edge if isinstance(edge, tuple) else (edge,):
            for item in node if isinstance(node, tuple) else (node,):
                if hasattr(item, "instruction"):
                    found[item.name] = item
    return found


@pytest.mark.parametrize("kind", ["book", "film"])
def test_every_discovery_agent_reads_the_candidate_blocks(candidate, kind):
    agents = _agents(
        create_book_to_place_discovery_workflow(MODEL, TITLE, AUTHOR, prompts=candidate[kind], work_kind=kind)
    )
    assert len(agents) == 9
    without = sorted(name for name, agent in agents.items() if MARK not in agent.instruction)
    assert without == [], f"these agents read the current version's blocks: {without}"


def test_the_book_context_researcher_reads_both_candidate_blocks(candidate):
    agents = _agents(create_book_to_place_discovery_workflow(MODEL, TITLE, AUTHOR, prompts=candidate["book"]))
    # The reference and the search hint are two blocks; each carries one mark.
    assert agents["book_context_researcher"].instruction.count(MARK) == 2


def test_every_story_researcher_reads_the_candidate_searches(candidate):
    agents = _agents(create_place_to_book_workflow(MODEL, google_search, "Fowey", prompts=candidate["book"]))
    story = {name: agents[name] for name in STORY_SEARCHES}
    assert len(story) == 3
    without = sorted(name for name, agent in story.items() if MARK not in agent.instruction)
    assert without == [], f"these researchers read the current version's searches: {without}"


def test_without_a_version_the_factories_read_the_current_blocks(candidate):
    """Control: the same factories, given the current prompts, show no mark."""
    agents = _agents(create_book_to_place_discovery_workflow(MODEL, TITLE, AUTHOR))
    agents |= _agents(create_place_to_book_workflow(MODEL, google_search, "Fowey"))
    marked = sorted(name for name, agent in agents.items() if MARK in agent.instruction)
    assert marked == []


def test_loaded_prompts_carry_their_version_and_asdict_lists_only_agents():
    for version in ("v14", "v15", agent_prompts.CURRENT_PROMPT_VERSION):
        assert agent_prompts.load_prompts(version).version == version
        assert for_kind("film", version).version == version
    fields = dataclasses.asdict(agent_prompts.load_prompts())
    assert "version" not in fields and "_version" not in fields

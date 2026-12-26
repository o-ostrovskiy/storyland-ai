"""storyland-ai-private#12: two works can share a title.

A reader picked Jerri Holan's "Norwegian Wood: A Tradition of Building" and got a
secondary region (More Destinations) for Murakami's novel: Tokyo, Waseda. Under
the graph runtime (ADR #24) a node sees only its trigger chain, and the region
analyzer and the formatters were never told the title or the author, so the
author could not separate the two works.

Class guard (the second occurrence of the class, after MYS-548 at the cover
lookup): EVERY agent in the discovery graph must carry the title and the author,
so a new agent can't opt out by omission.
"""
import pytest

from agents import prompts as prompts_module
from agents.orchestrator import create_book_to_place_discovery_workflow
from agents.prompts import SAME_TITLE_RULE
from core import cache_version
from core.executor import WorkflowExecutor

MODEL = "gemini-test"
HOLAN = ("Norwegian Wood: A Tradition of Building", "Jerri Holan")
MURAKAMI = ("Norwegian Wood", "Haruki Murakami")
SAME_TITLE = ("Norwegian Wood", "Jerri Holan")  # the bare-title collision itself


def _agents(workflow) -> dict:
    found: dict = {}
    for edge in workflow.edges:
        for node in edge if isinstance(edge, tuple) else (edge,):
            for item in node if isinstance(node, tuple) else (node,):
                if hasattr(item, "instruction"):
                    found[item.name] = item
    return found


@pytest.mark.parametrize("kind", ["book", "film", "series"])
def test_every_discovery_agent_is_told_the_title_and_the_author(kind):
    title, author = SAME_TITLE
    agents = _agents(create_book_to_place_discovery_workflow(MODEL, title, author, work_kind=kind))
    assert len(agents) == 9  # the context pair, 3 discovery pairs, region_analyzer
    missing = {
        name: [x for x in (title, author) if x not in agent.instruction]
        for name, agent in agents.items()
        if title not in agent.instruction or author not in agent.instruction
    }
    assert missing == {}, f"agents without the book identity: {missing}"


def test_every_book_discovery_agent_is_told_another_work_may_share_the_title():
    agents = _agents(create_book_to_place_discovery_workflow(MODEL, *SAME_TITLE))
    without = sorted(name for name, a in agents.items() if SAME_TITLE_RULE not in a.instruction)
    assert without == []


def test_the_region_analyzer_and_formatters_now_have_the_author():
    agents = _agents(create_book_to_place_discovery_workflow(MODEL, *SAME_TITLE))
    for name in ("region_analyzer", "city_formatter", "landmark_formatter", "author_formatter", "book_context_formatter"):
        assert "Author: Jerri Holan" in agents[name].instruction, name


def test_the_same_title_pair_gets_different_instructions_everywhere():
    holan = _agents(create_book_to_place_discovery_workflow(MODEL, "Norwegian Wood", "Jerri Holan"))
    murakami = _agents(create_book_to_place_discovery_workflow(MODEL, *MURAKAMI))
    same = sorted(name for name in holan if holan[name].instruction == murakami[name].instruction)
    assert same == [], f"these agents cannot tell the two works apart: {same}"


def test_the_same_title_pair_gets_different_discovery_cache_keys():
    a = WorkflowExecutor._discovery_cache_key("Norwegian Wood", "Jerri Holan", None)
    b = WorkflowExecutor._discovery_cache_key(*MURAKAMI, None)
    assert a != b


def test_a_pipe_in_a_title_or_author_cannot_collide():
    a = WorkflowExecutor._discovery_cache_key("A|B", "C", None)
    b = WorkflowExecutor._discovery_cache_key("A", "B|C", None)
    assert a != b
    c = WorkflowExecutor._discovery_cache_key("A\\", "|C", None)
    d = WorkflowExecutor._discovery_cache_key("A\\|", "C", None)
    assert c != d


def test_a_plain_title_keeps_its_key_byte_for_byte():
    # A key without | or \\ is unchanged, so the escape alone re-keys nothing.
    key = WorkflowExecutor._discovery_cache_key("Persuasion", "Jane Austen", None)
    assert key.startswith("discover:v3:persuasion|jane austen|")


def test_the_identity_text_and_its_wiring_flip_the_cache_version():
    # The version fingerprints the function that builds the block, and the block's
    # text (test_flow_cache_keys.py), so an edit of either flips it; the discovery factories are fingerprinted too, so a
    # wiring edit (an agent gaining or losing the block) flips it as well.
    assert prompts_module.book_identity_block.__module__ == "agents.prompts"
    for module in ("agents.prompts:book_identity_block", "agents.book_context_agent", "agents.discovery_agents", "agents.region_analyzer_agent"):
        assert module in cache_version._PROMPT_MODULES, module

"""An agent without tools cannot ask for one, and a stray call costs no discovery (storyland-ai-private#15)."""

import json
import re

import pytest
from google.adk.tools import google_search
from google.genai import types

from agents.no_tools import without_tools
from agents.orchestrator import (
    create_book_recommendation_workflow,
    create_book_to_place_discovery_workflow,
    create_expansion_workflow,
    create_local_atmosphere_workflow,
    create_place_to_book_workflow,
    create_place_to_story_workflow,
)
from agents.prompts import load_prompts
from core.events import RegionsReady
from tests.unit.test_research_store import ScriptedLlm
from tests.unit.test_side_flow_cache import FlowDesk, errors, ready

WORKFLOWS = {
    "discovery": lambda **k: create_book_to_place_discovery_workflow("m", "Ulysses", "James Joyce", **k),
    "film": lambda **k: create_book_to_place_discovery_workflow("m", "Amélie", "J.-P. Jeunet", work_kind="film", **k),
    "expand": lambda **k: create_expansion_workflow("m", google_search, "Ulysses", "James Joyce", "Dublin", "pubs", "none", **k),
    "near_me": lambda **k: create_local_atmosphere_workflow("m", "Ulysses", "James Joyce", "Boston", 20, **k),
    "recommend": lambda **k: create_book_recommendation_workflow("m", google_search, "Ulysses", "James Joyce", "Dublin", "exile", **k),
    "place_to_book": lambda **k: create_place_to_book_workflow("m", google_search, "Dublin", **k),
    "place_to_story": lambda **k: create_place_to_story_workflow("m", google_search, "Dublin", **k),
}


def _agents(workflow):
    nodes = [i for edge in workflow.edges for n in edge for i in (n if isinstance(n, tuple) else (n,))]
    return {n.name: n for n in nodes if hasattr(n, "instruction")}.values()


@pytest.mark.parametrize("value, forbids", [(None, False), ("false", False), ("", False), ("true", True)])
@pytest.mark.parametrize("flow", WORKFLOWS)
def test_every_agent_without_tools_is_told_so_and_the_setting_forbids_a_call(monkeypatch, flow, value, forbids):
    """Review of 2026-12-26: nobody has seen the API accept mode NONE without tools, so
    the request changes only when FORBID_FORMATTER_TOOL_CALLS says so."""
    monkeypatch.delenv("FORBID_FORMATTER_TOOL_CALLS", raising=False)
    if value is not None:
        monkeypatch.setenv("FORBID_FORMATTER_TOOL_CALLS", value)
    agents = _agents(WORKFLOWS[flow]())
    bare = [a for a in agents if not a.tools]
    assert bare and len(bare) < len(agents)
    for agent in agents:
        config = agent.generate_content_config
        mode = config.tool_config.function_calling_config.mode if config and config.tool_config else None
        # Once: three formatters' own text says it, and a second line would empty their saved answers.
        times = len(re.findall(r"(?:has|have) no tools", agent.instruction))
        assert times == (1 if agent in bare else 0), agent.name
        assert mode == (types.FunctionCallingConfigMode.NONE if forbids and agent in bare else None), agent.name


def test_an_older_version_keeps_its_text():
    for agent in _agents(WORKFLOWS["discovery"](prompts=load_prompts("v19"))):
        assert "You have no tools" not in agent.instruction


def test_the_other_settings_of_an_agent_stay():
    formatter = next(a for a in _agents(WORKFLOWS["place_to_story"]()) if not a.tools)
    assert formatter.generate_content_config.max_output_tokens
    with pytest.raises(ValueError):
        without_tools(next(a for a in _agents(WORKFLOWS["expand"]()) if a.tools), "v20")


async def _discover(monkeypatch, agent, with_answer):
    """A discovery in which ``agent`` asks once for the search tool, as in the Sentry event.
    Returns its events and how often ``agent`` was asked."""
    real = ScriptedLlm.generate_content_async

    async def calling(self, llm_request, stream=False):
        async for response in real(self, llm_request, stream):
            if self.world.calls.count(agent) == 1 and self.world.calls[-1] == agent:
                call = types.Part(function_call=types.FunctionCall(name="google_search", args={"query": "Dublin"}))
                response.content.parts = [*(response.content.parts if with_answer else []), call]
            yield response

    monkeypatch.setattr(ScriptedLlm, "generate_content_async", calling)
    events, calls = await FlowDesk(monkeypatch).run("discover", "Ulysses", "James Joyce")
    return events, calls.count(agent)


@pytest.mark.parametrize("agent", ["book_context_formatter", "city_formatter", "landmark_formatter", "author_formatter", "region_analyzer"])
async def test_a_stray_call_beside_the_answer_costs_nothing(monkeypatch, agent):
    events, asked = await _discover(monkeypatch, agent, with_answer=True)
    assert not errors(events) and asked == 1
    assert json.dumps(ready(events, RegionsReady).regions).count("Dublin")


async def test_a_call_with_no_answer_is_asked_again(monkeypatch):
    """ADK's own way since 2.x: it sends "not found" back, and the model answers. Pinned here
    because the version of the Sentry event raised instead and lost the discovery."""
    events, asked = await _discover(monkeypatch, "city_formatter", with_answer=False)
    assert not errors(events) and asked == 2

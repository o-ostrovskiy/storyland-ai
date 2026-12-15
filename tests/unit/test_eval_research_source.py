"""ADR #51: an eval on saved research says so, and never passes as a test of research."""

from types import SimpleNamespace

import pytest

from core.types import ExecutorConfig
from evaluation.tools import run_place_recall_eval as recall
from evaluation.tools.release_gate import verdict
from evaluation.tools.research_source import case_research, combine, configure_research, outputs_research


@pytest.mark.parametrize(
    "sources, label",
    [
        ({"a": "live", "b": "unsearched"}, "live"),
        ({"a": "reused", "b": "reused"}, "reused"),
        ({"a": "reused", "b": "live"}, "mixed"),
        ({}, "unrecorded"),
        (None, "unrecorded"),
    ],
)
def test_case_label(sources, label):
    assert case_research(sources) == label


def test_run_label():
    assert outputs_research({"a": {"research": "live"}, "b": {"research": None}}) == "live"
    assert outputs_research({"a": {"research": "live"}, "b": {"research": "reused"}}) == "mixed"
    assert outputs_research({"a": {"research": "live"}, "b": {}}) == "unrecorded"
    assert combine([]) == "unrecorded"


def test_evals_search_live_unless_told_to_reuse():
    for reuse in (False, True):
        config = ExecutorConfig(model_name="m", google_api_key="k", research_store_enabled=True)
        configure_research(config, reuse, "somewhere")
        assert config.research_store_enabled is reuse
        assert config.cache_enabled is False, "the writing prompts always run"
        assert (config.cache_dir == "somewhere") is reuse


@pytest.mark.parametrize("label, allowed", [("live", True), ("unrecorded", True), ("reused", False), ("mixed", False)])
def test_the_place_recall_gate_refuses_reused_research(label, allowed, capsys):
    summary = {
        "total": 1, "evaluated": 1, "research": label,
        "metrics": {"route": {"recall_in_book": 1.0, "filler_rate": 0.0}},
    }
    assert (recall.release_verdict(summary) == 0) is allowed
    assert ("does not test research" in capsys.readouterr().err) is not allowed


def test_a_gate_that_does_not_measure_research_is_unaffected():
    assert verdict({"total": 1, "evaluated": 1, "passed": 1, "research": "reused"}, 1.0)[0] is True


async def test_the_trace_shows_a_replay_as_no_search_and_no_cost():
    from agents.saved_research import replay
    from models.research import SavedFinding
    from plugins.langfuse_plugin import LangfusePlugin

    plugin = LangfusePlugin()
    updates = []
    generation = SimpleNamespace(update=lambda **kw: updates.append(kw), end=lambda: None)
    plugin.enabled, plugin.client = True, object()
    context = SimpleNamespace(agent_name="city_researcher", branch=None, _invocation_context=None)
    plugin._generations[plugin._branch_key(context)] = generation
    finding = SavedFinding(
        key="k", agent="city_researcher", model="m", work_id="w", text="Dublin", queries=["q"],
        found_at="2026-12-15T00:00:00Z",
    )
    await plugin.after_model_callback(callback_context=context, llm_response=replay(finding))
    assert plugin.searched_agents(["city_researcher"]) == {"city_researcher"}
    assert updates[0]["metadata"]["research"] == "reused"
    assert updates[0]["metadata"]["search"]["queries"] == []
    assert updates[0]["usage_details"]["total"] == 0
    assert plugin._generations == {}

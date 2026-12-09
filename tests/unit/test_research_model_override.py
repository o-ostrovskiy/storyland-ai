"""ai-private#110: the place-search researchers can run on their own model.

DISCOVERY_RESEARCH_MODEL_NAME moves city_researcher and landmark_researcher to
another Gemini model so it can be measured without touching anything else.
Unset, everything must stay exactly as it was: one shared model instance, the
same agents on it, and the same Discovery and compose cache keys (so the
entries already on the prod disk stay valid).
"""
import pytest
from google.adk.models.google_llm import Gemini

from agents.orchestrator import create_book_to_place_discovery_workflow
from common.config import load_config, parse_thinking_level
from core.cache_version import compute_cache_version, compute_compose_cache_version
from common.config import COMPOSER_MAX_OUTPUT_TOKENS
from core.executor import WorkflowExecutor
from core.types import ExecutorConfig
from services.session_service import create_session_service

RESEARCHERS = {"city_researcher", "landmark_researcher"}


def _agents(workflow) -> dict:
    found: dict = {}
    for edge in workflow.edges:
        for node in edge if isinstance(edge, tuple) else (edge,):
            for item in node if isinstance(node, tuple) else (node,):
                if hasattr(item, "instruction"):
                    found[item.name] = item
    return found


def _base_env(monkeypatch, model="gemini-test"):
    for key, value in {
        "GOOGLE_API_KEY": "test-key",
        "USE_DATABASE": "false",
        "SESSION_MAX_EVENTS": "20",
        "MAX_CONTEXT_TOKENS": "30000",
        "MODEL_NAME": model,
        "WORKFLOW_TIMEOUT": "600",
        "AGENT_TIMEOUT": "120",
        "LOG_LEVEL": "INFO",
        "ENABLE_ADK_DEBUG": "false",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("DISCOVERY_RESEARCH_MODEL_NAME", raising=False)


def _executor(**config):
    return WorkflowExecutor(
        config=ExecutorConfig(model_name="base-model", google_api_key="k", **config),
        session_service=create_session_service(use_database=False),
    )


# --- config --------------------------------------------------------------------


def test_unset_research_model_follows_model_name(monkeypatch):
    _base_env(monkeypatch, model="gemini-test")
    assert load_config().discovery_research_model_name == "gemini-test"


def test_an_empty_research_model_also_follows_model_name(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("DISCOVERY_RESEARCH_MODEL_NAME", "")
    assert load_config().discovery_research_model_name == "gemini-test"


def test_a_set_research_model_is_read(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("DISCOVERY_RESEARCH_MODEL_NAME", "gemini-3.1-pro-preview")
    config = load_config()
    assert config.discovery_research_model_name == "gemini-3.1-pro-preview"
    assert config.model_name == "gemini-test"


def test_from_config_carries_the_research_model(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("DISCOVERY_RESEARCH_MODEL_NAME", "gemini-3-flash-preview")
    ec = ExecutorConfig.from_config(load_config())
    assert ec.research_model_override == "gemini-3-flash-preview"


def test_no_override_when_the_research_model_equals_model_name():
    assert ExecutorConfig("m", "k").research_model_override is None
    assert ExecutorConfig("m", "k", discovery_research_model_name="m").research_model_override is None
    assert ExecutorConfig("m", "k", discovery_research_model_name="").research_model_override is None


# --- workflow ------------------------------------------------------------------


def test_without_a_research_model_every_agent_shares_the_one_model():
    agents = _agents(create_book_to_place_discovery_workflow("base", "Ulysses", "James Joyce"))
    assert {agent.model for agent in agents.values()} == {"base"}


def test_a_research_model_reaches_only_the_two_place_researchers():
    agents = _agents(
        create_book_to_place_discovery_workflow(
            "base", "Ulysses", "James Joyce", research_model="strong"
        )
    )
    assert RESEARCHERS <= set(agents)
    for name, agent in agents.items():
        expected = "strong" if name in RESEARCHERS else "base"
        assert agent.model == expected, name


# --- executor ------------------------------------------------------------------


def test_unset_the_executor_uses_one_model_and_the_old_cache_keys():
    ex = _executor()
    assert ex.research_model is ex.model
    assert ex._cache_version == compute_cache_version("base-model")
    assert ex._compose_cache_version == compute_compose_cache_version(
        "base-model", COMPOSER_MAX_OUTPUT_TOKENS
    )


def test_a_research_model_equal_to_model_name_changes_nothing():
    ex = _executor(discovery_research_model_name="base-model")
    assert ex.research_model is ex.model
    assert ex._cache_version == compute_cache_version("base-model")


def test_an_override_builds_its_own_gemini_and_its_own_cache_namespace():
    plain = _executor()
    ex = _executor(discovery_research_model_name="gemini-3.1-pro-preview")
    assert isinstance(ex.research_model, Gemini)
    assert ex.research_model is not ex.model
    assert ex.research_model.model == "gemini-3.1-pro-preview"
    assert ex.model.model == "base-model"
    # A run on the stronger researcher must never be served an answer cached
    # without it, or the reverse.
    assert ex._cache_version != plain._cache_version
    assert ex._compose_cache_version != plain._compose_cache_version


# --- cost ----------------------------------------------------------------------


def test_the_candidate_research_models_are_priced_and_flash_lite_is_unchanged():
    from plugins.langfuse_plugin import _pricing_for

    assert _pricing_for("gemini-3.1-pro-preview") == (2.00, 12.00)
    assert _pricing_for("gemini-3.8-flash") == (0.75, 3.75)
    assert _pricing_for("gemini-3.1-flash-lite") == (0.25, 1.50)
    assert _pricing_for("gemini-3.1-flash-lite-preview") == (0.25, 1.50)


# --- thinking level ------------------------------------------------------------

def test_unset_thinking_level_is_none(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.delenv("DISCOVERY_RESEARCH_THINKING_LEVEL", raising=False)
    assert load_config().discovery_research_thinking_level is None


def test_a_thinking_level_is_read_in_lower_case(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("DISCOVERY_RESEARCH_THINKING_LEVEL", " Low ")
    config = load_config()
    assert config.discovery_research_thinking_level == "low"
    assert ExecutorConfig.from_config(config).discovery_research_thinking_level == "low"


def test_a_blank_thinking_level_is_unset():
    assert parse_thinking_level("") is None
    assert parse_thinking_level("  ") is None


def test_a_typo_in_the_thinking_level_stops_the_boot():
    with pytest.raises(ValueError, match="DISCOVERY_RESEARCH_THINKING_LEVEL"):
        parse_thinking_level("lo")


def test_without_a_thinking_level_no_agent_gets_a_thinking_config():
    agents = _agents(create_book_to_place_discovery_workflow("base", "Ulysses", "James Joyce"))
    for agent in agents.values():
        config = agent.generate_content_config
        assert config is None or config.thinking_config is None, agent.name


def test_a_thinking_level_reaches_only_the_two_place_researchers():
    from google.genai import types

    agents = _agents(
        create_book_to_place_discovery_workflow(
            "base", "Ulysses", "James Joyce", research_thinking_level="low"
        )
    )
    for name, agent in agents.items():
        config = agent.generate_content_config
        thinking = config.thinking_config if config is not None else None
        if name in RESEARCHERS:
            assert thinking.thinking_level == types.ThinkingLevel.LOW, name
        else:
            assert thinking is None, name


def test_the_thinking_level_changes_the_cache_namespace_only_when_set():
    plain = _executor()
    low = _executor(discovery_research_thinking_level="low")
    assert plain._cache_version == compute_cache_version("base-model")
    assert low._cache_version != plain._cache_version
    assert low._compose_cache_version != plain._compose_cache_version
    both = _executor(
        discovery_research_model_name="gemini-3.8-flash",
        discovery_research_thinking_level="low",
    )
    model_only = _executor(discovery_research_model_name="gemini-3.8-flash")
    assert both._cache_version != model_only._cache_version

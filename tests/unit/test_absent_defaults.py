"""storyland-ai-private#34: absence must never pass for an answer.

Each case-(c) site the sweep rewrote gets a test where the subject is ABSENT:
the fallback is logged (a WARNING, so Sentry sees it) and the value it falls
back to stays distinguishable downstream. The classification table is in the
PR body; ADR #44 in docs/ARCHITECTURE.md names the idiom.
"""
from types import SimpleNamespace

import pytest
import structlog

from core import cache_version
from core.types import ExecutorConfig
from plugins.langfuse_plugin import UNKNOWN_AGENT, LangfusePlugin, _pricing_for


class FakeObservation:
    def __init__(self, name=None):
        self.name = name
        self.kwargs = []

    def start_observation(self, **kwargs):
        self.kwargs.append(kwargs)
        return FakeObservation(kwargs.get("name"))

    def update(self, **kwargs):
        pass

    def end(self):
        pass


def _enabled_plugin() -> LangfusePlugin:
    plugin = LangfusePlugin(secret_key=None, public_key=None, host=None)
    plugin.enabled = True
    plugin.client = object()
    plugin._current_trace = FakeObservation("root")
    return plugin


def _warnings(logs, event):
    return [e for e in logs if e["event"] == event and e["log_level"] == "warning"]


# --- core/types.py: ExecutorConfig.from_config -------------------------------------


def _legacy_config(**extra):
    return SimpleNamespace(
        model_name="gemini-test",
        google_api_key="k",
        workflow_timeout=600,
        database_url=None,
        use_database=False,
        langfuse_secret_key=None,
        langfuse_public_key=None,
        langfuse_host=None,
        environment="local",
        **extra,
    )


def test_a_config_without_cache_enabled_logs_the_fallback_by_field_name():
    with structlog.testing.capture_logs() as logs:
        ec = ExecutorConfig.from_config(_legacy_config())
    assert ec.cache_enabled is ExecutorConfig.cache_enabled  # the dataclass default, one source
    missing = {e["field"] for e in _warnings(logs, "executor_config_field_missing")}
    assert "cache_enabled" in missing
    assert "rec_min_results" in missing


def test_a_config_that_has_the_field_is_read_as_is_and_logs_nothing():
    full = {f: getattr(ExecutorConfig, f) for f in (
        "cache_ttl_seconds", "cache_max_entries", "cache_backend", "cache_dir",
        "retry_exp_base", "retry_max_delay", "retry_attempts", "rec_min_results",
        "discovery_research_model_name", "discovery_research_thinking_level",
        "region_name_check", "source_link_max_age_days",
    )}
    with structlog.testing.capture_logs() as logs:
        ec = ExecutorConfig.from_config(_legacy_config(cache_enabled=False, **full))
    assert ec.cache_enabled is False  # a real False is never mistaken for absence
    assert _warnings(logs, "executor_config_field_missing") == []


# --- core/cache_version.py ----------------------------------------------------------


def test_an_unreadable_module_is_logged_and_never_hashes_like_an_empty_one(monkeypatch):
    def boom(name):
        raise ImportError(name)

    monkeypatch.setattr(cache_version.importlib, "import_module", boom)
    with structlog.testing.capture_logs() as logs:
        source = cache_version._module_source("agents.some_prompt_module")
    assert source == cache_version._UNREADABLE
    assert source != ""
    assert _warnings(logs, "cache_version_source_unreadable")[0]["module"] == "agents.some_prompt_module"


def test_an_unreadable_module_changes_the_cache_version(monkeypatch):
    readable = cache_version.compute_cache_version("m", prompt_modules=("core.cache_version",), prompt_data="p")
    monkeypatch.setattr(cache_version.inspect, "getsource", lambda module: (_ for _ in ()).throw(OSError("no source")))
    unreadable = cache_version.compute_cache_version("m", prompt_modules=("core.cache_version",), prompt_data="p")
    # The old '' made this version equal to one computed with the module empty,
    # so an edit to that module could never change it. Now it differs per boot.
    empty = cache_version.compute_cache_version("m", prompt_modules=(), prompt_data="p")
    assert unreadable != readable
    assert unreadable != cache_version.hashlib.sha1("\x00".join(["m", "", "p"]).encode()).hexdigest()[:12]
    assert empty != unreadable


def test_an_unreadable_prompt_hash_is_logged(monkeypatch):
    import agents.prompts as prompts

    monkeypatch.setattr(prompts, "load_prompts", lambda: (_ for _ in ()).throw(FileNotFoundError("v9.json")))
    with structlog.testing.capture_logs() as logs:
        texts = cache_version.FLOW_TEXTS["discovery"]
        assert cache_version._prompt_data(texts, "discovery") == cache_version._UNREADABLE
    assert _warnings(logs, "cache_version_prompt_unreadable")


# --- plugins/langfuse_plugin.py ----------------------------------------------------


@pytest.mark.asyncio
async def test_a_response_without_an_agent_name_is_logged_and_never_counts_as_a_real_agent():
    plugin = LangfusePlugin(secret_key=None, public_key=None, host=None)
    ctx = SimpleNamespace(agent_name=None, _invocation_context=SimpleNamespace(branch="b"))
    response = SimpleNamespace(usage_metadata=None, grounding_metadata=None)
    with structlog.testing.capture_logs() as logs:
        await plugin.after_model_callback(callback_context=ctx, llm_response=response)
    assert _warnings(logs, "search_ledger_agent_name_missing")
    assert plugin._agents_seen == {UNKNOWN_AGENT}
    # An agent really named "unknown" (a valid ADK name) is not this one.
    assert plugin.observed_any(["unknown"]) is False
    assert plugin.unsearched_agents(["unknown"]) == frozenset()
    assert not UNKNOWN_AGENT.isidentifier()


@pytest.mark.asyncio
async def test_an_agent_span_without_a_name_is_logged():
    plugin = _enabled_plugin()
    agent = SimpleNamespace(name="")
    ctx = SimpleNamespace(_invocation_context=SimpleNamespace(branch="b"))
    with structlog.testing.capture_logs() as logs:
        await plugin.before_agent_callback(agent=agent, callback_context=ctx)
    assert _warnings(logs, "langfuse_agent_name_missing")
    assert plugin._current_trace.kwargs[-1]["name"] == "unknown_agent"


@pytest.mark.asyncio
async def test_a_request_without_a_model_is_logged_and_stays_unpriced():
    plugin = _enabled_plugin()
    ctx = SimpleNamespace(_invocation_context=SimpleNamespace(branch="b"))
    with structlog.testing.capture_logs() as logs:
        await plugin.before_model_callback(callback_context=ctx, llm_request=SimpleNamespace(model=None))
    assert _warnings(logs, "langfuse_model_name_missing")
    assert plugin._models[plugin._branch_key(ctx)] == "unknown_model"
    assert _pricing_for("unknown_model") is None


# --- services/session_retention.py ------------------------------------------------


def test_the_cap_evicts_a_session_with_no_timestamp_last_not_first():
    from services.session_retention import _eviction_order

    known_old = SimpleNamespace(last_update_time=100.0)
    known_new = SimpleNamespace(last_update_time=200.0)
    unknown = SimpleNamespace()
    garbage = SimpleNamespace(last_update_time="yesterday")
    order = sorted([unknown, known_new, garbage, known_old], key=_eviction_order)
    assert order[:2] == [known_old, known_new]  # the cap evicts from the front


@pytest.mark.asyncio
async def test_the_cap_keeps_the_session_it_cannot_date():
    from services.session_retention import _prune_inmemory

    deleted = []

    class Store:
        sessions = {"app": {"u": {
            "dated": SimpleNamespace(last_update_time=1.0),
            "undated": SimpleNamespace(),
        }}}

        async def delete_session(self, *, app_name, user_id, session_id):
            deleted.append(session_id)

    await _prune_inmemory(Store(), ttl_seconds=0, max_entries=1)
    assert deleted == ["dated"]


# --- common/logging.py --------------------------------------------------------------


def test_a_mistyped_log_level_is_flagged_not_silently_info():
    import logging

    from common.logging import resolve_log_level

    assert resolve_log_level("warning") == (logging.WARNING, True)
    assert resolve_log_level("WARNNG") == (logging.INFO, False)
    assert resolve_log_level("basicConfig") == (logging.INFO, False)  # getattr(logging, ...) took this

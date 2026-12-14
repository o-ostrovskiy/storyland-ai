"""Datadog backend for TRACE_BACKENDS (common/tracing_datadog.py). No network:
a fake ``ddtrace.llmobs`` stands in for the real SDK."""

import sys
import types

import pytest

from common import trace_backends as tb
from common import tracing_datadog as dd

_DD_ENV = (
    "DD_API_KEY",
    "DD_SITE",
    "DD_LLMOBS_ML_APP",
    "DD_ENV",
    "DD_APM_TRACING_ENABLED",
    "DD_REMOTE_CONFIGURATION_ENABLED",
    "DD_INSTRUMENTATION_TELEMETRY_ENABLED",
)


class _FakeLLMObs:
    enabled = False
    calls: list = []
    env_at_enable: dict = {}

    @classmethod
    def enable(cls, **kwargs):
        cls.calls.append(kwargs)
        cls.env_at_enable = {k: __import__("os").environ.get(k) for k in _DD_ENV}
        cls.enabled = True


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in _DD_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(tb.ENV_VAR, raising=False)
    _FakeLLMObs.enabled = False
    _FakeLLMObs.calls = []
    _FakeLLMObs.env_at_enable = {}
    fake_pkg = types.ModuleType("ddtrace")
    fake_llmobs = types.ModuleType("ddtrace.llmobs")
    fake_llmobs.LLMObs = _FakeLLMObs
    fake_pkg.llmobs = fake_llmobs
    monkeypatch.setitem(sys.modules, "ddtrace", fake_pkg)
    monkeypatch.setitem(sys.modules, "ddtrace.llmobs", fake_llmobs)
    dd._reset_for_tests()
    tb._reset_for_tests()
    yield
    dd._reset_for_tests()
    tb._reset_for_tests()


def test_no_api_key_returns_false_and_starts_nothing():
    assert dd.setup() is False
    assert _FakeLLMObs.calls == []


def test_blank_api_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "   ")
    assert dd.setup() is False
    assert _FakeLLMObs.calls == []


def test_defaults_agentless_site_and_app(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test-key")
    assert dd.setup() is True
    (call,) = _FakeLLMObs.calls
    assert call["agentless_enabled"] is True
    assert call["api_key"] == "test-key"
    assert call["site"] == "datadoghq.com"
    assert call["agent_service"] == "storyland"
    assert call["integrations_enabled"] is True


def test_site_and_app_from_env(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test-key")
    monkeypatch.setenv("DD_SITE", "us5.datadoghq.com")
    monkeypatch.setenv("DD_LLMOBS_ML_APP", "storyland-local")
    monkeypatch.setenv("DD_ENV", "local")
    assert dd.setup() is True
    (call,) = _FakeLLMObs.calls
    assert call["site"] == "us5.datadoghq.com"
    assert call["agent_service"] == "storyland-local"
    assert call["env"] == "local"


def test_idempotent(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test-key")
    assert dd.setup() is True
    assert dd.setup() is True
    assert len(_FakeLLMObs.calls) == 1


def test_llm_obs_only_no_apm_by_default(monkeypatch):
    """APM traces, remote config and ddtrace telemetry are off before ddtrace
    starts, so only LLM Observability data leaves the process."""
    monkeypatch.setenv("DD_API_KEY", "test-key")
    dd.setup()
    assert _FakeLLMObs.env_at_enable["DD_APM_TRACING_ENABLED"] == "false"
    assert _FakeLLMObs.env_at_enable["DD_REMOTE_CONFIGURATION_ENABLED"] == "false"
    assert _FakeLLMObs.env_at_enable["DD_INSTRUMENTATION_TELEMETRY_ENABLED"] == "false"


def test_explicit_env_override_wins(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test-key")
    monkeypatch.setenv("DD_APM_TRACING_ENABLED", "true")
    dd.setup()
    assert _FakeLLMObs.env_at_enable["DD_APM_TRACING_ENABLED"] == "true"


def test_disabled_by_dd_llmobs_enabled_false(monkeypatch):
    """LLMObs.enable() returns quietly when DD_LLMOBS_ENABLED=false; setup says so."""
    monkeypatch.setenv("DD_API_KEY", "test-key")
    monkeypatch.setattr(_FakeLLMObs, "enable", classmethod(lambda cls, **kw: None))
    assert dd.setup() is False


def test_switch_runs_datadog_once(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test-key")
    monkeypatch.setenv(tb.ENV_VAR, "langfuse,datadog")
    assert tb.setup_tracing() == frozenset({"langfuse", "datadog"})
    tb.setup_tracing()
    assert len(_FakeLLMObs.calls) == 1


def test_datadog_alone_without_key_does_not_break_switch(monkeypatch):
    monkeypatch.setenv(tb.ENV_VAR, "datadog")
    assert tb.setup_tracing() == frozenset({"datadog"})
    assert _FakeLLMObs.calls == []


def test_real_ddtrace_leaves_otel_provider_alone():
    """langfuse,datadog must not double-ingest: the real ddtrace LLMObs SDK,
    enabled agentless and patching google_adk/google_genai, does not replace
    the global OTel TracerProvider that Langfuse exports from. Runs in a
    subprocess so the real ddtrace never loads into the test process; the
    writer has no time to send anything before the subprocess exits."""
    import subprocess

    code = (
        "import os\n"
        "os.environ.update(DD_API_KEY='x', DD_LLMOBS_ENABLED='true')\n"
        "from opentelemetry import trace as t\n"
        "from opentelemetry.sdk.trace import TracerProvider\n"
        "p = TracerProvider(); t.set_tracer_provider(p)\n"
        "from common import tracing_datadog as dd\n"
        "assert dd.setup() is True\n"
        "assert t.get_tracer_provider() is p, t.get_tracer_provider()\n"
        "print('ok', flush=True)\n"
        "os._exit(0)  # skip atexit: no flush, nothing leaves the machine\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in __import__("os").environ.items() if not k.startswith("DD_")},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")

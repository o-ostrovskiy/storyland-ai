"""TRACE_BACKENDS switch (common/trace_backends.py)."""

import sys
import types

import pytest

from common import trace_backends as tb
from plugins.langfuse_plugin import LangfusePlugin


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    tb._reset_for_tests()
    monkeypatch.delenv(tb.ENV_VAR, raising=False)
    yield
    tb._reset_for_tests()


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, {"langfuse"}),
        ("", {"langfuse"}),
        ("arize", {"arize"}),
        (" Langfuse , DATADOG ", {"langfuse", "datadog"}),
        ("none", set()),
    ],
)
def test_parse(raw, expected):
    assert tb.parse(raw) == frozenset(expected)


def test_unknown_backend_fails_loudly():
    with pytest.raises(ValueError, match="redis"):
        tb.parse("langfuse,redis")


def test_setup_runs_each_backend_once(monkeypatch):
    calls = []
    fake = types.ModuleType("common.tracing_arize")
    fake.setup = lambda: calls.append("arize") or True
    monkeypatch.setitem(sys.modules, "common.tracing_arize", fake)
    monkeypatch.setenv(tb.ENV_VAR, "arize")

    assert tb.setup_tracing() == {"arize"}
    tb.setup_tracing()
    assert calls == ["arize"]


def test_failing_backend_never_raises(monkeypatch):
    fake = types.ModuleType("common.tracing_datadog")

    def boom():
        raise RuntimeError("no agent")

    fake.setup = boom
    monkeypatch.setitem(sys.modules, "common.tracing_datadog", fake)
    monkeypatch.setenv(tb.ENV_VAR, "datadog")
    assert tb.setup_tracing() == {"datadog"}


def test_plugin_skips_langfuse_client_when_not_chosen(monkeypatch):
    monkeypatch.setenv(tb.ENV_VAR, "none")
    plugin = LangfusePlugin(secret_key="sk", public_key="pk", host="http://x")
    assert plugin.enabled is False
    assert plugin.client is None
    # Stats still work: the executor reads them in every mode.
    assert plugin.get_session_stats()["total_tokens"] == 0

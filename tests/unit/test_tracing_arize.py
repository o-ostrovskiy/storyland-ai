"""Arize backend (common/tracing_arize.py). No network: the exporter's send is
patched out and every provider is a fresh local one."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult

from common import trace_backends as tb
from common import tracing_arize as arize

ENV = ("ARIZE_SPACE_ID", "ARIZE_API_KEY", "ARIZE_PROJECT_NAME", "ARIZE_OTLP_ENDPOINT")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(tb.ENV_VAR, raising=False)
    arize._reset_for_tests()
    tb._reset_for_tests()
    provider = TracerProvider()
    monkeypatch.setattr(tb, "global_sdk_tracer_provider", lambda: provider)
    instrumented = []
    monkeypatch.setattr(arize, "_instrument_adk", lambda p: instrumented.append(p))
    yield SimpleNamespace(provider=provider, instrumented=instrumented)
    if arize._processor is not None:
        arize._processor.shutdown()
    arize._reset_for_tests()
    tb._reset_for_tests()


def _processors(provider):
    return list(provider._active_span_processor._span_processors)


def _keys(monkeypatch):
    monkeypatch.setenv("ARIZE_SPACE_ID", "space-test")
    monkeypatch.setenv("ARIZE_API_KEY", "key-test")


def test_setup_without_keys_returns_false(_fresh):
    assert arize.setup() is False
    assert _processors(_fresh.provider) == []
    assert _fresh.instrumented == []


def test_setup_with_only_one_key_returns_false(_fresh, monkeypatch):
    monkeypatch.setenv("ARIZE_SPACE_ID", "space-test")
    assert arize.setup() is False
    assert _processors(_fresh.provider) == []


def test_setup_with_keys_adds_exactly_one_processor(_fresh, monkeypatch):
    _keys(monkeypatch)
    assert arize.setup() is True
    assert len(_processors(_fresh.provider)) == 1
    assert _fresh.instrumented == [_fresh.provider]
    exporter = _processors(_fresh.provider)[0].span_exporter
    assert exporter._endpoint == arize.DEFAULT_ENDPOINT
    assert exporter._headers == {"arize-space-id": "space-test", "arize-api-key": "key-test"}


def test_setup_is_idempotent(_fresh, monkeypatch):
    _keys(monkeypatch)
    assert arize.setup() is True
    assert arize.setup() is True
    assert len(_processors(_fresh.provider)) == 1


def test_phoenix_endpoint_needs_no_keys(_fresh, monkeypatch):
    monkeypatch.setenv("ARIZE_OTLP_ENDPOINT", "http://localhost:6006/v1/traces")
    assert arize.setup() is True
    exporter = _processors(_fresh.provider)[0].span_exporter
    assert exporter._endpoint == "http://localhost:6006/v1/traces"
    assert exporter._headers == {}


def test_switch_starts_arize_once(_fresh, monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setenv(tb.ENV_VAR, "arize")
    tb.setup_tracing()
    tb.setup_tracing()
    assert len(_processors(_fresh.provider)) == 1


def test_exported_spans_name_the_project(monkeypatch):
    sent = []

    def fake_export(self, spans):
        sent.extend(spans)
        return SpanExportResult.SUCCESS

    monkeypatch.setattr(OTLPSpanExporter, "export", fake_export)
    monkeypatch.setenv("ARIZE_PROJECT_NAME", "storyland-test")
    exporter = arize._project_exporter("storyland-test", endpoint="http://x/v1/traces")
    span = MagicMock(name="span")
    span.resource = Resource({"service.name": "storyland"})
    span.name = "call_llm"

    exporter.export([span])

    assert sent[0].resource.attributes[arize.PROJECT_RESOURCE_KEY] == "storyland-test"
    assert sent[0].resource.attributes["service.name"] == "storyland"
    assert sent[0].name == "call_llm"  # everything else reads through


def _span(scope, attributes):
    return SimpleNamespace(
        instrumentation_scope=SimpleNamespace(name=scope) if scope else None,
        attributes=attributes,
    )


@pytest.mark.parametrize(
    "scope, attributes, kept",
    [
        ("langfuse-sdk", {}, True),  # the plugin's own observations
        ("openinference.instrumentation.google_adk", {"gen_ai.request.model": "g"}, True),
        ("openinference.instrumentation.google_adk", {"openinference.span.kind": "AGENT"}, False),
        ("gcp.vertex.agent", {"gen_ai.operation.name": "invoke_agent"}, True),
        ("some.http.lib", {"http.method": "GET"}, False),
    ],
)
def test_langfuse_filter_drops_arize_only_spans(scope, attributes, kept):
    assert arize.langfuse_span_filter(_span(scope, attributes)) is kept


def test_run_attributes_label_openinference_spans():
    from openinference.instrumentation import get_attributes_from_context

    cm = arize.run_attributes(
        session_id="s-1",
        user_id="u-1",
        metadata={"prompt_version": "v9", "work_kind": "book"},
        tags=["work_kind:book"],
    )
    with cm:
        attrs = dict(get_attributes_from_context())
    assert attrs["session.id"] == "s-1"
    assert attrs["user.id"] == "u-1"
    assert "v9" in attrs["metadata"]
    assert list(attrs["tag.tags"]) == ["work_kind:book"]
    assert dict(get_attributes_from_context()) == {}


@pytest.mark.asyncio
async def test_plugin_labels_arize_spans_for_one_run(monkeypatch):
    from openinference.instrumentation import get_attributes_from_context

    from plugins.langfuse_plugin import LangfusePlugin

    monkeypatch.setenv(tb.ENV_VAR, "arize")  # no keys: setup() returns False
    plugin = LangfusePlugin(secret_key="sk", public_key="pk", host="http://x")
    assert plugin.client is None
    ctx = MagicMock()
    ctx.session.id = "sess-7"
    ctx.user_id = "user-7"
    ctx.session.state = {}

    await plugin.on_user_message_callback(invocation_context=ctx, user_message=None)
    assert dict(get_attributes_from_context())["session.id"] == "sess-7"
    await plugin.after_run_callback(invocation_context=ctx)
    assert dict(get_attributes_from_context()) == {}

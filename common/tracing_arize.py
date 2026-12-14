"""Arize backend for TRACE_BACKENDS (common/trace_backends.py).

``TRACE_BACKENDS=arize`` (or ``langfuse,arize``) sends every run's spans to
Arize AX over OTLP/HTTP. The same code also sends to a self-hosted Arize
Phoenix: point ``ARIZE_OTLP_ENDPOINT`` at its ``/v1/traces`` URL.

Environment:

- ``ARIZE_SPACE_ID``, ``ARIZE_API_KEY``: from the Arize space's settings. Both
  are required for the default Arize endpoint; without them ``setup()`` logs
  and returns False, and the run goes on untraced.
- ``ARIZE_PROJECT_NAME``: the Arize project the traces land in (default
  ``storyland``).
- ``ARIZE_OTLP_ENDPOINT``: default ``https://otlp.arize.com/v1/traces``. A
  self-hosted Phoenix (for example ``http://localhost:6006/v1/traces``) needs
  no keys; any keys that are set are still sent as headers.

What Arize gets: OpenInference spans from
``openinference-instrumentation-google-adk``, so Arize shows each agent, LLM
call and tool call with its tokens, input and output. That instrumentor
replaces ADK's own OTel spans for the whole process, which is why
``langfuse_span_filter()`` below exists for the ``langfuse,arize`` mode.

The run labels LangfusePlugin puts on Langfuse traces (session id, user id,
prompt_version, work_kind, request-source tags) reach Arize through
``run_attributes()``.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

from common.logging import get_logger

logger = get_logger(__name__)

DEFAULT_ENDPOINT = "https://otlp.arize.com/v1/traces"
DEFAULT_PROJECT = "storyland"
#: The resource attribute Arize AX and Phoenix read the project name from.
PROJECT_RESOURCE_KEY = "openinference.project.name"
#: Instrumentation scope prefix of every OpenInference span.
OPENINFERENCE_SCOPE_PREFIX = "openinference"

_lock = threading.Lock()
_processor = None  # the one BatchSpanProcessor this module added, if any


class _ProjectSpan:
    """A finished span seen through a resource that names the Arize project.

    The TracerProvider is shared with Langfuse and whoever creates it first
    fixes its resource, so the project name cannot always go on the provider.
    Each exported span is wrapped instead; everything except ``resource``
    reads through to the real span.
    """

    __slots__ = ("_span", "resource")

    def __init__(self, span: Any, resource: Any) -> None:
        self._span = span
        self.resource = resource

    def __getattr__(self, name: str) -> Any:
        return getattr(self._span, name)


def _project_exporter(project: str, **exporter_kwargs: Any):
    """An OTLP/HTTP span exporter that stamps the project on every span."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource

    project_resource = Resource({PROJECT_RESOURCE_KEY: project})

    class ProjectExporter(OTLPSpanExporter):
        def __init__(self) -> None:
            super().__init__(**exporter_kwargs)
            self._merged: dict[Any, Any] = {}

        def _with_project(self, resource: Any) -> Any:
            merged = self._merged.get(resource)
            if merged is None:
                merged = (resource or Resource({})).merge(project_resource)
                self._merged[resource] = merged
            return merged

        def export(self, spans):
            return super().export(
                [_ProjectSpan(span, self._with_project(span.resource)) for span in spans]
            )

    return ProjectExporter()


def setup() -> bool:
    """Start sending spans to Arize. Returns False, with a log line, if it cannot.

    Idempotent: a second call keeps the first processor and adds nothing.
    """
    global _processor
    space_id = os.environ.get("ARIZE_SPACE_ID", "").strip()
    api_key = os.environ.get("ARIZE_API_KEY", "").strip()
    endpoint = os.environ.get("ARIZE_OTLP_ENDPOINT", "").strip() or DEFAULT_ENDPOINT
    project = os.environ.get("ARIZE_PROJECT_NAME", "").strip() or DEFAULT_PROJECT

    if endpoint == DEFAULT_ENDPOINT and not (space_id and api_key):
        logger.warning(
            "arize_disabled",
            reason="missing_credentials",
            missing=[n for n, v in (("ARIZE_SPACE_ID", space_id), ("ARIZE_API_KEY", api_key)) if not v],
        )
        return False

    with _lock:
        if _processor is not None:
            return True

        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        from common.trace_backends import global_sdk_tracer_provider

        headers = {}
        if space_id:
            headers["arize-space-id"] = space_id
        if api_key:
            headers["arize-api-key"] = api_key

        provider = global_sdk_tracer_provider()
        processor = BatchSpanProcessor(
            _project_exporter(project, endpoint=endpoint, headers=headers)
        )
        provider.add_span_processor(processor)
        _processor = processor

    _instrument_adk(provider)
    logger.info("arize_tracing_started", endpoint=endpoint, project=project)
    return True


def _instrument_adk(provider: Any) -> None:
    """Turn on OpenInference spans for ADK. Without it Arize still gets ADK's
    own OTel spans, only less readable, so a failure here just logs."""
    try:
        from openinference.instrumentation.google_adk import GoogleADKInstrumentor

        instrumentor = GoogleADKInstrumentor()
        if not instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.instrument(tracer_provider=provider)
    except Exception as e:
        logger.warning(
            "arize_adk_instrumentation_failed", error=str(e), error_type=type(e).__name__
        )


def langfuse_span_filter(span: Any) -> bool:
    """Which spans Langfuse keeps when Arize runs in the same process.

    Langfuse's default rule keeps its own spans, any span with a ``gen_ai.*``
    attribute, and every span from a known instrumentor, OpenInference
    included. With Arize on, OpenInference has replaced ADK's spans, so that
    rule would push Arize's agent and chain spans into Langfuse too. This
    keeps only the OpenInference spans that carry ``gen_ai.*`` attributes
    (ADK still writes them onto the ``call_llm`` and tool spans), which is
    what Langfuse took from ADK before.
    """
    from langfuse.span_filter import is_default_export_span, is_genai_span

    scope = getattr(span, "instrumentation_scope", None)
    name = getattr(scope, "name", "") or ""
    if name == OPENINFERENCE_SCOPE_PREFIX or name.startswith(OPENINFERENCE_SCOPE_PREFIX + "."):
        return is_genai_span(span)
    return is_default_export_span(span)


def run_attributes(
    *,
    session_id: Optional[str],
    user_id: Optional[str],
    metadata: dict[str, Any],
    tags: list[str],
):
    """A context manager that puts one run's labels on its Arize spans.

    Every OpenInference span opened inside it carries ``session.id``,
    ``user.id``, ``metadata`` and ``tag.tags``, so Arize can group runs into
    sessions and filter by prompt_version or work_kind. The run's root span
    is already open when the plugin sees the user message, so the labels are
    also written onto it directly. Returns None if OpenInference is missing.
    """
    try:
        from openinference.instrumentation import using_attributes
        from opentelemetry import trace as otel_trace
    except ImportError:
        return None

    try:
        import json

        current = otel_trace.get_current_span()
        if current.is_recording():
            if session_id:
                current.set_attribute("session.id", session_id)
            if user_id:
                current.set_attribute("user.id", user_id)
            current.set_attribute("metadata", json.dumps(metadata, default=str))
            current.set_attribute("tag.tags", list(tags))
    except Exception as e:  # labels are a nicety; never break a run
        logger.debug("arize_root_labels_failed", error=str(e))

    return using_attributes(
        session_id=session_id or "",
        user_id=user_id or "",
        metadata=metadata,
        tags=list(tags),
    )


def _reset_for_tests() -> None:
    global _processor
    with _lock:
        _processor = None

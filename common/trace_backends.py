"""Where agent traces go: the TRACE_BACKENDS switch.

Olga, 2026-12-14: Langfuse hit its free-tier limit, and she wants to try
Arize and Datadog next to it without deleting the Langfuse code, so she can
switch back with one setting.

``TRACE_BACKENDS`` is a comma-separated list:

- ``langfuse`` (the default when unset): today's behavior, unchanged.
- ``arize``, ``datadog``: each sends traces to that tool as well.
- ``none``: no trace leaves the process.

Examples: ``TRACE_BACKENDS=arize`` (Arize only),
``TRACE_BACKENDS=langfuse,datadog`` (both at once).

``LangfusePlugin`` runs in every mode, because the executor reads its token
totals, cost and search-receipt ledger. Leaving ``langfuse`` out only stops it
from creating a Langfuse client, the same path as a deploy without Langfuse
keys.

Each non-Langfuse backend lives in its own module, ``common/tracing_<name>.py``,
with a ``setup() -> bool`` function. ``setup_tracing()`` imports and runs it
once per process. A missing module or a failing setup logs a warning and never
stops a run: tracing must not break a journey.
"""

from __future__ import annotations

import importlib
import os
import threading

from common.logging import get_logger

logger = get_logger(__name__)

ENV_VAR = "TRACE_BACKENDS"
DEFAULT = "langfuse"
LANGFUSE = "langfuse"
ARIZE = "arize"
DATADOG = "datadog"
KNOWN = frozenset({LANGFUSE, ARIZE, DATADOG})

#: Backend name -> module that holds its ``setup()``. Langfuse has none: the
#: plugin builds its own client.
_SETUP_MODULES = {
    ARIZE: "common.tracing_arize",
    DATADOG: "common.tracing_datadog",
}

_lock = threading.Lock()
_done: set[str] = set()


def parse(raw: str | None) -> frozenset[str]:
    """Read a TRACE_BACKENDS value. Unset or blank means the default.

    An unknown name raises ValueError, so a typo fails loudly instead of
    silently turning tracing off.
    """
    if raw is None or not raw.strip():
        raw = DEFAULT
    names = {part.strip().lower() for part in raw.split(",") if part.strip()}
    if names == {"none"}:
        return frozenset()
    unknown = names - KNOWN
    if unknown:
        raise ValueError(
            f"{ENV_VAR} has unknown backend(s) {sorted(unknown)}; "
            f"use any of {sorted(KNOWN)} or 'none'"
        )
    return frozenset(names)


def trace_backends() -> frozenset[str]:
    """The backends this process sends traces to, read from the environment."""
    return parse(os.environ.get(ENV_VAR))


def langfuse_enabled() -> bool:
    return LANGFUSE in trace_backends()


def setup_tracing() -> frozenset[str]:
    """Start every non-Langfuse backend in TRACE_BACKENDS, once per process.

    Safe to call many times (each LangfusePlugin calls it). Returns the
    backends that are running.
    """
    try:
        wanted = trace_backends()
    except ValueError as e:
        logger.warning("trace_backends_invalid", error=str(e))
        return frozenset()
    with _lock:
        for name in sorted(wanted - {LANGFUSE} - _done):
            _done.add(name)  # one attempt per process, even if it fails
            try:
                module = importlib.import_module(_SETUP_MODULES[name])
                started = bool(module.setup())
            except Exception as e:  # never break a run over tracing
                logger.warning(
                    "trace_backend_setup_failed",
                    backend=name,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                continue
            logger.info("trace_backend_started" if started else "trace_backend_skipped", backend=name)
    return wanted


def global_sdk_tracer_provider():
    """The process-wide OpenTelemetry SDK TracerProvider, created if missing.

    Langfuse (v4) and any OTLP backend share this one provider: whoever comes
    first creates it, the other adds its span processor to it. Langfuse does
    the same check in its resource manager.
    """
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider

    provider = otel_trace.get_tracer_provider()
    if isinstance(provider, otel_trace.ProxyTracerProvider):
        provider = TracerProvider()
        otel_trace.set_tracer_provider(provider)
    return provider


def _reset_for_tests() -> None:
    with _lock:
        _done.clear()

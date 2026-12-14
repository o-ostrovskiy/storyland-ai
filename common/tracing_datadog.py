"""Datadog LLM Observability backend for TRACE_BACKENDS (``datadog``).

Olga, 2026-12-14: Langfuse hit its free-tier limit, so she is trying Arize and
Datadog next to it. ``common/trace_backends.py`` calls ``setup()`` once per
process when ``TRACE_BACKENDS`` lists ``datadog``.

How it works: ``ddtrace``'s LLM Observability SDK in agentless mode. It sends
spans straight to Datadog's intake over HTTPS with ``DD_API_KEY``, so prod
needs no Datadog Agent container next to the app on the small Lightsail box.
ddtrace's own ``google_adk`` and ``google_genai`` integrations patch the ADK
Runner, tool calls and Gemini calls, so Datadog shows the agent tree, every
LLM call with its tokens and its input and output, and every tool call.

Environment:

- ``DD_API_KEY`` (required): without it ``setup()`` logs and returns False.
- ``DD_SITE`` (default ``datadoghq.com``): the account's Datadog site, for
  example ``us5.datadoghq.com`` or ``datadoghq.eu``.
- ``DD_LLMOBS_ML_APP`` (default ``storyland``): the app name traces are
  grouped under in LLM Observability.
- ``DD_ENV`` (optional): an ``env`` tag, for example ``local`` or ``prod``.

What it deliberately does not do:

- It sends LLM Observability data only. ``DD_APM_TRACING_ENABLED`` defaults to
  false here, so ddtrace does not also ship APM traces (a separate, billed
  product). Remote configuration and ddtrace's own telemetry are off by
  default for the same reason. Set any of these env vars to override.
- It does not touch OpenTelemetry. ddtrace keeps its own tracer and leaves the
  global OTel TracerProvider alone (``DD_TRACE_OTEL_ENABLED`` stays unset), so
  in ``langfuse,datadog`` mode Langfuse receives exactly the spans it gets in
  ``langfuse`` mode, with nothing from Datadog added to it.
"""

from __future__ import annotations

import os
import threading

from common.logging import get_logger

logger = get_logger(__name__)

DEFAULT_SITE = "datadoghq.com"
DEFAULT_ML_APP = "storyland"

#: Set before ddtrace is imported, because ddtrace reads them at import time.
#: setdefault: an explicit value in the environment always wins.
_QUIET_DEFAULTS = {
    # LLMOBS_AGENTLESS export: LLM Observability events only, no APM traces.
    "DD_APM_TRACING_ENABLED": "false",
    "DD_REMOTE_CONFIGURATION_ENABLED": "false",
    "DD_INSTRUMENTATION_TELEMETRY_ENABLED": "false",
}

_lock = threading.Lock()
_started = False


def setup() -> bool:
    """Start Datadog LLM Observability, agentless. True once it is running.

    Idempotent: a second call returns the first call's success without
    starting anything again. Never raises for a missing key; the caller logs
    any other exception and carries on without Datadog.
    """
    global _started
    with _lock:
        if _started:
            return True

        api_key = (os.environ.get("DD_API_KEY") or "").strip()
        if not api_key:
            logger.info("datadog_tracing_skipped", reason="missing DD_API_KEY")
            return False
        site = (os.environ.get("DD_SITE") or "").strip() or DEFAULT_SITE
        ml_app = (os.environ.get("DD_LLMOBS_ML_APP") or "").strip() or DEFAULT_ML_APP

        for name, value in _QUIET_DEFAULTS.items():
            os.environ.setdefault(name, value)

        from ddtrace.llmobs import LLMObs

        LLMObs.enable(
            agent_service=ml_app,
            agentless_enabled=True,
            api_key=api_key,
            site=site,
            env=(os.environ.get("DD_ENV") or "").strip() or None,
            integrations_enabled=True,  # patches google_adk and google_genai
        )
        if not LLMObs.enabled:
            # enable() returns quietly when DD_LLMOBS_ENABLED=false.
            logger.info("datadog_tracing_skipped", reason="LLMObs did not enable (DD_LLMOBS_ENABLED=false?)")
            return False

        _started = True
        logger.info("datadog_tracing_started", site=site, ml_app=ml_app, mode="llmobs_agentless")
        return True


def _reset_for_tests() -> None:
    global _started
    with _lock:
        _started = False

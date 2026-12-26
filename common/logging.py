"""
Logging utilities for StoryLand AI.

Logging Levels:
    - DEBUG: Full LLM prompts, detailed troubleshooting
    - INFO: Agent lifecycle, tool execution
    - WARNING: Potential issues
    - ERROR: Critical failures
"""

import logging
import os
import sys

import structlog

# Attribute keys safe to forward to Sentry Logs. ALLOWLIST, deliberately:
# info/warning logs carry user-supplied content (book titles/authors,
# local-atmosphere locations, place queries) and occasionally infra values
# (connection strings) — the same classes of data api/sentry.py refuses to
# attach to events (send_default_pii=False, max_request_body_size="never").
# Unknown keys are DROPPED and recorded in `redacted_keys`, so a new log
# site can never leak by default; extend this set only with keys that are
# provably not user content or secrets.
_SENTRY_SAFE_LOG_ATTR_KEYS = frozenset(
    {
        "level",
        "timestamp",
        "job_id",
        "phase",
        "step",
        "reason",
        "type",
        "backend",
        "count",
        "num_regions",
        "results",
        "floor",
        "attempts",
        "status",
        "error_type",
        "compose_error_kind",
        "ttl_seconds",
        "max_entries",
        "interval_seconds",
        "persistent",
        "environment",
        "traces_sample_rate",
        "logs_enabled",
        "metrics_enabled",
        # Search-grounding observability. All derived, never user content:
        # agent/model names come from a fixed in-code vocabulary, the rest are
        # counts and result hostnames. The search QUERIES are deliberately
        # absent — they embed the user-supplied book title.
        "agent",
        # Plural sibling of "agent": discovery_unverified_payloads names the
        # researchers that skipped the search, and that offender list IS the
        # event's actionable payload -- dropped, the Sentry log says only
        # redacted_keys=agents and nobody can tell which researcher it was.
        # Same fixed in-code vocabulary as "agent"; never user content.
        "agents",
        "model",
        "query_count",
        "source_count",
        "source_hosts",
        "grounded",
        "total",
        "kind",
        "captured_chars",
        # Composer truncation diagnostics (ai-private#33, ADR #29): an SDK
        # finish-reason enum name, the generated text's length and the retry
        # attempt number. Never user content.
        "finish_reason",
        "output_length",
        "attempt",
        # SSE abandonment (sse_stream_abandoned, api/streaming.py): the route
        # name, the last SSE event type sent, booleans and counts. All fixed
        # in-code vocabulary or numbers, never user content.
        "flow",
        "last_event",
        "result_sent",
        "events_sent",
        "elapsed_s",
    }
)


def _sentry_attributes(event_dict: dict) -> dict:
    """The log fields that may leave the process, plus the NAMES of the others.

    One filter for both paths (ai-private#18). The error path used to forward
    every field, and nearly every error site passes ``error=str(e)``: text that can
    hold a keyed URL or what a reader typed.
    """
    attributes = {k: v for k, v in event_dict.items() if k in _SENTRY_SAFE_LOG_ATTR_KEYS}
    redacted = sorted(k for k in event_dict if k != "event" and k not in _SENTRY_SAFE_LOG_ATTR_KEYS)
    if redacted:
        attributes["redacted_keys"] = ",".join(redacted)
    return attributes


def _sentry_error_processor(logger, method_name, event_dict):
    """
    Forward structlog events to Sentry: error/critical as EVENTS (alerting),
    info/warning as Sentry LOGS (searchable), debug local-only. Every
    non-debug event is also counted as the `log.events` metric with
    {event, level} attributes — event names are a fixed vocabulary in code,
    so cardinality is bounded and timeouts / cache hits / workflow failures
    become chartable without per-site instrumentation.

    structlog here uses PrintLoggerFactory (straight to stdout), so the Sentry
    SDK's stdlib logging integration never sees these events — without this
    processor, handled workflow failures (caught + logger.error + streamed as
    a WorkflowError) would stay docker-log-only. When called inside an except
    block the live exception is captured with its traceback; otherwise the
    event message is captured. Every capture_*/logger call is a no-op unless
    init_sentry() actually initialized the SDK (no SENTRY_DSN → no client),
    so local dev and CI still never report.
    """
    if method_name in ("error", "critical", "exception"):
        import sentry_sdk

        exc = sys.exc_info()[1]
        extras = _sentry_attributes(event_dict)
        if exc is not None:
            # `error` stays here, so the report always says what kind it was.
            extras.setdefault("error_type", type(exc).__name__)
        with sentry_sdk.new_scope() as scope:
            scope.set_context("structlog", extras)
            if exc is not None:
                sentry_sdk.capture_exception(exc)
            else:
                level = "critical" if method_name == "critical" else "error"
                sentry_sdk.capture_message(str(event_dict.get("event")), level=level)
    elif method_name in ("info", "warning"):
        # Ship info/warning to Sentry Logs (searchable, no alerting). Same
        # PrintLoggerFactory rationale as above; no-op unless init_sentry ran
        # with enable_logs. DEBUG stays local-only by design — full LLM
        # prompts can appear at that level.
        from sentry_sdk import logger as sentry_logger

        attributes = _sentry_attributes(event_dict)
        log_fn = sentry_logger.info if method_name == "info" else sentry_logger.warning
        log_fn(str(event_dict.get("event")), attributes=attributes)

    if method_name != "debug":
        from sentry_sdk import metrics

        metrics.count(
            "log.events",
            1,
            attributes={
                "event": str(event_dict.get("event")),
                "level": method_name,
            },
        )
    return event_dict


# ADK module loggers for fine-grained control
ADK_LOGGERS = [
    "google.adk",
    "google.adk.agents",
    "google.adk.runners",
    "google.adk.tools",
]


def _renderer():
    """JSON lines in production (machine-readable, no ANSI colour codes), console
    text everywhere else (ai-private#78). Same ENVIRONMENT variable as the Sentry
    environment tag (api/sentry.py)."""
    if os.getenv("ENVIRONMENT", "").strip().lower() == "production":
        return structlog.processors.JSONRenderer()
    return structlog.dev.ConsoleRenderer(colors=True)


_LEVEL_NAMES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def resolve_log_level(level: str) -> tuple[int, bool]:
    """``(numeric level, whether the name was known)``.

    storyland-ai-private#34: this was ``getattr(logging, level.upper(),
    logging.INFO)``, so a mistyped LOG_LEVEL silently became INFO (and any
    ``logging`` attribute, such as ``basicConfig``, was accepted as a level).
    Unknown names still fall back to INFO, and ``configure_logging`` says so.
    """
    name = (level or "").strip().upper()
    if name in _LEVEL_NAMES:
        return getattr(logging, name), True
    return logging.INFO, False


def configure_logging(level: str = "INFO", enable_adk_debug: bool = False) -> None:
    """
    Configure logging for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        enable_adk_debug: Enable DEBUG for ADK internal loggers
    """
    log_level, known = resolve_log_level(level)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    adk_level = logging.DEBUG if enable_adk_debug else log_level
    for logger_name in ADK_LOGGERS:
        logging.getLogger(logger_name).setLevel(adk_level)

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            _sentry_error_processor,
            _renderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    if not known:
        structlog.get_logger(__name__).warning("log_level_unknown", configured=level[:20], using="INFO")


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Get a structured logger.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Structured logger instance
    """
    return structlog.get_logger(name)


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a standard Python logger (backwards compatible).
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger

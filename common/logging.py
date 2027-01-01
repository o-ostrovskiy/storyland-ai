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

# Attribute keys that may be forwarded to Sentry. This is an allowlist because
# logs carry user-supplied content (book titles, authors, locations, place
# queries) and sometimes infra values (connection strings). Unknown keys are
# dropped and named in `redacted_keys`, so a new log site cannot leak by
# default. Add a key only when it can never hold user content or a secret.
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
        # Search grounding: agent and model names from a fixed in-code
        # vocabulary, counts and result hostnames. The search queries are
        # absent because they embed the user-supplied book title.
        "agent",
        # discovery_unverified_payloads names the researchers that skipped the
        # search; same fixed vocabulary as "agent".
        "agents",
        "model",
        "query_count",
        "source_count",
        "source_hosts",
        "grounded",
        "total",
        "kind",
        "captured_chars",
        # Composer truncation (ai-private#33): an SDK finish-reason enum name,
        # the generated text's length and the retry attempt number.
        "finish_reason",
        "output_length",
        "attempt",
        # SSE abandonment (sse_stream_abandoned, api/streaming.py): the route
        # name, the last SSE event type sent, booleans and counts.
        "flow",
        "last_event",
        "result_sent",
        "events_sent",
        "elapsed_s",
    }
)


def _sentry_attributes(event_dict: dict) -> dict:
    """The log fields that may leave the process, plus the names of the others.

    One filter for both the log path and the error path (ai-private#18):
    nearly every error site passes ``error=str(e)``, text that can hold a keyed
    URL or what a reader typed.
    """
    attributes = {k: v for k, v in event_dict.items() if k in _SENTRY_SAFE_LOG_ATTR_KEYS}
    redacted = sorted(k for k in event_dict if k != "event" and k not in _SENTRY_SAFE_LOG_ATTR_KEYS)
    if redacted:
        attributes["redacted_keys"] = ",".join(redacted)
    return attributes


def _sentry_error_processor(logger, method_name, event_dict):
    """
    Forward structlog events to Sentry: error/critical as events (alerting),
    info/warning as Sentry Logs (searchable), debug stays local. Every
    non-debug event is also counted as the `log.events` metric with
    {event, level} attributes; event names are a fixed vocabulary in code, so
    cardinality is bounded.

    structlog here uses PrintLoggerFactory (straight to stdout), so the Sentry
    SDK's stdlib logging integration never sees these events. Inside an except
    block the live exception is captured with its traceback; otherwise the
    event message is captured. Every call is a no-op unless init_sentry()
    initialized the SDK, so local dev and CI never report.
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
        # No-op unless init_sentry ran with enable_logs. DEBUG stays local
        # because full LLM prompts can appear at that level.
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

    Only the five standard names are levels (storyland-ai-private#34). An
    unknown name falls back to INFO, and ``configure_logging`` warns about it.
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

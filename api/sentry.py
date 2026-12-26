"""
Env-gated Sentry initialization for the API service.

Error tracking only by default: unhandled exceptions become Sentry events via
the FastAPI integration, and handled workflow failures reach Sentry through
the structlog processor in common.logging (structlog prints straight to
stdout here, so the SDK's stdlib logging integration alone would never see
them; stdlib loggers — ADK, google libs — still feed breadcrumbs/events the
normal way). Request bodies are never attached (max_request_body_size:
send_default_pii=False does not cover them, and ours carry book titles,
taste context, and lat/lng). Performance tracing is OFF by default —
agent runs are already traced in Langfuse, so Sentry transactions would
duplicate that spend; opt in per-environment via SENTRY_TRACES_SAMPLE_RATE.

The DSN is deliberately NOT in this (public) repo or in config defaults:
set SENTRY_DSN in the environment (.env.prod on the box, plus the service's
`environment:` block in the deploy compose file — a var absent from that
block never reaches the container). No DSN means Sentry stays fully off,
so local dev and CI never report.

Environment variables:
    SENTRY_DSN                  enable switch; empty/absent = disabled
    SENTRY_ENABLE_LOGS          "true"/"false", default true — ship INFO+
                                logs to Sentry Logs (searchable, alertable)
    SENTRY_ENABLE_METRICS       "true"/"false", default true — emit metrics;
                                every structlog event is auto-counted as
                                `log.events` {event, level}, so timeouts,
                                cache hits, and workflow failures are
                                chartable without per-site instrumentation
    SENTRY_TRACES_SAMPLE_RATE   0.0-1.0, default 0.0 (errors only)
    SENTRY_PROFILE_SESSION_SAMPLE_RATE
                                0.0-1.0, default 0.0 (off) — share of
                                processes that run Sentry's continuous
                                profiler. Profiling runs only while a trace
                                is active (profile_lifecycle="trace"), so it
                                needs SENTRY_TRACES_SAMPLE_RATE > 0 and bills
                                profile hours only while requests run.
                                Profiles hold stack frames (function and file
                                names), never local variables or bodies.
    ENVIRONMENT                 reused as the Sentry environment tag
    SENTRY_RELEASE              release tag (read by the SDK itself); the
                                deploy tooling sets it to the deployed git
                                SHA so Sentry can pin "first seen in
                                release X" and auto-resolve on new deploys

Logging examples (what reaches Sentry, and how):

    from common.logging import get_logger
    logger = get_logger(__name__)

    # -> Sentry Logs entry (level info), with job_id/phase as attributes
    logger.info("discovery_started", job_id=job_id, phase="discovery")

    # -> Sentry Logs entry (level warn)
    logger.warning("book_search_thin", results=1, floor=3)

    # -> Sentry EVENT (alerting): inside an except block the live
    #    exception + traceback is captured, structlog kvs attached
    logger.error("workflow_failed", job_id=job_id, phase=phase)

    # debug stays local-only by design (LLM prompts can appear there)

Metrics examples (for NEW call sites; existing log events are counted
automatically as `log.events` by the structlog bridge):

    from sentry_sdk import metrics

    # counter — how often something happens
    metrics.count("discovery.cache.hit", 1, attributes={"backend": "disk"})

    # distribution — spread of a measured value (p50/p95 in Sentry)
    metrics.distribution("workflow.discover.duration", elapsed_s, unit="second")

    # gauge — current level of something
    metrics.gauge("sessions.active", n)

Stdlib loggers (google-adk, urllib3, ...) flow via the SDK's logging
integration automatically; the structlog bridge in common.logging covers
our own loggers, which bypass stdlib entirely (PrintLoggerFactory).
"""

import os
import re

from common.logging import get_logger

logger = get_logger(__name__)


# Everything from '?' up to whitespace or a closing quote — URL query strings
# in access lines and any other URL-bearing stdlib log reaching Sentry Logs.
_URL_QUERY_RE = re.compile(r"\?[^\s\"]*")

# Span/trace attribute keys whose VALUE is a bare query string with no
# leading '?' (MYS-551, ai twin of the gateway defect): sentry-sdk's HTTPX
# integration stores span.data['http.query'] = 'q=<user search>'. The
# '?'-heuristic below can never fire on those values, so the KEY is dropped
# outright. Matches http.query / url.query / query_string style names.
_QUERY_KEY_RE = re.compile(r"(^|[._])query($|[._])", re.IGNORECASE)


# Header names that never reach Sentry (ai-private#77). send_default_pii=False
# drops only the SDK's fixed list (authorization, cookie, x-forwarded-for,
# x-real-ip) and the SDK's EventScrubber matches WHOLE key names, so the
# gateway's x-internal-secret (INTERNAL_API_SECRET) and x-user-id rode every
# backend-forwarded transaction in clear. Any name containing one of these
# words is dropped, plus x-user-id by name (it holds no such word).
_SENSITIVE_HEADER_RE = re.compile(r"secret|token|key|auth|session|cookie", re.IGNORECASE)
_DROPPED_HEADER_NAMES = frozenset({"x-user-id"})
# OTel-style span/trace attributes that carry one header each.
_HEADER_ATTR_RE = re.compile(r"^http\.(?:request|response)\.header\.(.+)$", re.IGNORECASE)


def _is_sensitive_header(name) -> bool:
    return isinstance(name, str) and (
        name.lower() in _DROPPED_HEADER_NAMES or bool(_SENSITIVE_HEADER_RE.search(name))
    )


def _scrub_headers(headers):
    """Drop sensitive header names from a dict or a [name, value] pair list."""
    if isinstance(headers, dict):
        for name in list(headers):
            if _is_sensitive_header(name):
                del headers[name]
        return headers
    if isinstance(headers, list):
        return [
            pair
            for pair in headers
            if not (isinstance(pair, (list, tuple)) and pair and _is_sensitive_header(pair[0]))
        ]
    return headers


def _scrub_data_record(data):
    """
    Scrub one span/trace attribute dict in place (MYS-551): query-named keys
    are DELETED (their whole value is the query — nothing to strip back to),
    every other string value loses any '?' tail. Same two rules as the
    gateway (storyland-services#127) and the frontend (storyland-web#310).
    """
    for key, value in list(data.items()):
        header = _HEADER_ATTR_RE.match(key) if isinstance(key, str) else None
        if _QUERY_KEY_RE.search(key) or (header and _is_sensitive_header(header.group(1))):
            del data[key]
        elif isinstance(value, str) and "?" in value:
            data[key] = _URL_QUERY_RE.sub("", value)


def _scrub_texts(node):
    """``node`` with the '?' tail cut from every string in it, at any depth."""
    if isinstance(node, dict):
        return {key: _scrub_texts(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_scrub_texts(value) for value in node]
    return _URL_QUERY_RE.sub("", node) if isinstance(node, str) and "?" in node else node


def _drop_health_probe_logs(log, hint):
    """
    before_send_log filter, two jobs (parity with the backend gateway —
    Codex on storyland-services#92):

    1. DROP the docker healthcheck's uvicorn access-log lines
       ('GET /api/v1/health ... 200') — every 30s, pure noise; the
       healthcheck's FAILURE signal is the container going unhealthy.
    2. SCRUB URL query strings from bodies and string attributes: stdlib
       records (uvicorn.access etc.) bypass the structlog allowlist and can
       carry request paths WITH query. Fail-safe: any '?' tail is stripped.
    """
    body = log.get("body") or ""
    if "/api/v1/health" in body:
        return None
    if "?" in body:
        log["body"] = _URL_QUERY_RE.sub("", body)
    attributes = log.get("attributes") or {}
    for key, value in list(attributes.items()):
        if isinstance(value, str) and "?" in value:
            attributes[key] = _URL_QUERY_RE.sub("", value)
    return log


def _scrub_event(event, hint):
    """
    before_send: strip URL query strings from error EVENTS (request.url,
    stdlib logentry message/params) — these bypass the log-path scrub.
    Parity with the backend gateway (storyland-services#92). Also drops
    sensitive request header names (ai-private#77) from errors and, as
    before_send_transaction, from transactions.
    """
    request = event.get("request")
    if request:
        url = request.get("url")
        if isinstance(url, str) and "?" in url:
            request["url"] = _URL_QUERY_RE.sub("", url)
        request.pop("query_string", None)
        if "headers" in request:
            request["headers"] = _scrub_headers(request["headers"])
    logentry = event.get("logentry")
    if logentry:
        for key in ("message", "formatted"):
            value = logentry.get(key)
            if isinstance(value, str) and "?" in value:
                logentry[key] = _URL_QUERY_RE.sub("", value)
        params = logentry.get("params")
        if isinstance(params, (list, tuple)):
            logentry["params"] = [
                _URL_QUERY_RE.sub("", p) if isinstance(p, str) and "?" in p else p
                for p in params
            ]
        elif isinstance(params, dict):
            # Mapping-style formatting: logger.error("%(url)s", {"url": …})
            for key, value in list(params.items()):
                if isinstance(value, str) and "?" in value:
                    params[key] = _URL_QUERY_RE.sub("", value)
    # stdlib records with extra={"url": …} land on event["extra"].
    extra = event.get("extra")
    if isinstance(extra, dict):
        for key, value in list(extra.items()):
            if isinstance(value, str) and "?" in value:
                extra[key] = _URL_QUERY_RE.sub("", value)
    # Transaction spans (before_send_transaction path): HTTP-client spans
    # record outbound URLs with query strings in description/data.
    spans = event.get("spans")
    if isinstance(spans, list):
        for span in spans:
            if not isinstance(span, dict):
                continue
            description = span.get("description")
            if isinstance(description, str) and "?" in description:
                span["description"] = _URL_QUERY_RE.sub("", description)
            data = span.get("data")
            if isinstance(data, dict):
                _scrub_data_record(data)
    # The ROOT span's attributes are serialized separately, as
    # contexts.trace.data — same record shape, same rules (parity with the
    # gateway's MYS-551 fix and storyland-web#310 round 2).
    contexts = event.get("contexts")
    if isinstance(contexts, dict):
        trace = contexts.get("trace")
        if isinstance(trace, dict):
            trace_data = trace.get("data")
            if isinstance(trace_data, dict):
                _scrub_data_record(trace_data)
        # Every other context too (ai-private#18): the structlog bridge writes
        # its fields into one, and so may an SDK integration.
        event["contexts"] = _scrub_texts(contexts)
    # An exception's own message can hold the URL that failed, key included.
    exception = event.get("exception")
    for item in (exception.get("values") or []) if isinstance(exception, dict) else []:
        if isinstance(item, dict) and "value" in item:
            item["value"] = _scrub_texts(item["value"])
    return event


def _scrub_breadcrumb(crumb, hint):
    """
    before_breadcrumb: scrub stdlib-record crumbs (message + string data);
    DROP health-probe lines entirely — at one every 30s they can fill the
    100-crumb buffer in a quiet container and evict real pre-error context.
    """
    message = crumb.get("message")
    if isinstance(message, str):
        if "/api/v1/health" in message:
            return None
        if "?" in message:
            crumb["message"] = _URL_QUERY_RE.sub("", message)
    # Same record rules as span data (ai-private#74): the HTTPX integration's
    # breadcrumbs carry data['http.query'] as a bare query the '?'-rule alone
    # never fires on, and every later error event ships those crumbs. Found by
    # the scrub backstop test (tests/unit/test_sentry_scrub_backstop.py).
    data = crumb.get("data")
    if isinstance(data, dict):
        _scrub_data_record(data)
    return crumb


def init_sentry() -> bool:
    """
    Initialize the Sentry SDK if SENTRY_DSN is set.

    Returns:
        True if Sentry was initialized, False if disabled (no DSN).

    Raises:
        ValueError: on a malformed SENTRY_TRACES_SAMPLE_RATE — fail loudly
            at boot like the rest of config loading, never silently sample.
    """
    dsn = (os.getenv("SENTRY_DSN") or "").strip()
    if not dsn:
        logger.info("sentry_disabled", reason="SENTRY_DSN not set")
        return False

    traces_sample_rate = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE") or "0.0")
    profile_rate = float(os.getenv("SENTRY_PROFILE_SESSION_SAMPLE_RATE") or "0.0")
    if not 0.0 <= profile_rate <= 1.0:
        raise ValueError(f"SENTRY_PROFILE_SESSION_SAMPLE_RATE must be 0.0-1.0, got {profile_rate}")
    # Off = the keys are not passed at all, so the SDK's profiler never loads.
    profiling = (
        {"profile_session_sample_rate": profile_rate, "profile_lifecycle": "trace"}
        if profile_rate > 0
        else {}
    )
    environment = os.getenv("ENVIRONMENT", "local")
    # Default ON when Sentry itself is on: log volume at current traffic is
    # tiny and searchable prod logs are the point. Kill switches, not opt-ins.
    enable_logs = (os.getenv("SENTRY_ENABLE_LOGS") or "true").lower() == "true"
    enable_metrics = (os.getenv("SENTRY_ENABLE_METRICS") or "true").lower() == "true"

    # Imported lazily so the module can be imported (and the disabled path
    # unit-tested) even if the SDK were ever absent from a local env.
    import sentry_sdk

    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        # None (not 0.0) when tracing is off: with 0.0 the SDK still honors
        # inbound sentry-trace headers and can emit transactions, which skip
        # every error/log scrubber. before_send_transaction covers opt-in.
        traces_sample_rate=traces_sample_rate if traces_sample_rate > 0 else None,
        before_send_transaction=_scrub_event,
        # No IPs/cookies and only the SDK's fixed sensitive-header list: events
        # built from a request DO carry request.headers, so _scrub_event drops
        # the rest (x-internal-secret, x-user-id, any *secret/token/key/auth/
        # session/cookie* name; ai-private#77). User prompts already live in
        # Langfuse traces under access control; Sentry only needs the error.
        send_default_pii=False,
        # send_default_pii=False does NOT cover request bodies — the SDK
        # default ("medium") uploads small failing-request bodies, which here
        # carry book titles, taste context, and local-atmosphere lat/lng.
        max_request_body_size="never",
        # Nor does it cover failing-frame LOCALS (SDK default True) — which
        # here hold user prompts, taste context, and request models. Same
        # hardening as the backend gateway (Codex on storyland-services#92).
        include_local_variables=False,
        # Sentry Logs: stdlib INFO+ records ship automatically; our structlog
        # events ship via the bridge in common.logging (structlog bypasses
        # stdlib, so without the bridge nothing of ours would appear).
        enable_logs=enable_logs,
        before_send_log=_drop_health_probe_logs,
        before_send=_scrub_event,
        before_breadcrumb=_scrub_breadcrumb,
        # Metrics: every structlog event is auto-counted (`log.events`) by the
        # bridge in common.logging; new call sites can use sentry_sdk.metrics
        # directly (examples in the module docstring).
        enable_metrics=enable_metrics,
        **profiling,
    )
    logger.info(
        "sentry_enabled",
        environment=environment,
        traces_sample_rate=traces_sample_rate,
        profile_session_sample_rate=profile_rate,
        logs_enabled=enable_logs,
        metrics_enabled=enable_metrics,
    )
    return True

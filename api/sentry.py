"""
Sentry initialization for the API service, switched on by SENTRY_DSN.

What reaches Sentry:
- Unhandled exceptions, through the FastAPI integration.
- Our structlog events, through the bridge in common.logging (structlog
  prints straight to stdout, so the SDK's stdlib logging integration never
  sees them): error/critical become events, info/warning become Sentry Logs,
  debug stays local because LLM prompts can appear there.
- Stdlib loggers (google-adk, urllib3, ...), through the SDK's logging
  integration.

Request bodies are never attached: send_default_pii=False does not cover
them, and ours carry book titles, taste context and lat/lng. Performance
tracing is off by default because agent runs are already traced in Langfuse.

The DSN is not in this public repo or in config defaults. Set SENTRY_DSN in
the environment (.env.prod on the box, plus the service's `environment:`
block in the deploy compose file; a variable absent from that block never
reaches the container). No DSN means Sentry stays off, so local dev and CI
never report.

Environment variables (defaults and details in README.md):
    SENTRY_DSN                  enable switch; empty or absent = disabled
    SENTRY_ENABLE_LOGS          default true; ship INFO+ logs to Sentry Logs
    SENTRY_ENABLE_METRICS       default true; every structlog event is counted
                                as `log.events` {event, level}
    SENTRY_TRACES_SAMPLE_RATE   0.0-1.0, default 0.0 (errors only)
    SENTRY_PROFILE_SESSION_SAMPLE_RATE
                                0.0-1.0, default 0.0 (off): share of processes
                                that run the continuous profiler. Profiling
                                runs only while a trace is active, so it needs
                                SENTRY_TRACES_SAMPLE_RATE > 0. Profiles hold
                                stack frames, never local variables or bodies.
    ENVIRONMENT                 reused as the Sentry environment tag
    SENTRY_RELEASE              release tag, read by the SDK; the deploy
                                tooling sets it to the deployed git SHA

Metrics examples for new call sites (existing log events are already counted
as `log.events`):

    from sentry_sdk import metrics

    metrics.count("discovery.cache.hit", 1, attributes={"backend": "disk"})
    metrics.distribution("workflow.discover.duration", elapsed_s, unit="second")
    metrics.gauge("sessions.active", n)
"""

import os
import re

from common.logging import get_logger

logger = get_logger(__name__)


# Everything from '?' up to whitespace or a closing quote — URL query strings
# in access lines and any other URL-bearing stdlib log reaching Sentry Logs.
_URL_QUERY_RE = re.compile(r"\?[^\s\"]*")

# Span/trace attribute keys whose value is a bare query string with no
# leading '?' (MYS-551): sentry-sdk's HTTPX integration stores
# span.data['http.query'] = 'q=<user search>'. The '?' rule cannot match
# those values, so the key is dropped. Matches http.query / url.query /
# query_string style names.
_QUERY_KEY_RE = re.compile(r"(^|[._])query($|[._])", re.IGNORECASE)


# Header names that never reach Sentry (ai-private#77). send_default_pii=False
# drops only the SDK's fixed list (authorization, cookie, x-forwarded-for,
# x-real-ip), which misses the gateway's x-internal-secret and x-user-id. Any
# name containing one of these words is dropped, plus x-user-id by name.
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
    and sensitive header attributes are deleted, and every other string value
    loses any '?' tail. The gateway and the frontend apply the same rules.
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
    before_send_log filter with two jobs (same as the backend gateway,
    storyland-services#92):

    1. Drop the docker healthcheck's uvicorn access-log lines
       ('GET /api/v1/health ... 200'), which arrive every 30s. A failing
       healthcheck shows as an unhealthy container instead.
    2. Strip URL query strings from bodies and string attributes: stdlib
       records (uvicorn.access etc.) bypass the structlog allowlist and can
       carry request paths with a query.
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
    before_send and before_send_transaction: strip URL query strings from
    error events and transactions (request.url, stdlib logentry, spans,
    contexts, exception messages), which bypass the log-path scrub. Also drops
    sensitive request headers (ai-private#77).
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
    # The root span's attributes are serialized separately, as
    # contexts.trace.data: same record shape, same rules (MYS-551).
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
    before_breadcrumb: scrub stdlib-record crumbs (message and string data)
    and drop health-probe lines. At one every 30s they can fill the 100-crumb
    buffer in a quiet container and push out the context before an error.
    """
    message = crumb.get("message")
    if isinstance(message, str):
        if "/api/v1/health" in message:
            return None
        if "?" in message:
            crumb["message"] = _URL_QUERY_RE.sub("", message)
    # Same record rules as span data (ai-private#74): the HTTPX integration's
    # breadcrumbs carry data['http.query'] as a bare query, and every later
    # error event ships those crumbs.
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
        ValueError: on a malformed sample rate, so a bad value fails at boot
            like the rest of config loading.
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
    # Both default to on when Sentry is on: these are kill switches.
    enable_logs = (os.getenv("SENTRY_ENABLE_LOGS") or "true").lower() == "true"
    enable_metrics = (os.getenv("SENTRY_ENABLE_METRICS") or "true").lower() == "true"

    # Imported lazily so the module imports, and the disabled path can be
    # tested, without the SDK installed.
    import sentry_sdk

    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        # None (not 0.0) when tracing is off: with 0.0 the SDK still honors
        # inbound sentry-trace headers and can emit transactions, which skip
        # every error/log scrubber. before_send_transaction covers opt-in.
        traces_sample_rate=traces_sample_rate if traces_sample_rate > 0 else None,
        before_send_transaction=_scrub_event,
        # Drops IPs, cookies and the SDK's fixed sensitive-header list. Events
        # built from a request still carry request.headers, so _scrub_event
        # drops the other sensitive names (ai-private#77).
        send_default_pii=False,
        # send_default_pii=False does not cover request bodies: the SDK
        # default ("medium") uploads small failing-request bodies, which here
        # carry book titles, taste context and lat/lng.
        max_request_body_size="never",
        # Nor does it cover the locals of failing frames (SDK default True),
        # which here hold user prompts, taste context and request models.
        include_local_variables=False,
        # Stdlib INFO+ records ship automatically; our structlog events ship
        # through the bridge in common.logging.
        enable_logs=enable_logs,
        before_send_log=_drop_health_probe_logs,
        before_send=_scrub_event,
        before_breadcrumb=_scrub_breadcrumb,
        # Every structlog event is counted (`log.events`) by the bridge in
        # common.logging; examples for new call sites are in the module
        # docstring.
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

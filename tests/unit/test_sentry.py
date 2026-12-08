"""Unit tests for env-gated Sentry initialization (api/sentry.py)."""

from unittest.mock import patch

import pytest

from api.sentry import (
    _drop_health_probe_logs,
    _scrub_breadcrumb,
    _scrub_event,
    init_sentry,
)


@pytest.fixture(autouse=True)
def clean_sentry_env(monkeypatch):
    """Start every test with no Sentry-related environment."""
    for var in (
        "SENTRY_DSN",
        "SENTRY_TRACES_SAMPLE_RATE",
        "SENTRY_PROFILE_SESSION_SAMPLE_RATE",
        "SENTRY_ENABLE_LOGS",
        "SENTRY_ENABLE_METRICS",
        "ENVIRONMENT",
    ):
        monkeypatch.delenv(var, raising=False)


class TestInitSentry:
    def test_disabled_without_dsn(self):
        with patch("sentry_sdk.init") as mock_init:
            assert init_sentry() is False
        mock_init.assert_not_called()

    def test_disabled_on_blank_dsn(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "   ")
        with patch("sentry_sdk.init") as mock_init:
            assert init_sentry() is False
        mock_init.assert_not_called()

    def test_enabled_with_dsn_defaults(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        with patch("sentry_sdk.init") as mock_init:
            assert init_sentry() is True
        mock_init.assert_called_once_with(
            dsn="https://key@example.ingest.sentry.io/1",
            environment="local",
            traces_sample_rate=None,
            before_send_transaction=_scrub_event,
            send_default_pii=False,
            max_request_body_size="never",
            include_local_variables=False,
            enable_logs=True,
            before_send_log=_drop_health_probe_logs,
            before_send=_scrub_event,
            before_breadcrumb=_scrub_breadcrumb,
            enable_metrics=True,
        )

    def test_logs_and_metrics_kill_switches(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("SENTRY_ENABLE_LOGS", "false")
        monkeypatch.setenv("SENTRY_ENABLE_METRICS", "false")
        with patch("sentry_sdk.init") as mock_init:
            assert init_sentry() is True
        assert mock_init.call_args.kwargs["enable_logs"] is False
        assert mock_init.call_args.kwargs["enable_metrics"] is False

    def test_environment_and_sample_rate_from_env(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "0.25")
        with patch("sentry_sdk.init") as mock_init:
            assert init_sentry() is True
        kwargs = mock_init.call_args.kwargs
        assert kwargs["environment"] == "production"
        assert kwargs["traces_sample_rate"] == 0.25

    def test_malformed_sample_rate_fails_loudly(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "not-a-number")
        with patch("sentry_sdk.init") as mock_init:
            with pytest.raises(ValueError):
                init_sentry()
        mock_init.assert_not_called()

    def test_profiling_off_by_default_passes_no_profiler_keys(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        with patch("sentry_sdk.init") as mock_init:
            init_sentry()
        kwargs = mock_init.call_args.kwargs
        assert "profile_session_sample_rate" not in kwargs
        assert "profile_lifecycle" not in kwargs

    def test_profiling_on_runs_only_inside_traces(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "1.0")
        monkeypatch.setenv("SENTRY_PROFILE_SESSION_SAMPLE_RATE", "1.0")
        with patch("sentry_sdk.init") as mock_init:
            init_sentry()
        kwargs = mock_init.call_args.kwargs
        assert kwargs["profile_session_sample_rate"] == 1.0
        assert kwargs["profile_lifecycle"] == "trace"
        # profiling never loosens the privacy settings
        assert kwargs["include_local_variables"] is False
        assert kwargs["send_default_pii"] is False

    @pytest.mark.parametrize("value", ["not-a-number", "1.5", "-0.1"])
    def test_bad_profile_rate_fails_loudly(self, monkeypatch, value):
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("SENTRY_PROFILE_SESSION_SAMPLE_RATE", value)
        with patch("sentry_sdk.init") as mock_init:
            with pytest.raises(ValueError):
                init_sentry()
        mock_init.assert_not_called()


class TestStructlogSentryProcessor:
    """The structlog->Sentry bridge (common.logging._sentry_error_processor).

    structlog uses PrintLoggerFactory (stdout, not stdlib logging), so this
    processor is the ONLY path by which handled workflow failures reach
    Sentry — see Codex review on PR #203.
    """

    def test_error_event_without_exception_captures_message(self):
        from common.logging import _sentry_error_processor

        event_dict = {"event": "workflow_failed", "job_id": "abc"}
        with patch("sentry_sdk.capture_message") as mock_msg, patch(
            "sentry_sdk.capture_exception"
        ) as mock_exc:
            result = _sentry_error_processor(None, "error", dict(event_dict))
        mock_msg.assert_called_once_with("workflow_failed", level="error")
        mock_exc.assert_not_called()
        assert result["event"] == "workflow_failed"

    def test_error_event_inside_except_captures_exception(self):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.capture_exception") as mock_exc, patch(
            "sentry_sdk.capture_message"
        ) as mock_msg:
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                _sentry_error_processor(None, "error", {"event": "workflow_failed"})
        assert isinstance(mock_exc.call_args.args[0], RuntimeError)
        mock_msg.assert_not_called()

    def test_info_event_is_not_captured_as_event(self):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.capture_message") as mock_msg, patch(
            "sentry_sdk.capture_exception"
        ) as mock_exc:
            _sentry_error_processor(None, "info", {"event": "sentry_enabled"})
        mock_msg.assert_not_called()
        mock_exc.assert_not_called()

    def test_info_event_forwarded_to_sentry_logs(self):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.info") as mock_log:
            _sentry_error_processor(
                None, "info", {"event": "discovery_started", "job_id": "j1"}
            )
        mock_log.assert_called_once_with(
            "discovery_started", attributes={"job_id": "j1"}
        )

    def test_user_content_attributes_redacted_from_logs(self):
        """Non-allowlisted keys (user content, secrets) never ship — the key
        NAMES are recorded in redacted_keys, the values dropped (Codex P1 on
        PR #204: book titles / locations / place queries / connection strings
        must not be exported by default)."""
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.info") as mock_log:
            _sentry_error_processor(
                None,
                "info",
                {
                    "event": "search_started",
                    "job_id": "j1",
                    "book_title": "1984",
                    "place": "Paris",
                    "connection_string": "postgres://secret",
                },
            )
        attrs = mock_log.call_args.kwargs["attributes"]
        assert attrs["job_id"] == "j1"
        assert "book_title" not in attrs
        assert "place" not in attrs
        assert "connection_string" not in attrs
        assert attrs["redacted_keys"] == "book_title,connection_string,place"
        assert "1984" not in str(mock_log.call_args)
        assert "postgres://secret" not in str(mock_log.call_args)

    def test_warning_event_forwarded_to_sentry_logs(self):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.warning") as mock_log:
            _sentry_error_processor(None, "warning", {"event": "book_search_thin"})
        mock_log.assert_called_once_with("book_search_thin", attributes={})

    def test_debug_event_stays_local(self):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.debug") as mock_debug, patch(
            "sentry_sdk.logger.info"
        ) as mock_info, patch("sentry_sdk.metrics.count") as mock_count:
            _sentry_error_processor(None, "debug", {"event": "llm_prompt"})
        mock_debug.assert_not_called()
        mock_info.assert_not_called()
        mock_count.assert_not_called()

    @pytest.mark.parametrize("level", ["info", "warning", "error", "critical"])
    def test_non_debug_events_counted_as_metric(self, level):
        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.metrics.count") as mock_count:
            _sentry_error_processor(None, level, {"event": "discover_timeout"})
        mock_count.assert_called_once_with(
            "log.events",
            1,
            attributes={"event": "discover_timeout", "level": level},
        )

    def test_processor_registered_in_structlog_config(self):
        import structlog

        from common.logging import _sentry_error_processor, configure_logging

        configure_logging(level="INFO")
        assert _sentry_error_processor in structlog.get_config()["processors"]


class TestHealthProbeLogFilter:
    def test_health_probe_access_log_dropped(self):
        log = {"body": '172.18.0.4:0 - "GET /api/v1/health HTTP/1.1" 200'}
        assert _drop_health_probe_logs(log, {}) is None

    def test_regular_log_passes_through(self):
        log = {"body": "discovery_started"}
        assert _drop_health_probe_logs(log, {}) is log

    def test_event_and_breadcrumb_query_scrub(self):
        """Parity with storyland-services#92 4th finding: events and
        breadcrumbs carry URLs the log scrub never sees."""
        event = {
            "request": {"url": "http://x/api?q=user+text", "query_string": "q=user+text"},
            "logentry": {"message": "m", "params": ["GET /y?place=Paris"], "formatted": "f"},
        }
        out = _scrub_event(event, {})
        assert out["request"]["url"] == "http://x/api"
        assert "query_string" not in out["request"]
        assert out["logentry"]["params"] == ["GET /y"]
        crumb = {"message": "GET /z?token=s", "data": {"url": "http://x/w?a=b"}}
        out2 = _scrub_breadcrumb(crumb, {})
        assert out2["message"] == "GET /z"
        assert out2["data"]["url"] == "http://x/w"
        spans_event = {
            "spans": [{"description": "GET http://u/v?book_title=secret", "data": {"url": "http://u/v?book_title=secret"}}]
        }
        out3 = _scrub_event(spans_event, {})
        assert out3["spans"][0]["description"] == "GET http://u/v"
        assert out3["spans"][0]["data"]["url"] == "http://u/v"

    def test_breadcrumb_bare_query_keys_dropped(self):
        """ai-private#74: HTTPX breadcrumbs carry data['http.query'] with no
        '?', and every later error event ships them. Found by the scrub
        backstop test."""
        crumb = {
            "type": "http",
            "category": "httplib",
            "data": {
                "url": "https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent",
                "http.method": "POST",
                "http.query": "book_title=secret+title",
                "http.fragment": "",
                "status_code": 200,
            },
        }
        out = _scrub_breadcrumb(crumb, {})
        assert "http.query" not in out["data"]
        assert out["data"]["http.method"] == "POST"
        assert out["data"]["status_code"] == 200

    def test_span_bare_query_keys_dropped(self):
        """MYS-551 (ai twin of the gateway defect): the HTTPX integration
        stores the query WITHOUT a leading '?' in span.data['http.query'] —
        the '?' heuristic never fires, so the key must be dropped. Reds
        against pre-fix main."""
        event = {
            "spans": [
                {
                    "description": "GET http://u/v",
                    "data": {
                        "http.query": "book_title=secret+title",
                        "url.query": "place=Paris",
                        "http.request.method": "GET",
                        "status": 200,
                    },
                }
            ]
        }
        out = _scrub_event(event, {})
        data = out["spans"][0]["data"]
        assert "http.query" not in data
        assert "url.query" not in data
        assert data["http.request.method"] == "GET"
        assert data["status"] == 200

    def test_root_trace_context_data_scrubbed(self):
        """MYS-551 companion: the ROOT span's attributes land in
        contexts.trace.data, not event['spans'] (storyland-web#310 r2
        parity)."""
        event = {
            "contexts": {
                "trace": {
                    "data": {
                        "url.full": "http://u/api/v1/discover?book_title=secret",
                        "http.query": "book_title=secret",
                        "keep": "plain",
                    }
                }
            }
        }
        out = _scrub_event(event, {})
        trace_data = out["contexts"]["trace"]["data"]
        assert trace_data["url.full"] == "http://u/api/v1/discover"
        assert "http.query" not in trace_data
        assert trace_data["keep"] == "plain"

    def test_round5_parity(self, monkeypatch):
        """storyland-services#92 round 5: dict params + extras scrubbed,
        health crumbs dropped, tracing None when off / kept when opted in."""
        event = {
            "logentry": {"message": "%(url)s", "params": {"url": "/x?token=s"}},
            "extra": {"url": "/api?place=Paris", "count": 3},
        }
        out = _scrub_event(event, {})
        assert out["logentry"]["params"] == {"url": "/x"}
        assert out["extra"] == {"url": "/api", "count": 3}
        assert _scrub_breadcrumb(
            {"message": '"GET /api/v1/health HTTP/1.1" 200'}, {}
        ) is None
        monkeypatch.setenv("SENTRY_DSN", "https://key@example.ingest.sentry.io/1")
        monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "0.5")
        with patch("sentry_sdk.init") as mock_init:
            init_sentry()
        assert mock_init.call_args.kwargs["traces_sample_rate"] == 0.5

    def test_url_query_strings_scrubbed(self):
        """Parity with the backend (Codex on storyland-services#92): stdlib
        access records bypass the structlog allowlist and can carry request
        paths WITH query strings."""
        log = {
            "body": '10.0.0.2:0 - "GET /api/v1/thing?q=user+text HTTP/1.1" 200',
            "attributes": {"sentry.message.parameter.request_line": "GET /x?place=Paris HTTP/1.1"},
        }
        out = _drop_health_probe_logs(log, {})
        assert out is not None
        assert "q=" not in out["body"]
        assert out["attributes"]["sentry.message.parameter.request_line"] == "GET /x HTTP/1.1"

    def test_missing_body_passes_through(self):
        log = {"attributes": {}}
        assert _drop_health_probe_logs(log, {}) is log


class TestCreateAppWiring:
    def test_create_app_initializes_sentry(self):
        from api.app import create_app

        with patch("api.app.init_sentry") as mock_init_sentry:
            create_app()
        mock_init_sentry.assert_called_once()


class TestSearchGroundingAllowlist:
    """MYS-816 r2 (Codex P2): the offender list IS the event's payload.

    ``discovery_unverified_payloads`` names the researchers that skipped
    google_search under the plural key ``agents``. The allowlist carried only
    the singular ``agent``, so Sentry recorded ``redacted_keys=agents`` and an
    operator reading the log could see that a researcher skipped but never
    which one -- the only actionable field, dropped by the guard meant to drop
    user content.
    """

    def test_plural_agents_key_survives_the_scrubber(self):
        from unittest.mock import patch

        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.info") as mock_log:
            _sentry_error_processor(
                None,
                "info",
                {
                    "event": "discovery_unverified_payloads",
                    "job_id": "j1",
                    "agents": "author_researcher,city_researcher",
                    "kind": "author_sites,city_discovery",
                },
            )
        attrs = mock_log.call_args.kwargs["attributes"]
        assert attrs["agents"] == "author_researcher,city_researcher"
        assert "redacted_keys" not in attrs

    def test_user_content_alongside_it_is_still_dropped(self):
        """The control: widening the allowlist by one key widened it by one."""
        from unittest.mock import patch

        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.info") as mock_log:
            _sentry_error_processor(
                None,
                "info",
                {
                    "event": "discovery_unverified_payloads",
                    "agents": "city_researcher",
                    "book_title": "Rebecca",
                },
            )
        attrs = mock_log.call_args.kwargs["attributes"]
        assert attrs["agents"] == "city_researcher"
        assert "book_title" not in attrs
        assert attrs["redacted_keys"] == "book_title"


class TestComposerTruncationAllowlist:
    """ai-private#33 r1 (Codex P2): ADR #29 says operators read finish_reason
    and output_length off ``composer_envelope_truncated``, and the retry log
    carries ``attempt``. Unlisted, the scrubber dropped all three in prod.
    Each is an SDK enum name or an int, never user content.
    """

    def test_truncation_diagnostics_survive_the_scrubber(self):
        from unittest.mock import patch

        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.warning") as mock_log:
            _sentry_error_processor(
                None,
                "warning",
                {
                    "event": "composer_envelope_truncated",
                    "finish_reason": "MAX_TOKENS",
                    "output_length": 48211,
                    "agent": "trip_composer",
                },
            )
        attrs = mock_log.call_args.kwargs["attributes"]
        assert attrs["finish_reason"] == "MAX_TOKENS"
        assert attrs["output_length"] == 48211
        assert "redacted_keys" not in attrs

    def test_retry_attempt_survives_the_scrubber(self):
        from unittest.mock import patch

        from common.logging import _sentry_error_processor

        with patch("sentry_sdk.logger.warning") as mock_log:
            _sentry_error_processor(
                None,
                "warning",
                {
                    "event": "composer_truncation_retry",
                    "job_id": "j1",
                    "attempt": 1,
                    "finish_reason": "MAX_TOKENS",
                    "output_length": 48211,
                },
            )
        attrs = mock_log.call_args.kwargs["attributes"]
        assert attrs["attempt"] == 1
        assert "redacted_keys" not in attrs

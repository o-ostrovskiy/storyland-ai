"""An error report carries no secret and no reader text (storyland-ai-private#18).

Asserted on the event the real SDK serializes: ``init_sentry()`` with its own hooks,
and a transport that keeps the envelope instead of sending it.
"""

import json
from unittest.mock import patch

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from api.sentry import init_sentry
from common.logging import _SENTRY_SAFE_LOG_ATTR_KEYS, _sentry_error_processor
from tests.unit.test_sentry_scrub_backstop import _query_like_strings

KEYED = "https://search.example.com/v1/find?q=The+Yield&key=AIza-not-a-real-key"


@pytest.fixture
def captured(monkeypatch):
    """The events the SDK would have sent."""
    events = []

    class _Recorder(Transport):
        def capture_envelope(self, envelope):
            events.extend(json.loads(i.get_bytes()) for i in envelope.items if i.type == "event")

        def flush(self, timeout, callback=None):
            return None

        def kill(self):
            return None

    monkeypatch.setenv("SENTRY_DSN", "https://public@o0.ingest.sentry.io/0")
    real = sentry_sdk.init
    with patch("sentry_sdk.init", lambda **kw: real(**kw, transport=_Recorder, default_integrations=False)):
        init_sentry()
    yield events
    sentry_sdk.get_client().close(timeout=0)
    real(dsn="")  # "" and not None, which would read SENTRY_DSN again: off for the next test
    assert not sentry_sdk.is_initialized() or not sentry_sdk.get_client().dsn


def _log(level="error", **fields):
    _sentry_error_processor(None, level, {"event": "discover_error", **fields})


def _raise_and_log(message, **fields):
    try:
        raise ValueError(message)
    except ValueError as e:
        _log(error=str(e), **fields)


def test_an_error_with_a_keyed_url_leaks_neither_the_key_nor_the_query(captured):
    _raise_and_log(f"GET {KEYED} failed", error_type="ValueError", job_id="j1", book_title="The Yield")
    (event,) = captured
    context = event["contexts"]["structlog"]
    assert set(context) <= _SENTRY_SAFE_LOG_ATTR_KEYS | {"redacted_keys"}
    assert context == {"job_id": "j1", "error_type": "ValueError", "redacted_keys": "book_title,error"}
    # Not only the context: the exception's own message holds the same text.
    whole = json.dumps(event)
    assert "AIza" not in whole and "The+Yield" not in whole and "The Yield" not in whole
    assert not list(_query_like_strings(event["contexts"])) and not list(_query_like_strings(event["exception"]))
    assert event["exception"]["values"][0]["value"] == "GET https://search.example.com/v1/find failed"


def test_the_message_path_is_filtered_too(captured):
    """``logger.error`` outside an except block sends a message, not an exception."""
    _log("critical", error=KEYED, place="Paris", phase="discovery")
    (event,) = captured
    assert event["message"] == "discover_error" and event["level"] == "critical"
    assert event["contexts"]["structlog"] == {"phase": "discovery", "redacted_keys": "error,place"}


def test_the_type_of_a_live_exception_is_named_when_the_site_forgot_it(captured):
    _raise_and_log("bad answer")
    assert captured[0]["contexts"]["structlog"]["error_type"] == "ValueError"


def test_an_allowed_key_still_loses_a_query_string(captured):
    """The second lock: the scrubber walks every context, however deep."""
    with sentry_sdk.new_scope() as scope:
        scope.set_context("structlog", {"reason": f"no answer from {KEYED}"})
        scope.set_context("upstream", {"tries": [{"url": KEYED}], "count": 2})
        sentry_sdk.capture_message("x")
    contexts = captured[0]["contexts"]
    assert contexts["structlog"] == {"reason": "no answer from https://search.example.com/v1/find"}
    assert contexts["upstream"] == {"tries": [{"url": "https://search.example.com/v1/find"}], "count": 2}


@pytest.mark.parametrize("level", ["info", "warning"])
def test_the_info_path_is_unchanged(level):
    with patch(f"sentry_sdk.logger.{level}") as log:
        _log(level, job_id="j1", error=KEYED, agents="city_researcher")
    log.assert_called_once_with(
        "discover_error", attributes={"job_id": "j1", "agents": "city_researcher", "redacted_keys": "error"}
    )

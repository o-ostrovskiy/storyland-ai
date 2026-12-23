"""ai-private#149: compose survives a second writer on its session.

STORYLAND-AI-M (2026-12-14): ``compose()`` loaded the job's session, someone else
appended to it (a dropped compose's ``on_cancel`` cleanup marking the job failed,
or a second compose on the same job), and compose's own ``clear_event`` append
raised ADK's ``StaleSessionError`` straight out of the stream: the reader got a
broken stream instead of a journey.

These tests run the real ``CancellationSafeDatabaseSessionService`` on a temp
SQLite file (the stale check lives in ADK's DatabaseSessionService, not in the
in-memory service), with the other writer injected right after compose's load.
"""

import pytest
import structlog
from google.adk.events import Event, EventActions

from core.events import Phase, ProgressEvent, WorkflowComplete, WorkflowError
from core.executor import APP_NAME, WorkflowExecutor
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from services.session_service import create_session_service

USER = "u1"
JOB = "job-149"
REGIONS = {"regions": [
    {"region_id": 1, "region_name": "Paris", "cities": [{"name": "Paris"}]},
    {"region_id": 2, "region_name": "Lyon", "cities": [{"name": "Lyon"}]},
]}


@pytest.fixture
async def service(tmp_path):
    svc = create_session_service(
        connection_string=f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}",
        use_database=True,
    )
    await svc.create_session(
        app_name=APP_NAME, user_id=USER, session_id=JOB,
        state={
            SessionStateKeys.BOOK_TITLE: "1984",
            SessionStateKeys.AUTHOR: "George Orwell",
            SessionStateKeys.REGION_ANALYSIS: REGIONS,
        },
    )
    yield svc
    await svc.close()


def _executor(service) -> WorkflowExecutor:
    cfg = ExecutorConfig(model_name="gemini-test", google_api_key="k", cache_enabled=False, use_database=True)
    return WorkflowExecutor(cfg, session_service=service, model=object())


async def _other_writer(service, delta: dict, get_session) -> None:
    """A second writer on the same job, with its own fresh copy of the session."""
    session = await get_session(app_name=APP_NAME, user_id=USER, session_id=JOB)
    await service.append_event(session, Event(
        invocation_id="system", author="system", actions=EventActions(state_delta=delta),
    ))


def _interleave(monkeypatch, service, writes: list[dict]) -> list[int]:
    """After each of compose's first ``len(writes)`` loads, the other writer
    appends the next delta. Returns the running count of loads."""
    loads = [0]
    real_get = service.get_session

    async def get_session(*args, **kwargs):
        session = await real_get(*args, **kwargs)
        loads[0] += 1
        if loads[0] <= len(writes):
            await _other_writer(service, writes[loads[0] - 1], real_get)
        return session

    monkeypatch.setattr(service, "get_session", get_session)
    return loads


def _stop_at_the_composer(monkeypatch, executor) -> list[list]:
    """compose gets past its append when it reaches the composer: record the
    selection it carries and stop there (no model call)."""
    reached: list[list] = []

    async def run_composer(job_id, user_id, session, selected_regions, *args, **kwargs):
        reached.append(selected_regions)
        yield ProgressEvent(phase=Phase.COMPOSITION, step="composing")

    monkeypatch.setattr(executor, "_run_composer", run_composer)
    return reached


def _error(events) -> WorkflowError:
    """The stream ended with the standard error pair."""
    assert isinstance(events[-1], WorkflowComplete)
    assert isinstance(events[-2], WorkflowError)
    return events[-2]


async def _state(service) -> dict:
    session = await service.get_session(app_name=APP_NAME, user_id=USER, session_id=JOB)
    return session.state


async def test_a_write_between_load_and_append_no_longer_breaks_the_stream(monkeypatch, service):
    """The reported crash: red on main with StaleSessionError out of compose()."""
    executor = _executor(service)
    reached = _stop_at_the_composer(monkeypatch, executor)
    loads = _interleave(monkeypatch, service, [{SessionStateKeys.JOB_FAILED: True}])

    stream = executor.compose(JOB, [1], user_id=USER)
    first = await anext(stream)
    await stream.aclose()

    assert isinstance(first, ProgressEvent)
    assert loads[0] == 2  # loaded again after the conflict, once
    assert [r["region_id"] for r in reached[0]] == [1]
    state = await _state(service)
    # compose's own write landed after the other one: the job is not failed.
    assert state[SessionStateKeys.JOB_FAILED] is False
    assert [r["region_id"] for r in state[SessionStateKeys.SELECTED_REGIONS]] == [1]


async def test_the_retry_rereads_what_changed(monkeypatch, service):
    """What compose read from the session is read again: here the other writer
    narrowed the regions, so region 2 is now an invalid choice."""
    executor = _executor(service)
    reached = _stop_at_the_composer(monkeypatch, executor)
    only_paris = {"regions": [REGIONS["regions"][0]]}
    _interleave(monkeypatch, service, [{SessionStateKeys.REGION_ANALYSIS: only_paris}])

    events = [ev async for ev in executor.compose(JOB, [2], user_id=USER)]

    assert reached == []
    assert _error(events).error_type == "InvalidRegionIds"


async def test_the_retry_sees_a_book_identity_rejection_written_meanwhile(monkeypatch, service):
    executor = _executor(service)
    reached = _stop_at_the_composer(monkeypatch, executor)
    rejection = {"message": "That is not the book you typed.", "reason": "mismatch"}
    _interleave(monkeypatch, service, [{SessionStateKeys.BOOK_IDENTITY_REJECTED: rejection}])

    events = [ev async for ev in executor.compose(JOB, [1], user_id=USER)]

    assert reached == []
    assert _error(events).error_type == "BookNotFound"


async def test_a_second_conflict_ends_the_stream_with_the_retryable_session_error(monkeypatch, service):
    """One retry only. A second conflict is the normal error events (the reader
    can try again), logged with the job id, and never a broken stream."""
    executor = _executor(service)
    reached = _stop_at_the_composer(monkeypatch, executor)
    loads = _interleave(monkeypatch, service, [{"other": 1}, {"other": 2}, {"other": 3}])

    with structlog.testing.capture_logs() as logs:
        events = [ev async for ev in executor.compose(JOB, [1], user_id=USER)]

    assert reached == []
    assert loads[0] == 2
    error = _error(events)
    assert error.error_type == "SessionError"
    assert error.message == "Failed to retrieve session"
    conflicts = [e for e in logs if e["event"] == "compose_session_conflict"]
    assert conflicts == [{"event": "compose_session_conflict", "job_id": JOB, "attempts": 2, "log_level": "error"}]


async def test_no_other_writer_loads_once(monkeypatch, service):
    """CONTROL: without a second writer compose loads once and appends once."""
    executor = _executor(service)
    reached = _stop_at_the_composer(monkeypatch, executor)
    loads = _interleave(monkeypatch, service, [])

    stream = executor.compose(JOB, [2], user_id=USER)
    first = await anext(stream)
    await stream.aclose()

    assert isinstance(first, ProgressEvent)
    assert loads[0] == 1
    assert [r["region_id"] for r in reached[0]] == [2]

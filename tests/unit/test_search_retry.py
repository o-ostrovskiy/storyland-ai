"""ai-private#150: a place researcher that did not search is asked once more.

The case is prod's The Great Gatsby (2013), 2026-12-14: the landmark researcher
answered with the text of a search call, so the New York journey lost every stop
and the cache repeated it for every reader.
"""

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agents.orchestrator import create_book_to_place_discovery_workflow
from agents.search_retry import SearchRetryLlm, is_written_out_search_call, with_search_retry
from core.executor import WorkflowExecutor, _screen_places_unverified
from core.events import RegionsReady
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from models.work import WorkRef
from services.session_service import create_session_service

# Copied from the prod trace, in the two text parts it arrived in.
PROD_PARTS = (
    "call:google:search{queries:",
    "[The Plaza Hotel Baz Luhrmann Great Gatsby suite,Baz Luhrmann Great Gatsby Queensboro Bridge scene]}",
)


def _response(*texts, searched=False, error=None):
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=t) for t in texts]),
        grounding_metadata=types.GroundingMetadata(web_search_queries=["gatsby plaza"]) if searched else None,
        error_code=error,
    )


class FakeLlm(BaseLlm):
    """Answers with the scripted responses in order; an exception is raised."""

    script: list
    requests: list = []
    streams: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request.model_copy(deep=True))
        self.streams.append(stream)
        llm_request.contents.append(types.Content(role="user", parts=[types.Part(text="edited by the call")]))
        item = self.script[len(self.requests) - 1]
        if isinstance(item, Exception):
            raise item
        yield item


def _fake(*script):
    return FakeLlm(model="fake", script=list(script), requests=[], streams=[])


def _request():
    return LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="find places")])])


async def _ask(llm, stream=False):
    return [r async for r in llm.generate_content_async(_request(), stream=stream)]


def _text(responses):
    return "".join(p.text for r in responses for p in r.content.parts)


@pytest.mark.parametrize(
    "texts, expected",
    [
        (PROD_PARTS, True),
        (("call:google_search(queries=['x'])",), True),
        (("call:default_api:google_search{queries:['x']}",), True),
        (("The Plaza Hotel: SET, the confrontation happens here.",), False),
        (("On a call: search parties find the body (chapter 8).",), False),
        ((), False),
    ],
)
def test_a_written_out_search_call_is_recognized(texts, expected):
    assert is_written_out_search_call(_response(*texts)) is expected


@pytest.mark.parametrize("any_unsearched", [True, False])
async def test_a_written_out_call_is_asked_again_with_the_same_request(any_unsearched):
    inner = _fake(_response(*PROD_PARTS), _response("The Plaza Hotel: SET", searched=True))
    out = await _ask(with_search_retry(inner, "landmark_researcher", any_unsearched=any_unsearched))
    assert _text(out) == "The Plaza Hotel: SET"
    assert len(inner.requests) == 2
    assert inner.requests[0] == inner.requests[1]


async def test_a_searched_answer_is_not_asked_again():
    inner = _fake(_response("found", searched=True))
    assert _text(await _ask(with_search_retry(inner, "a", any_unsearched=True))) == "found"
    assert len(inner.requests) == 1


async def test_an_answer_from_memory_is_asked_again_only_when_told_to():
    book = _fake(_response("from memory"))
    assert _text(await _ask(with_search_retry(book, "a", any_unsearched=False))) == "from memory"
    assert len(book.requests) == 1

    film = _fake(_response("from memory"), _response("found", searched=True))
    assert _text(await _ask(with_search_retry(film, "a", any_unsearched=True))) == "found"


async def test_the_first_memory_answer_stays_when_the_retry_does_not_search():
    inner = _fake(_response("first"), _response("second"))
    assert _text(await _ask(with_search_retry(inner, "a", any_unsearched=True))) == "first"
    assert len(inner.requests) == 2, "exactly one retry"


async def test_a_failed_retry_keeps_the_first_answer():
    for second in (RuntimeError("boom"), _response(error="503")):
        inner = _fake(_response("first"), second)
        assert _text(await _ask(with_search_retry(inner, "a", any_unsearched=True))) == "first"


async def test_an_error_response_and_a_stream_are_passed_through():
    failed = _fake(_response(error="503"))
    assert (await _ask(with_search_retry(failed, "a", any_unsearched=True)))[0].error_code == "503"
    streamed = _fake(_response("chunk"))
    assert _text(await _ask(with_search_retry(streamed, "a", any_unsearched=True), stream=True)) == "chunk"
    assert streamed.streams == [True]


@pytest.mark.parametrize("kind, any_unsearched", [("book", False), ("film", True), ("series", True)])
def test_only_the_two_place_researchers_are_wrapped(kind, any_unsearched):
    workflow = create_book_to_place_discovery_workflow(_fake(), "The Great Gatsby", "Baz Luhrmann", work_kind=kind)
    agents = {
        item.name: item
        for edge in workflow.edges
        for node in edge
        for item in (node if isinstance(node, tuple) else (node,))
        if hasattr(item, "instruction")
    }
    wrapped = {name: a.model for name, a in agents.items() if isinstance(a.model, SearchRetryLlm)}
    assert set(wrapped) == {"city_researcher", "landmark_researcher"}
    assert {m.any_unsearched for m in wrapped.values()} == {any_unsearched}


# --- the discovery cache ---------------------------------------------------------

GATSBY = WorkRef(kind="film", title="The Great Gatsby", creator="Baz Luhrmann", year=2013)
LANDMARKS = SessionStateKeys.LANDMARK_DISCOVERY


@pytest.mark.parametrize(
    "kind, unverified, expected",
    [
        ("film", [LANDMARKS], True),
        ("series", ["book_context", LANDMARKS], True),
        ("film", ["book_context"], False),
        ("film", [], False),
        ("film", None, False),
        ("book", [LANDMARKS], False),
    ],
)
def test_which_discoveries_are_not_cached(kind, unverified, expected):
    assert _screen_places_unverified(kind, unverified) is expected


def _stub_discovery(monkeypatch, unverified):
    """A discovery that finds New York; returns the log of fresh runs."""
    from google.adk.events import Event
    from google.adk.events.event_actions import EventActions
    from google.adk.workflow import Workflow

    import core.executor as ex

    runs = []
    state = {
        SessionStateKeys.REGION_ANALYSIS: {
            "regions": [
                {
                    "region_id": 1,
                    "region_name": "New York City, USA",
                    "country_code": "US",
                    "primary_locality": "New York City",
                    "cities": [{"name": "New York City", "country": "USA"}],
                    "estimated_days": 1,
                    "highlights": "The Plaza Hotel",
                }
            ],
            "analysis_note": "",
        },
        SessionStateKeys.BOOK_CONTEXT: {
            "story_locations": ["New York City, New York, USA"],
            "filming_locations": [],
        },
        LANDMARKS: {"landmarks": [{"name": "The Plaza Hotel", "city": "New York City"}]},
    }

    class StubRunner:
        def __init__(self, *args, session_service=None, **kwargs):
            self._service = session_service

        async def run_async(self, *, user_id, session_id, **kwargs):
            runs.append(session_id)
            session = await self._service.get_session(
                app_name=ex.APP_NAME, user_id=user_id, session_id=session_id
            )
            event = Event(invocation_id="t", author="region_analyzer", actions=EventActions(state_delta=state))
            await self._service.append_event(session, event)
            yield event

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    monkeypatch.setattr(ex, "Runner", StubRunner)
    monkeypatch.setattr(
        ex, "create_book_to_place_discovery_workflow", lambda *a, **k: Workflow(name="stub_workflow")
    )
    monkeypatch.setattr(
        WorkflowExecutor, "_unverified_discovery_keys", staticmethod(lambda *a, **k: list(unverified))
    )
    return runs


def _executor():
    return WorkflowExecutor(
        config=ExecutorConfig(model_name="m", google_api_key="k", cache_enabled=True),
        session_service=create_session_service(use_database=False),
        model=object(),
    )


async def _discover(executor):
    events = [
        e
        async for e in executor.discover(book_title=GATSBY.title, author=GATSBY.creator, work=GATSBY)
    ]
    assert any(isinstance(e, RegionsReady) for e in events), events


async def test_a_film_whose_landmarks_were_not_searched_is_never_cached(monkeypatch):
    runs = _stub_discovery(monkeypatch, [LANDMARKS])
    executor = _executor()
    await _discover(executor)
    await _discover(executor)
    assert len(runs) == 2


async def test_a_film_whose_landmarks_were_searched_is_cached(monkeypatch):
    runs = _stub_discovery(monkeypatch, [])
    executor = _executor()
    await _discover(executor)
    await _discover(executor)
    assert len(runs) == 1


async def test_an_old_cached_film_without_searched_landmarks_is_run_again(monkeypatch):
    """Prod already holds such an entry for Gatsby; the fix must not serve it."""
    runs = _stub_discovery(monkeypatch, [])
    executor = _executor()
    await _discover(executor)
    store = executor._discovery_cache
    key = executor._versioned_key(
        WorkflowExecutor._discovery_cache_key(GATSBY.title, GATSBY.creator, None, kind="film")
    )
    entry = await store.get(key)
    assert entry is not None
    await store.set(key, {**entry, "unverified_discovery": ["book_context", LANDMARKS]})
    await _discover(executor)
    assert len(runs) == 2

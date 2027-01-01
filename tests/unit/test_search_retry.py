"""ai-private#150: a place researcher that did not search is asked once more.

The case is prod's The Great Gatsby (2013), 2026-12-14: the landmark researcher
answered with the text of a search call, so the New York journey lost every stop
and the cache repeated it for every reader.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agents.orchestrator import (
    FACT_RETRY_SECONDS,
    create_book_to_place_discovery_workflow,
    create_local_atmosphere_workflow,
)
from agents.search_retry import SearchRetryLlm, is_written_out_search_call, with_search_retry
from common.search_grounding import extract_search_metadata, search_retry_status
from core.executor import WorkflowExecutor, _screen_places_unverified
from core.events import RegionsReady
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from models.work import WorkRef
from plugins.langfuse_plugin import LangfusePlugin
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


# --- a refused answer (ai-private#157) ---------------------------------------------


def _refused():
    """Gemini's RECITATION refusal as ADK passes it on: a code, no text, no search."""
    return LlmResponse(error_code=types.FinishReason.RECITATION)


@pytest.mark.parametrize("any_unsearched", [True, False])
async def test_a_refused_answer_is_asked_again_with_the_same_request(any_unsearched):
    """The Name of the Rose, 2026-12-15: the landmark search was refused once, and
    the discovery ended with one place. The next run found the others."""
    inner = _fake(_refused(), _response("Melk Abbey: MODEL", searched=True))
    out = await _ask(with_search_retry(inner, "landmark_researcher", any_unsearched=any_unsearched))
    assert _text(out) == "Melk Abbey: MODEL" and out[0].error_code is None
    assert search_retry_status(out[0]) == "searched"
    assert len(inner.requests) == 2 and inner.requests[0] == inner.requests[1]


@pytest.mark.parametrize("second", [_refused(), RuntimeError("boom")], ids=["refused again", "raised"])
async def test_two_refusals_keep_the_first_and_there_is_no_third(second):
    inner = _fake(_refused(), second)
    out = await _ask(with_search_retry(inner, "a", any_unsearched=True))
    assert [r.error_code for r in out] == [types.FinishReason.RECITATION]
    assert search_retry_status(out[0]) == "failed" and len(inner.requests) == 2


async def test_only_an_empty_recitation_refusal_is_asked_again():
    """A 503 has its own backoff in core/retry.py, and a refusal with text is an answer."""
    with_text = _response("some places")
    with_text.error_code = "RECITATION"
    for first in (_response(error="503"), LlmResponse(error_code="SAFETY"), with_text):
        inner = _fake(first)
        await _ask(with_search_retry(inner, "a", any_unsearched=True))
        assert len(inner.requests) == 1


REFUSED = "REFUSED"


def _refusing_desk(monkeypatch, times):
    """The real discovery graph on a scripted model whose landmark search is refused ``times`` times."""
    from tests.unit import test_research_store as world
    from tests.unit.test_side_flow_cache import FlowDesk

    desk = FlowDesk(monkeypatch, research_store_enabled=True)
    good, real = desk.answers["landmark_researcher"], world._answer
    desk.answers["landmark_researcher"] = REFUSED
    left = [times]

    def answer(text, searched=True, **fields):
        if text != REFUSED:
            return real(text, searched=searched, **fields)
        left[0] -= 1
        return _refused() if left[0] >= 0 else real(good, searched=True)

    monkeypatch.setattr(world, "_answer", answer)
    return desk


async def test_a_book_whose_landmark_search_stays_refused_is_not_cached(monkeypatch):
    """The reader still gets what there is; the next reader gets a new search."""
    desk = _refusing_desk(monkeypatch, times=2)
    for calls_expected in (["landmark_researcher"] * 2, ["landmark_researcher"]):
        events, calls = await desk.run("discover", "Ulysses", "James Joyce")
        assert any(isinstance(e, RegionsReady) for e in events)
        assert [c for c in calls if c == "landmark_researcher"] == calls_expected
    # The second run was not refused, so it is the one that is kept.
    _events, calls = await desk.run("discover", "Ulysses", "James Joyce")
    assert calls == []


async def test_a_refusal_that_the_retry_mends_is_cached_as_usual(monkeypatch):
    desk = _refusing_desk(monkeypatch, times=1)
    await desk.run("discover", "Ulysses", "James Joyce")
    assert (await desk.run("discover", "Ulysses", "James Joyce"))[1] == []


def _retry_models(workflow):
    """{agent name: its retry model} for every agent of ``workflow`` that has one."""
    return {
        item.name: item.model
        for edge in workflow.edges
        for node in edge
        for item in (node if isinstance(node, tuple) else (node,))
        if isinstance(getattr(item, "model", None), SearchRetryLlm)
    }


@pytest.mark.parametrize("kind", ["book", "film", "series"])
def test_which_researchers_are_asked_again(kind):
    """ai-private#7: the author and book-context researchers for every work, with a time limit; the two place
    researchers for an answer from memory only on a film or series (ai-private#150)."""
    models = _retry_models(create_book_to_place_discovery_workflow(_fake(), "The Great Gatsby", "Baz Luhrmann", work_kind=kind))
    place, fact = (kind != "book", None), (True, FACT_RETRY_SECONDS)
    assert {name: (m.any_unsearched, m.max_seconds) for name, m in models.items()} == {
        "city_researcher": place, "landmark_researcher": place,
        "author_researcher": fact, "book_context_researcher": fact,
    }


def test_the_local_outing_asks_its_book_context_researcher_again():
    models = _retry_models(create_local_atmosphere_workflow(_fake(), "Emma", "Jane Austen", "New York, NY", 50))
    assert {name: m.max_seconds for name, m in models.items()} == {"book_context_researcher": FACT_RETRY_SECONDS}


# --- one retry, inside the time budget, visible in the trace (ai-private#7) ------------


class SlowLlm(FakeLlm):
    """Waits ``delays[i]`` seconds before answer i."""

    delays: list

    async def generate_content_async(self, llm_request, stream=False):
        await asyncio.sleep(self.delays[len(self.requests)])
        async for response in super().generate_content_async(llm_request, stream):
            yield response


def _slow(delays, *script):
    return SlowLlm(model="fake", script=list(script), requests=[], streams=[], delays=delays)


async def test_a_retry_that_takes_too_long_is_cut_off_and_the_first_answer_stands():
    inner = _slow([0, 30], _response("from memory"), _response("found", searched=True))
    started = time.monotonic()
    out = await _ask(with_search_retry(inner, "a", any_unsearched=True, max_seconds=0.05))
    assert _text(out) == "from memory"
    assert time.monotonic() - started < 5
    assert search_retry_status(out[0]) == "failed"


@pytest.mark.parametrize("second", [
    LlmResponse(finish_reason="STOP", grounding_metadata=types.GroundingMetadata(web_search_queries=["q"])),
    _response("The boo", searched=True).model_copy(update={"finish_reason": types.FinishReason.MAX_TOKENS}),
], ids=["empty", "cut off"])
async def test_an_incomplete_second_answer_never_replaces_the_first(second):
    """Its search receipts would also mark the first answer's facts as searched."""
    out = await _ask(with_search_retry(_fake(_response("from memory"), second), "a", any_unsearched=True))
    assert _text(out) == "from memory"
    assert search_retry_status(out[0]) == "failed" and extract_search_metadata(out[0]) is None


async def test_the_workflow_timeout_still_ends_the_run_during_a_retry():
    inner = _slow([0, 30], _response("from memory"), _response("found", searched=True))
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await _ask(with_search_retry(inner, "a", any_unsearched=True, max_seconds=20))


def test_the_retries_are_a_small_part_of_the_workflow_time():
    # Two researchers in a row, each a first request and a retry at the limit.
    assert 4 * FACT_RETRY_SECONDS <= ExecutorConfig(model_name="m", google_api_key="k").workflow_timeout / 3


async def test_a_slow_first_answer_gets_no_retry():
    inner = _slow([0.05, 0], _response("from memory"), _response("found", searched=True))
    out = await _ask(with_search_retry(inner, "a", any_unsearched=True, max_seconds=0.01))
    assert _text(out) == "from memory"
    assert len(inner.requests) == 1 and search_retry_status(out[0]) is None


@pytest.mark.parametrize("second, status", [
    (_response("found", searched=True), "searched"),
    (_response("again from memory"), "still_unsearched"),
    (_response(error="503"), "failed"),
    (RuntimeError("boom"), "failed"),
])
async def test_the_answer_says_how_the_retry_ended(second, status):
    out = await _ask(with_search_retry(_fake(_response("from memory"), second), "a", any_unsearched=True))
    assert search_retry_status(out[0]) == status


async def test_an_answer_that_was_not_asked_again_says_nothing():
    out = await _ask(with_search_retry(_fake(_response("found", searched=True)), "a", any_unsearched=True))
    assert search_retry_status(out[0]) is None


async def test_the_trace_carries_the_retry_status():
    plugin = LangfusePlugin(secret_key=None, public_key=None)
    plugin.enabled, plugin.client = True, object()
    updates = []
    context = SimpleNamespace(agent_name="author_researcher")
    plugin._generations[plugin._branch_key(context)] = SimpleNamespace(
        update=lambda **kw: updates.append(kw), end=lambda: None
    )
    (answer,) = await _ask(with_search_retry(
        _fake(_response("from memory"), _response("found", searched=True)), "author_researcher", any_unsearched=True
    ))
    await plugin.after_model_callback(callback_context=context, llm_response=answer)
    assert updates[-1]["metadata"]["search_retry"] == "searched"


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
        "core.flows.discovery.create_book_to_place_discovery_workflow", lambda *a, **k: Workflow(name="stub_workflow")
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

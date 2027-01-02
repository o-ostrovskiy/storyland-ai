"""ADR #53: requests for the same book share one discovery run.

Offline. The real discovery graph runs on a scripted model that stops at a
gate, so each test decides who is in the middle of a run when another reader
arrives, leaves or meets an error.
"""

import asyncio

import pytest
from sse_starlette.sse import EventSourceResponse

from agents.prompts import load_prompts
from agents.saved_research import work_id
from api.streaming import discover_stream
from common.author_key import author_key
from core.events import JobStarted, MetadataReady, ProgressEvent, RegionsReady, WorkflowComplete, WorkflowError
from core.executor import APP_NAME, WorkflowExecutor
from core.session_state import SessionStateAccessor
from models.work import WorkRef
from tests.unit.test_research_store import BOOK, RESEARCHERS, ScriptedLlm, World, _keys

REBECCA = ("Rebecca", "Daphne du Maurier")
SHORT = 5  # seconds no test should come near


class GatedLlm(ScriptedLlm):
    """The scripted model; the agent named in ``world.stop_at`` waits at the gate."""

    async def generate_content_async(self, llm_request, stream=False):
        async for response in super().generate_content_async(llm_request, stream):
            if self.world.calls[-1] == self.world.stop_at:
                self.world.waiting.set()
                await self.world.gate.wait()
                if self.world.failures:
                    raise self.world.failures.pop()
            yield response


class Desk(World):
    """A ``World`` with the Discovery cache on, and readers that run as tasks."""

    def __init__(self, monkeypatch, stop_at="book_context_researcher", **config):
        super().__init__(monkeypatch, cache_enabled=True, **{"research_store_enabled": False, **config})
        self.stop_at = stop_at
        self.gate, self.waiting, self.failures = asyncio.Event(), asyncio.Event(), []
        model = GatedLlm(model="gemini-test", world=self)
        self.executor._model = self.executor._research_model = model

    def reader(self, title="Rebecca", author="Daphne du Maurier", user="u", **kwargs):
        events = []

        async def read():
            async for event in self.executor.discover(
                book_title=title, author=author, user_id=user, **kwargs
            ):
                events.append(event)

        task = asyncio.create_task(read())
        task.events = events
        return task

    async def first_reader(self, *args, **kwargs):
        """A reader whose run has reached the gate."""
        task = self.reader(*args, **kwargs)
        await asyncio.wait_for(self.waiting.wait(), SHORT)
        self.waiting.clear()
        return task

    async def arrive(self, *args, **kwargs):
        """A reader who came second and has had time to settle."""
        task = self.reader(*args, **kwargs)
        for _ in range(50):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        return task

    async def finish(self, *tasks):
        self.gate.set()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), SHORT)

    def searches(self):
        return sorted(c for c in self.calls if c.endswith("_researcher"))

    async def state(self, task, user="u"):
        session = await self.executor.session_service.get_session(
            app_name=APP_NAME, user_id=user, session_id=job(task)
        )
        return SessionStateAccessor(session.state)


def job(task):
    return next(e.job_id for e in task.events if isinstance(e, JobStarted))


def got(task, kind):
    return [e for e in task.events if isinstance(e, kind)]


def steps(task):
    return [e.step for e in got(task, ProgressEvent)]


# --- sharing -----------------------------------------------------------------------


async def test_two_simultaneous_requests_make_one_run(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader(user="a")
    second = await desk.arrive(user="b")
    await desk.finish(first, second)

    assert desk.searches() == RESEARCHERS, "each researcher was asked once, for two readers"
    assert job(first) != job(second)
    assert got(first, RegionsReady)[0].regions == got(second, RegionsReady)[0].regions != []
    assert got(second, RegionsReady)[0].job_id == got(second, WorkflowComplete)[0].job_id == job(second)
    assert steps(second) == steps(first), "the waiting reader sees the same progress"
    assert len(got(second, MetadataReady)) == 1
    # Each session can be composed on its own.
    mine, theirs = await desk.state(first, "a"), await desk.state(second, "b")
    assert mine.regions == theirs.regions != []
    assert mine.landmark_discovery == theirs.landmark_discovery is not None
    assert theirs.discovery_verification_ran
    assert mine.regions[0] is not theirs.regions[0]
    assert len(desk.executor._shared_runs) == 0


async def test_a_late_reader_sees_the_steps_that_already_happened(monkeypatch):
    desk = Desk(monkeypatch, stop_at="region_analyzer")
    first = await desk.first_reader()
    second = await desk.arrive()
    assert steps(second) == steps(first) and len(steps(second)) > 2
    await desk.finish(first, second)
    assert desk.searches() == RESEARCHERS


async def test_many_readers_share_one_run(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    others = [await desk.arrive() for _ in range(5)]
    await desk.finish(first, *others)
    assert desk.searches() == RESEARCHERS
    assert len({job(t) for t in (first, *others)}) == 6
    assert all(got(t, RegionsReady) for t in others)


async def test_dame_shares_the_run_and_each_reader_keeps_the_name_as_typed(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    second = await desk.arrive(author="Dame Daphne Du Maurier")
    await desk.finish(first, second)
    assert desk.searches() == RESEARCHERS
    assert got(second, MetadataReady)[0].metadata["author"] == "Dame Daphne Du Maurier"
    assert (await desk.state(second)).author == "Dame Daphne Du Maurier"
    assert (await desk.state(first)).author == "Daphne du Maurier"


async def test_a_pace_does_not_search_the_book_again(monkeypatch):
    """The Rebecca and The Notebook repeats: search_book_places, then plan_trip."""
    desk = Desk(monkeypatch)
    desk.gate.set()
    await desk.finish(desk.reader())
    planned = desk.reader(preferences={"preferred_pace": "moderate"})
    await desk.finish(planned)
    assert desk.searches() == RESEARCHERS
    assert (await desk.state(planned)).user_preferences == {"preferred_pace": "moderate"}


@pytest.mark.parametrize(
    "other",
    [
        {"vibe": "rainy"},
        {"taste_context": {"titles": ["Emma"], "moods": []}},
        {"work": WorkRef(kind="film", title="Rebecca", creator="Daphne du Maurier")},
        {"author": "Alfred Tennyson"},
    ],
    ids=["vibe", "taste", "kind", "another author, same title"],
)
async def test_different_requests_stay_separate(monkeypatch, other):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    second = await desk.first_reader(**other)  # reaches the gate: it runs on its own
    assert len(desk.executor._shared_runs) == 2
    await desk.finish(first, second)
    assert desk.calls.count("book_context_researcher") == 2


async def test_runs_are_not_shared_with_the_cache_off(monkeypatch):
    """An eval that repeats a book needs separate runs."""
    desk = Desk(monkeypatch)
    desk.executor._cache_enabled = False
    first, second = await desk.first_reader(), await desk.first_reader()
    await desk.finish(first, second)
    assert desk.calls.count("book_context_researcher") == 2


# --- the first run ends without a result -------------------------------------------


async def test_the_first_is_cancelled_and_a_waiting_one_takes_over(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    second, third = await desk.arrive(), await desk.arrive()
    first.cancel()
    await asyncio.wait_for(desk.waiting.wait(), SHORT)  # a second run reached the gate
    assert len(desk.executor._shared_runs) == 1
    await desk.finish(first, second, third)

    assert first.cancelled() and (await desk.state(first)).failed
    assert desk.calls.count("book_context_researcher") == 2, "one takes over, the other follows it"
    for task in (second, third):
        assert len(got(task, RegionsReady)) == 1 and not got(task, WorkflowError)
        assert len(steps(task)) == len(set(steps(task))), "no step is shown twice"
    assert len(desk.executor._shared_runs) == 0


async def test_the_first_fails_and_a_waiting_one_takes_over(monkeypatch):
    desk = Desk(monkeypatch)
    desk.failures.append(RuntimeError("upstream exploded"))
    first = await desk.first_reader()
    second, third = await desk.arrive(), await desk.arrive()
    await desk.finish(first, second, third)
    assert got(first, WorkflowError) and not got(first, RegionsReady)
    assert desk.calls.count("book_context_researcher") == 2
    assert all(got(t, RegionsReady) and not got(t, WorkflowError) for t in (second, third))
    assert len(desk.executor._shared_runs) == 0


async def test_every_run_fails_and_every_reader_gets_an_answer(monkeypatch):
    desk = Desk(monkeypatch)
    desk.failures += [RuntimeError("upstream exploded") for _ in range(3)]
    tasks = [await desk.first_reader(), await desk.arrive(), await desk.arrive()]
    await desk.finish(*tasks)
    for task in tasks:
        assert got(task, WorkflowError) and got(task, WorkflowComplete)
    assert len(desk.executor._shared_runs) == 0


async def test_a_result_that_may_not_be_cached_is_not_shared(monkeypatch):
    """ai-private#150: a film whose landmark search did not run."""
    desk = Desk(monkeypatch)
    film = {"work": WorkRef(kind="film", title="Rebecca", creator="Alfred Hitchcock"), "author": "Alfred Hitchcock"}
    desk.unsearched.add("landmark_researcher")
    monkeypatch.setattr("core.flows.discovery.keep_evidenced_screen_regions", lambda analysis, *_: (analysis, []))
    first = await desk.first_reader(**film)
    second = await desk.arrive(**film)
    await desk.finish(first, second)
    assert got(first, RegionsReady) and got(second, RegionsReady)
    assert desk.calls.count("book_context_researcher") == 2


async def test_a_waiting_reader_leaves_and_the_others_carry_on(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    second, third = await desk.arrive(), await desk.arrive()
    second.cancel()
    await desk.finish(first, second, third)
    assert second.cancelled() and (await desk.state(second)).failed
    assert got(first, RegionsReady) and got(third, RegionsReady)
    assert desk.searches() == RESEARCHERS


async def test_a_waiting_reader_gives_up_at_the_workflow_timeout(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    desk.executor._config.workflow_timeout = 0.1
    second = desk.reader()
    await asyncio.wait_for(second, SHORT)
    assert got(second, WorkflowError)[0].error_type == "WorkflowTimeoutError"
    assert (await desk.state(second)).failed
    await desk.finish(first)
    assert got(first, RegionsReady), "its own timeout is not the other reader's"


async def test_a_closed_page_hands_the_run_over(monkeypatch):
    """The real SSE response: the first reader's connection drops mid-run."""
    desk = Desk(monkeypatch)
    gone = asyncio.Event()

    async def receive():
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    stream = discover_stream(
        book_title=REBECCA[0], author=REBECCA[1], preferences=None, user_id="u", executor=desk.executor
    )
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": "/", "headers": []}
    page = asyncio.create_task(EventSourceResponse(stream)(scope, receive, send))
    await asyncio.wait_for(desk.waiting.wait(), SHORT)
    desk.waiting.clear()
    second = await desk.arrive()
    gone.set()
    await asyncio.wait_for(desk.waiting.wait(), SHORT)
    await desk.finish(page, second)
    assert got(second, RegionsReady)
    assert len(desk.executor._shared_runs) == 0


async def test_a_reader_closed_between_events_frees_the_run(monkeypatch):
    desk = Desk(monkeypatch)
    desk.gate.set()
    events = desk.executor.discover(book_title=REBECCA[0], author=REBECCA[1])
    async for event in events:
        if isinstance(event, ProgressEvent):
            break
    assert len(desk.executor._shared_runs) == 1
    await events.aclose()
    assert len(desk.executor._shared_runs) == 0


# --- the author's name -------------------------------------------------------------


@pytest.mark.parametrize(
    "typed",
    ["Dame Daphne Du Maurier", "DAPHNE DU MAURIER", " Daphne  du Maurier ", "Daphné du Maurier", "Daphne du-Maurier."],
)
def test_one_author_has_one_key(typed):
    assert author_key(typed) == author_key("Daphne du Maurier") == "daphne du maurier"
    key = WorkflowExecutor._discovery_cache_key
    assert key("Rebecca", typed, None) == key("Rebecca", "Daphne du Maurier", None)


@pytest.mark.parametrize(
    "one, other",
    [
        ("Haruki Murakami", "Ryu Murakami"),
        ("Alexandre Dumas", "Alexandre Dumas fils"),
        ("Jane Austen", "J. Austen"),
        ("Jane Austen", ""),
        ("Sir Gawain", "Gawain"),
        ("Lord Dunsany", "Dunsany"),
        ("Лев Толстой", "Алексей Толстой"),
        ("村上春樹", "村上龍"),
        ("***", ""),
    ],
)
def test_two_authors_have_two_keys(one, other):
    assert author_key(one) != author_key(other)


def test_a_title_is_not_enough_to_match():
    key = WorkflowExecutor._discovery_cache_key
    assert key("Norwegian Wood", "Haruki Murakami", None) != key("Norwegian Wood", "Jerri Holan", None)


def test_saved_research_matches_the_same_spellings():
    """The research store agrees with the Discovery cache, so neither splits a book."""
    prompts = load_prompts()
    typed = BOOK.model_copy(update={"creator": "Sir James  JOYCE"})
    assert work_id(typed) == work_id(BOOK)
    assert _keys(prompts, work=typed) == _keys(prompts)
    other = BOOK.model_copy(update={"creator": "Alfred Tennyson"})
    assert not set(_keys(prompts, work=other).values()) & set(_keys(prompts).values())

"""ADR #56: an answer says whether it came from the cache, and ``cache_only`` asks for a cached answer or none.

Offline. The real discovery graph runs on the scripted model of
``test_shared_runs``, whose ``calls`` list says which agents reached a model.
"""

import json
from contextlib import asynccontextmanager

import httpx
import pytest

from api.dependencies import AppState
from api.models import DiscoverRequest, PlaceToBookRequest
from api.ratelimit import InFlightLimiter, SlidingWindowRateLimiter
from core.cache import TTLCache
from core.events import JobStarted, MetadataReady, NotCached, RegionsReady, WorkflowComplete, WorkflowError
from core.place_to_book import PlaceToBookResolver, cache_key
from models.work import WorkRef
from tests.unit.test_shared_runs import Desk, got

BOOK = {"book_title": "Rebecca", "author": "Daphne du Maurier"}
FILM = {
    "book_title": "Rebecca", "author": "Alfred Hitchcock",
    "work": WorkRef(kind="film", title="Rebecca", creator="Alfred Hitchcock"),
}


class Counter(Desk):
    """An open desk (nothing waits at a gate) that counts the sessions it creates."""

    def __init__(self, monkeypatch, **config):
        super().__init__(monkeypatch, stop_at=None, **config)
        self.sessions = 0
        create = self.executor.session_service.create_session

        async def counted(**kwargs):
            self.sessions += 1
            return await create(**kwargs)

        monkeypatch.setattr(self.executor.session_service, "create_session", counted)

    async def ask(self, **kwargs):
        """One discover; the model calls and sessions counted are its own."""
        self.calls.clear()
        self.sessions = 0
        return [e async for e in self.executor.discover(**{**BOOK, **kwargs})]

    def assert_refused(self, events):
        assert events == [NotCached()], "one explicit answer, with no job to compose from"
        assert self.calls == [] and self.sessions == 0
        assert len(self.executor._shared_runs) == 0


def regions(events):
    (event,) = [e for e in events if isinstance(e, RegionsReady)]
    return event


# --- discover ----------------------------------------------------------------------


async def test_a_fresh_run_says_false_and_the_repeat_says_true(monkeypatch):
    desk = Counter(monkeypatch)
    fresh = regions(await desk.ask())
    assert fresh.cached is False and desk.calls
    repeat = regions(await desk.ask())
    assert repeat.cached is True and desk.calls == []
    assert repeat.regions == fresh.regions != []


async def test_a_reader_who_shares_anothers_run_searched_nothing(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader(user="a")
    second = await desk.arrive(user="b")
    await desk.finish(first, second)
    assert got(first, RegionsReady)[0].cached is False
    assert got(second, RegionsReady)[0].cached is True


async def test_cache_only_hit_answers_like_a_normal_hit(monkeypatch):
    desk = Counter(monkeypatch)
    await desk.ask()
    normal = await desk.ask()
    only = await desk.ask(cache_only=True)
    assert [type(e) for e in only] == [type(e) for e in normal] == [
        JobStarted, MetadataReady, RegionsReady, WorkflowComplete,
    ]
    assert regions(only).cached is True
    assert regions(only).regions == regions(normal).regions
    assert desk.calls == [] and desk.sessions == 1
    # The job can be composed, with the grounding a normal hit has.
    task = type("Task", (), {"events": only})
    state = await desk.state(task, user="default")
    assert state.regions and state.landmark_discovery and state.discovery_verification_ran


async def test_cache_only_miss(monkeypatch):
    desk = Counter(monkeypatch)
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_cache_only_with_the_cache_off_is_a_miss(monkeypatch):
    desk = Counter(monkeypatch)
    await desk.ask()
    desk.executor._cache_enabled = False
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_an_expired_entry_is_a_miss(monkeypatch):
    desk = Counter(monkeypatch)
    now = [0.0]
    desk.executor._discovery_cache = TTLCache(ttl_seconds=60, max_entries=10, clock=lambda: now[0])
    await desk.ask()
    now[0] = 59
    assert regions(await desk.ask(cache_only=True)).cached is True
    now[0] = 60
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_an_entry_that_expires_during_the_answer_still_starts_no_run(monkeypatch):
    desk = Counter(monkeypatch)
    await desk.ask()
    cache, reads = desk.executor._discovery_cache, []
    read = cache.get

    async def once(key):
        reads.append(key)
        return await read(key) if len(reads) == 1 else None

    monkeypatch.setattr(cache, "get", once)
    assert regions(await desk.ask(cache_only=True)).cached is True
    assert desk.calls == []


async def test_a_cache_read_error_is_a_miss_for_everyone(monkeypatch):
    desk = Counter(monkeypatch)
    await desk.ask()

    async def broken(key):
        raise OSError("disk I/O error")

    monkeypatch.setattr(desk.executor._discovery_cache, "get", broken)
    desk.assert_refused(await desk.ask(cache_only=True))
    normal = await desk.ask()
    assert regions(normal).cached is False and desk.calls, "a normal discover searches instead of failing"


@pytest.mark.parametrize("entry", ["text", 7, ["a"], {}, {"region_analysis": None}, {"region_analysis": {"regions": []}}])
async def test_a_malformed_or_empty_entry_is_a_miss(monkeypatch, entry):
    desk = Counter(monkeypatch)

    async def odd(key):
        return entry

    monkeypatch.setattr(desk.executor._discovery_cache, "get", odd)
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_an_empty_discovery_is_never_a_cached_answer(monkeypatch):
    desk = Counter(monkeypatch)
    desk.answers["region_analyzer"] = {"regions": [], "analysis_note": ""}
    assert any(isinstance(e, WorkflowError) for e in await desk.ask())
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_an_upstream_error_leaves_nothing_cached(monkeypatch):
    desk = Counter(monkeypatch)
    desk.stop_at = "book_context_researcher"
    desk.gate.set()
    desk.failures.append(RuntimeError("upstream exploded"))
    assert any(isinstance(e, WorkflowError) for e in await desk.ask())
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_a_film_with_searched_landmarks_is_a_hit(monkeypatch):
    monkeypatch.setattr("core.flows.discovery.keep_evidenced_screen_regions", lambda analysis, *_: (analysis, []))
    desk = Counter(monkeypatch)
    assert regions(await desk.ask(**FILM)).cached is False
    assert regions(await desk.ask(**FILM, cache_only=True)).cached is True
    # The book of the same name is a different work.
    desk.assert_refused(await desk.ask(cache_only=True))


async def test_a_film_the_cache_may_not_serve_is_a_miss(monkeypatch):
    """ai-private#150: the entry exists, but its landmark search never ran."""
    monkeypatch.setattr("core.flows.discovery.keep_evidenced_screen_regions", lambda analysis, *_: (analysis, []))
    desk = Counter(monkeypatch)
    await desk.ask(**FILM)
    (key,) = desk.executor._discovery_cache._store
    entry = await desk.executor._discovery_cache.get(key)
    await desk.executor._discovery_cache.set(key, {**entry, "unverified_discovery": ["landmark_discovery"]})
    desk.assert_refused(await desk.ask(**FILM, cache_only=True))


async def test_cache_only_does_not_join_or_lead_a_run(monkeypatch):
    desk = Desk(monkeypatch)
    first = await desk.first_reader()
    asked = [e async for e in desk.executor.discover(**BOOK, cache_only=True)]
    assert asked == [NotCached()]
    await desk.finish(first)
    assert got(first, RegionsReady)


# --- the wire ------------------------------------------------------------------------


@pytest.fixture
def api(monkeypatch):
    """The real app over a real executor with a scripted model."""
    import api.dependencies as deps
    from api.app import create_app

    desk = Counter(monkeypatch)
    app = create_app()

    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app.router.lifespan_context = no_lifespan
    app.dependency_overrides[deps.verify_gateway_secret] = lambda: None
    app.dependency_overrides[deps.get_gateway_user_id] = lambda: "reader"
    monkeypatch.setattr(deps, "_app_state", AppState(
        config=desk.executor.config, executor=desk.executor,
        rate_limiter=SlidingWindowRateLimiter(max_requests=0, window_seconds=60),
        inflight_limiter=InFlightLimiter(max_in_flight=0),
    ))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def post(path, **body):
        response = await client.post(f"/api/v1/{path}", json=body)
        if path != "itinerary/discover":
            return response
        lines = [line for line in response.text.splitlines() if line]
        names = [line[7:] for line in lines if line.startswith("event: ")]
        return names, [json.loads(line[6:]) for line in lines if line.startswith("data: ")]

    post.desk = desk
    return post


async def test_the_stream_of_a_miss_a_fresh_run_and_a_hit(api):
    names, data = await api("itinerary/discover", **BOOK, cache_only=True)
    assert names == ["not_cached"] and data == [{"event": "not_cached"}]
    assert api.desk.calls == [] and api.desk.sessions == 0

    # An old caller sends neither field, and gets one extra key.
    names, data = await api("itinerary/discover", **BOOK)
    assert names[0] == "started" and names[-2:] == ["regions", "done"]
    assert set(data[-2]) == {"event", "job_id", "regions", "analysis_note", "cached"}
    assert data[-2]["cached"] is False

    names, data = await api("itinerary/discover", **BOOK, cache_only=True)
    assert names == ["started", "metadata", "regions", "done"]
    assert data[2]["cached"] is True and data[2]["regions"]
    assert data[2]["job_id"] == data[3]["job_id"] == data[0]["job_id"]


def test_cache_only_is_off_unless_asked_for():
    assert DiscoverRequest(**BOOK).cache_only is False
    assert PlaceToBookRequest(place="Lisbon").cache_only is False


# --- place to book ---------------------------------------------------------------------


class Places(PlaceToBookResolver):
    """The real resolver over a pipeline that counts its runs."""

    def __init__(self, books=6, **kwargs):
        super().__init__(model=object(), **kwargs)
        self.runs, self.books = 0, books

    async def _run_pipeline(self, place, place_qid=None):
        self.runs += 1
        if isinstance(self.books, Exception):
            raise self.books
        found = [
            {"title": f"Lantern {n}", "author": f"Writer {n}", "why_it_fits": "Lantern keepers cross the harbor.",
             "match_type": "literal", "maps_to": "Baixa"}
            for n in range(self.books)
        ]
        text = "Lantern keepers cross the harbor. " + " ".join(f"Lantern {n} by Writer {n}." for n in range(self.books))
        return found, {}, text, ["novels set in Lisbon"], None


async def test_place_says_whether_it_was_cached():
    places = Places()
    fresh = await places.resolve("Lisbon")
    again = await places.resolve("Lisbon")
    only = await places.resolve("Lisbon", cache_only=True)
    assert (fresh.cached, again.cached, only.cached) == (False, True, True)
    assert only.candidates == fresh.candidates != []
    assert places.runs == 1


async def test_place_cache_only_miss_runs_nothing_and_remembers_nothing():
    places = Places()
    miss = await places.resolve("Lisbon", cache_only=True)
    assert (miss.found, miss.cached, miss.candidates, miss.inconclusive) == (False, False, [], True)
    assert places.runs == 0 and len(places._cache) == 0
    assert (await places.resolve("Lisbon")).found, "the miss is not remembered as 'no books here'"


async def test_a_cached_no_books_here_is_a_hit():
    places = Places(books=0)
    await places.resolve("Nowhereton")
    only = await places.resolve("Nowhereton", cache_only=True)
    assert (only.found, only.cached, only.inconclusive) == (False, True, False)


async def test_place_expired_unreadable_and_failed_are_misses(monkeypatch):
    now = [0.0]
    places = Places(cache=TTLCache(ttl_seconds=60, max_entries=10, clock=lambda: now[0]))
    await places.resolve("Lisbon")
    now[0] = 31 * 24 * 60 * 60
    assert (await places.resolve("Lisbon", cache_only=True)).cached is False

    await places._cache.set(cache_key("Porto"), {"found": "maybe"})
    assert (await places.resolve("Porto", cache_only=True)).cached is False

    places.books = RuntimeError("upstream exploded")
    with pytest.raises(RuntimeError):
        await places.resolve("Faro")
    assert (await places.resolve("Faro", cache_only=True)).cached is False

    async def broken(key):
        raise OSError("disk I/O error")

    monkeypatch.setattr(places._cache, "get", broken)
    assert (await places.resolve("Lisbon", cache_only=True)).cached is False
    assert places.runs == 2


async def test_the_store_never_holds_the_flag():
    places = Places()
    await places.resolve("Lisbon")
    assert "cached" not in await places._cache.get(cache_key("Lisbon"))


async def test_an_entry_saved_before_the_inconclusive_field_reads_as_settled():
    """services#522: entries in the store predate the field; a saved answer is never inconclusive."""
    places = Places(books=0)
    await places.resolve("Nowhereton")
    entry = await places._cache.get(cache_key("Nowhereton"))
    assert entry.pop("inconclusive") is False
    await places._cache.set(cache_key("Nowhereton"), entry)
    only = await places.resolve("Nowhereton", cache_only=True)
    assert (only.cached, only.found, only.inconclusive) == (True, False, False)


async def test_the_place_endpoint_passes_cache_only_on(api, monkeypatch):
    import api.dependencies as deps

    places = Places()
    monkeypatch.setattr(deps, "_place_to_book_resolver", places)
    miss = (await api("place-to-book", place="Lisbon", cache_only=True)).json()
    assert (miss["cached"], miss["found"], miss["inconclusive"], places.runs) == (False, False, True, 0)
    fresh = (await api("place-to-book", place="Lisbon")).json()
    assert (fresh["cached"], fresh["found"], fresh["inconclusive"], places.runs) == (False, True, False, 1)
    hit = (await api("place-to-book", place="Lisbon", cache_only=True)).json()
    assert (hit["cached"], hit["found"], places.runs) == (True, True, 1)

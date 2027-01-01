"""ADR #54: every paid flow keeps its answer.

Offline. The real graphs run on a scripted model, so ``desk.calls`` counts the
calls that would have been paid for. Each test that says "a repeat" uses a second
reader with a session of their own.
"""

import copy
import dataclasses

import pytest

import agents.prompts as prompts_module
import core.cache_version as cv
from core.flows import book_recommendations, composition, expansion, local_atmosphere
from core.cache import build_side_flow_cache
from core.cache_version import SIDE_FLOWS, compute_cache_version, compute_side_flow_cache_version
from core.events import (
    BookRecommendationsReady, ExpansionReady, ItineraryReady, JobStarted, WorkflowComplete, WorkflowError,
)
from core.executor import APP_NAME
from core.session_state import SessionStateKeys as Keys
from core.types import ExecutorConfig
from tests.unit.test_research_store import ANSWERS, World

TITLE, AUTHOR = "Ulysses", "James Joyce"


def _stop(name, **fields):
    return {"name": name, "type": "landmark", "reason": "Bloom walks past it.", "time_of_day": "morning", **fields}


def _envelope(city, *stops):
    return {
        "itinerary": {
            "cities": [{
                "name": city, "country": "Ireland", "days_suggested": 1, "overview": "A walk.",
                "stops": [_stop(s) for s in stops],
            }] if stops else [],
            "summary_text": "A day out.",
        },
        "suggestions": [{"id": "model-id", "label": "More pubs", "action_prompt": f"Find pubs in {city}"}],
    }


def _recommendation(title):
    return {"title": title, "author": "Flann O'Brien", "reason": "Set in Dublin.", "recommendation_basis": "destination"}


FLOW_ANSWERS = {
    "trip_composer": _envelope("Dublin", "Sweny's Pharmacy"),
    "expansion_researcher": "Davy Byrne's, 21 Duke Street, Dublin.",
    "expansion_formatter": {
        "parent_city": "Dublin",
        "places": [_stop("Davy Byrne's", address="21 Duke Street, Dublin")],
        "suggestions": [{"id": "model-id", "label": "More museums", "action_prompt": "Find museums in Dublin"}],
    },
    "local_atmosphere_researcher": "The Dead Poet, 450 Amsterdam Avenue, New York.",
    "local_atmosphere_formatter": _envelope("New York", "The Dead Poet"),
    "book_recommendation_researcher": "At Swim-Two-Birds. The Third Policeman. Dubliners.",
    "book_recommendation_formatter": {
        "recommendations": [_recommendation(t) for t in ("At Swim-Two-Birds", "The Third Policeman", "Dubliners")],
    },
}
FACTORIES = (
    (composition, "create_book_to_place_composition_workflow"), (expansion, "create_expansion_workflow"),
    (local_atmosphere, "create_local_atmosphere_workflow"), (book_recommendations, "create_book_recommendation_workflow"),
)


class FlowDesk(World):
    """A ``World`` with the caches on, whose model answers every flow's agents."""

    def __init__(self, monkeypatch, **config):
        super().__init__(monkeypatch, **{"cache_enabled": True, "research_store_enabled": False, **config})
        self.answers.update(copy.deepcopy(FLOW_ANSWERS))
        self.instructions = {}
        for module, name in FACTORIES:
            monkeypatch.setattr(module, name, self._watched(getattr(module, name)))

    def _watched(self, factory):
        def build(*args, **kwargs):
            workflow = factory(*args, **kwargs)
            self.instructions = {
                node.name: node.instruction
                for edge in workflow.edges for node in edge if hasattr(node, "instruction")
            }
            return workflow

        return build

    async def run(self, flow, *args, **kwargs):
        """Run one flow; returns (its events, the agents that reached the model)."""
        self.calls.clear()
        events = [e async for e in getattr(self.executor, flow)(*args, **kwargs)]
        return events, list(self.calls)

    async def journey(self, title=TITLE, author=AUTHOR, region=1, **kwargs):
        """A reader with a composed journey; returns (job id, composer calls)."""
        events, _ = await self.run("discover", title, author, **kwargs)
        job = next(e.job_id for e in events if isinstance(e, JobStarted))
        events, calls = await self.run("compose", job, [region])
        assert not errors(events)
        return job, calls

    async def expand(self, job):
        chip = (await self.state(job))[Keys.LAST_SUGGESTIONS][0]
        return await self.run("expand", job, chip["id"], chip["label"], "ignored")

    async def recommend(self, job):
        chip = (await self.state(job))[Keys.BOOK_RECOMMENDATION_CHIP_ID]
        return await self.run("recommend_books", job, chip, "Find books like this", "")

    async def outing(self, title=TITLE, author=AUTHOR, label="New York, NY", lat=40.7, lng=-74.0, **kwargs):
        return await self.run("local_atmosphere", title, author, label, lat, lng, **kwargs)

    async def state(self, job):
        session = await self.executor.session_service.get_session(
            app_name=APP_NAME, user_id="default", session_id=job
        )
        return dict(session.state)


def errors(events):
    return [e for e in events if isinstance(e, WorkflowError)]


def ready(events, kind):
    return next(e for e in events if isinstance(e, kind))


def job_of(events):
    return ready(events, JobStarted).job_id


def without_ids(value):
    """``value`` with every id the server mints per call blanked out."""
    if isinstance(value, dict):
        return {
            k: "<id>" if k in ("id", "action_id", Keys.BOOK_RECOMMENDATION_CHIP_ID) else without_ids(v)
            for k, v in value.items()
        }
    return [without_ids(v) for v in value] if isinstance(value, list) else value


async def a_repeat(desk, flow):
    """Run ``flow`` for two readers; returns ((events, calls, state) of each)."""
    results = []
    for _ in range(2):
        if flow == "local_atmosphere":
            events, calls = await desk.outing()
            job = job_of(events)
        else:
            job, _ = await desk.journey()
            events, calls = await (desk.expand(job) if flow == "expand" else desk.recommend(job))
        results.append((events, calls, await desk.state(job)))
    return results


READY = {
    "expand": (ExpansionReady, "expansion"),
    "local_atmosphere": (ItineraryReady, "local_atmosphere"),
    "recommend_books": (BookRecommendationsReady, "book_recommendation"),
}


# --- each side flow on a repeat ------------------------------------------------------


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_a_repeat_makes_no_model_call_and_leaves_the_same_session(monkeypatch, flow):
    desk = FlowDesk(monkeypatch)
    (fresh, paid, fresh_state), (hit, calls, hit_state) = await a_repeat(desk, flow)
    kind, agent = READY[flow]
    assert {f"{agent}_researcher", f"{agent}_formatter"} <= set(paid)
    assert calls == []
    assert not errors(fresh) and not errors(hit)
    assert without_ids(dataclasses.asdict(ready(hit, kind))) == without_ids(dataclasses.asdict(ready(fresh, kind)))
    fresh_state.pop(Keys.RESEARCH_SOURCE, None)  # discover() writes it on a live run only
    assert without_ids(hit_state) == without_ids(fresh_state)
    assert not hit_state.get(Keys.EXPANSION_IN_PROGRESS) and not hit_state.get(Keys.BOOK_RECS_IN_PROGRESS)
    assert ready(hit, WorkflowComplete).token_usage is None


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_an_answer_without_a_search_is_not_kept(monkeypatch, flow):
    desk = FlowDesk(monkeypatch)
    desk.unsearched = {f"{READY[flow][1]}_researcher"}
    _, (hit, calls, _) = await a_repeat(desk, flow)
    assert calls and not errors(hit)
    assert len(desk.executor._side_flow_cache) == 0


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_caching_off_saves_nothing(monkeypatch, flow):
    desk = FlowDesk(monkeypatch, cache_enabled=False)
    _, (_, calls, _) = await a_repeat(desk, flow)
    assert calls
    assert len(desk.executor._side_flow_cache) == 0


class _BrokenCache:
    async def get(self, key):
        raise OSError("disk gone")

    async def set(self, key, value, ttl_seconds=None):
        raise OSError("disk gone")


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_a_cache_fault_never_breaks_a_flow(monkeypatch, flow):
    desk = FlowDesk(monkeypatch)
    desk.executor._side_flow_cache = _BrokenCache()
    for events, calls, _ in await a_repeat(desk, flow):
        assert calls and not errors(events)


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_a_saved_answer_the_guards_now_refuse_is_asked_again(monkeypatch, flow):
    desk = FlowDesk(monkeypatch)
    (fresh, _, _), _ = await a_repeat(desk, flow)
    cache = desk.executor._side_flow_cache
    (key,) = list(cache._store)
    good = await cache.get(key)
    for broken in ("not a dict", {"state": dict.fromkeys(good["state"], {"places": "broken"})}):
        await cache.set(key, broken)
        (events, calls, _), (_, again, _) = await a_repeat(desk, flow)
        assert calls and not errors(events)
        kind = READY[flow][0]
        assert without_ids(dataclasses.asdict(ready(events, kind))) == without_ids(
            dataclasses.asdict(ready(fresh, kind))
        )
        assert again == [], "the fresh answer replaced the broken one"


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_two_spellings_of_a_book_share_the_answer(monkeypatch, flow):
    desk = FlowDesk(monkeypatch)
    typed = {"title": "ULYSSES: A Novel", "author": "James  Joyce"}
    if flow == "local_atmosphere":
        await desk.outing()
        assert (await desk.outing(**typed))[1] == []
        assert (await desk.outing(title="Dubliners"))[1] != []
        return
    act = desk.expand if flow == "expand" else desk.recommend
    job, _ = await desk.journey()
    await act(job)
    job, composed = await desk.journey(**typed)
    assert composed == []
    assert (await act(job))[1] == []


# --- what each flow must not keep or share ----------------------------------------------


async def test_an_expansion_that_found_nothing_new_is_not_kept(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["expansion_formatter"]["places"] = [_stop("Sweny's Pharmacy")]  # already in the journey
    (events, _, _), (_, calls, _) = await a_repeat(desk, "expand")
    assert ready(events, ExpansionReady).places == []
    assert calls and len(desk.executor._side_flow_cache) == 0


async def test_an_outing_with_no_place_is_not_kept(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["local_atmosphere_formatter"] = _envelope("New York")
    _, (_, calls, _) = await a_repeat(desk, "local_atmosphere")
    assert calls and len(desk.executor._side_flow_cache) == 0


async def test_a_failed_run_is_not_kept_and_frees_the_job(monkeypatch):
    desk = FlowDesk(monkeypatch)
    job, _ = await desk.journey()
    good = desk.answers["expansion_formatter"]
    desk.answers["expansion_formatter"] = "not json"
    events, _ = await desk.expand(job)
    assert errors(events) and len(desk.executor._side_flow_cache) == 0
    desk.answers["expansion_formatter"] = good
    events, calls = await desk.expand(job)
    assert calls and not errors(events)


async def test_a_second_expansion_is_a_question_of_its_own(monkeypatch):
    """The places already in the journey reach the prompt, so they are in the key."""
    desk = FlowDesk(monkeypatch)
    # The same chip again: only the places already there tell the two runs apart.
    desk.answers["expansion_formatter"]["suggestions"][0]["action_prompt"] = "Find pubs in Dublin"
    jobs = [(await desk.journey())[0] for _ in range(2)]
    for job in jobs:
        await desk.expand(job)
    desk.answers["expansion_formatter"]["places"] = [_stop("Chester Beatty", address="Dublin Castle, Dublin")]
    first, calls = await desk.expand(jobs[0])
    assert calls
    second, calls = await desk.expand(jobs[1])
    assert calls == []
    assert [p["name"] for p in ready(second, ExpansionReady).places] == ["Chester Beatty"]
    state = await desk.state(jobs[1])
    assert state[Keys.EXPANSION_COUNT] == 2
    assert [s["name"] for s in state[Keys.FINAL_ITINERARY]["cities"][0]["stops"]] == [
        "Sweny's Pharmacy", "Davy Byrne's", "Chester Beatty",
    ]
    newcomer, calls = await desk.expand((await desk.journey())[0])
    assert calls == []
    assert [p["name"] for p in ready(newcomer, ExpansionReady).places] == ["Davy Byrne's"]


async def test_chips_from_a_saved_expansion_belong_to_the_job(monkeypatch):
    desk = FlowDesk(monkeypatch)
    (fresh, _, _), (hit, _, state) = await a_repeat(desk, "expand")
    mine = {c["id"] for c in ready(hit, ExpansionReady).suggestions}
    assert mine == {c["id"] for c in state[Keys.LAST_SUGGESTIONS]} and "model-id" not in mine
    assert mine.isdisjoint(c["id"] for c in ready(fresh, ExpansionReady).suggestions)


async def test_an_outing_is_keyed_on_the_place_and_radius_the_model_is_told(monkeypatch):
    desk = FlowDesk(monkeypatch)
    await desk.outing()
    assert (await desk.outing(lat=40.71, lng=-74.01))[1] == [], "coordinates reach no prompt"
    assert (await desk.outing(label="Boston, MA"))[1]
    assert (await desk.outing(radius_km=20))[1]
    assert not any("New York" in key for key in desk.executor._side_flow_cache._store)


async def test_guards_run_again_on_saved_recommendations(monkeypatch):
    """The saved answer is the model's own, with the research it is checked against."""
    desk = FlowDesk(monkeypatch)
    desk.answers["book_recommendation_formatter"]["recommendations"].append(_recommendation("Invented Nonsense"))
    (fresh, _, _), (hit, calls, _) = await a_repeat(desk, "recommend_books")
    assert calls == []
    for events in (fresh, hit):
        titles = [r["title"] for r in ready(events, BookRecommendationsReady).recommendations]
        assert len(titles) == 3 and "Invented Nonsense" not in titles
    (saved,) = [v for _, v in desk.executor._side_flow_cache._store.values()]
    assert len(saved["state"][Keys.LAST_BOOK_RECOMMENDATIONS]["recommendations"]) == 4


# --- the compose cache, from a fresh discovery (ai-private#131) ----------------------------


@pytest.mark.parametrize("keyless", [False, True])
async def test_the_second_reader_of_any_region_pays_for_nothing(monkeypatch, keyless):
    """The first reader's discovery ran live, the second one's came from the cache."""
    desk = FlowDesk(monkeypatch)
    first = copy.deepcopy(ANSWERS["region_analyzer"]["regions"][0])
    second = {**copy.deepcopy(first), "region_id": 2, "region_name": "Trieste, Italy", "country_code": "IT",
              "primary_locality": "Trieste", "cities": [{"name": "Trieste", "country": "Italy"}]}
    desk.answers["city_formatter"] = {"cities": [
        {"name": "Dublin", "country": "Ireland", "relevance": "Bloom walks it."},
        {"name": "Trieste", "country": "Italy", "relevance": "Joyce lived there."},
    ]}
    if keyless:  # a region with no place_key: null in a replay, absent in a fresh run
        del first["primary_locality"], second["primary_locality"]
    desk.answers["region_analyzer"] = {"regions": [first, second], "analysis_note": ""}
    for region in (2, 1):
        assert (await desk.journey(region=region))[1] == ["trip_composer"]
        assert (await desk.journey(region=region))[1] == []
    assert len(desk.executor._compose_cache) == 2


# --- the namespaces ----------------------------------------------------------------------


def _versions():
    return {flow: compute_side_flow_cache_version(flow, "m") for flow in SIDE_FLOWS}


def _moved(before):
    return {flow for flow, version in _versions().items() if version != before[flow]}


@pytest.mark.parametrize("flow", SIDE_FLOWS)
def test_a_prompt_change_empties_its_own_flow_only(monkeypatch, flow):
    before, discovery = _versions(), compute_cache_version("m")
    real = prompts_module.load_prompts()
    for agent in SIDE_FLOWS[flow].agents:
        edited = dataclasses.replace(real, **{agent: getattr(real, agent) + " One more rule."})
        with monkeypatch.context() as patch:
            patch.setattr(prompts_module, "load_prompts", lambda edited=edited: edited)
            assert _moved(before) == {flow}, agent
    with monkeypatch.context() as patch:
        edited = dataclasses.replace(real, trip_composer="x", city_researcher="x", place_to_book_researcher="x")
        patch.setattr(prompts_module, "load_prompts", lambda: edited)
        assert _moved(before) == set()
    agent_module = SIDE_FLOWS[flow].modules[0]
    source = cv._module_source
    monkeypatch.setattr(cv, "_module_source", lambda name: source(name) + "#edit" * (name == agent_module))
    assert _moved(before) == {flow}
    assert compute_cache_version("m") == discovery


@pytest.mark.parametrize("flow", SIDE_FLOWS)
def test_the_model_and_unreadable_prompts_move_a_namespace(monkeypatch, flow):
    before = compute_side_flow_cache_version(flow, "m")
    assert before != compute_side_flow_cache_version(flow, "other")

    def broken():
        raise OSError("no file")

    monkeypatch.setattr(prompts_module, "load_prompts", broken)
    assert compute_side_flow_cache_version(flow, "m") != before


@pytest.mark.parametrize("flow", SIDE_FLOWS)
async def test_every_prompt_a_flow_reads_is_in_its_namespace(monkeypatch, flow):
    """Fails when a flow starts to use a prompt text that SIDE_FLOWS does not list."""
    desk = FlowDesk(monkeypatch)
    job = None if flow == "local_atmosphere" else (await desk.journey())[0]
    read = {"agents": set(), "messages": set(), "blocks": set()}
    real = prompts_module.load_prompts()

    class Watched:
        def __getattr__(self, name):
            # ai-private#153: `version` names the prompt set, not an agent instruction.
            if name != "version":
                read["agents"].add(name)
            return getattr(real, name)

    def watch(module, name, kind, found):
        original = getattr(module, name)
        monkeypatch.setattr(module, name, lambda key, *a: (read[kind].add(key), original(key, *a))[1], raising=found)

    import agents.book_context_agent as book_context
    import agents.orchestrator as orchestrator
    import core.prompts as core_prompts

    monkeypatch.setattr(orchestrator, "load_prompts", lambda *a: Watched())
    watch(book_context, "prompt_block", "blocks", True)
    watch(prompts_module, "prompt_block", "blocks", True)
    watch(core_prompts, "_message", "messages", True)
    await (desk.outing() if job is None else desk.expand(job) if flow == "expand" else desk.recommend(job))

    spec = SIDE_FLOWS[flow]
    assert read["agents"] == set(spec.agents)
    assert read["messages"] <= set(spec.messages)
    assert read["blocks"] <= set(spec.blocks)


def test_the_store_is_its_own_and_keeps_thirty_days(tmp_path):
    cache = build_side_flow_cache(
        ExecutorConfig(model_name="m", google_api_key="k", cache_backend="disk", cache_dir=str(tmp_path))
    )
    try:
        assert cache.directory == str(tmp_path / "side_flows")
        assert cache._ttl == 30 * 24 * 3600
    finally:
        cache.close()

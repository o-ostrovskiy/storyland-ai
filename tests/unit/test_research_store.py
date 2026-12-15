"""ADR #52: the research store.

Offline. The whole discovery graph runs on a scripted model, so these tests
count real researcher calls: a composer-only change keeps the research, a
landmark prompt change re-runs the landmark research alone, and an answer
without search receipts is never saved as verified.
"""

import dataclasses
import json
from datetime import datetime, timedelta, timezone

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

import agents.orchestrator as orchestrator
import core.executor as ex
from agents.prompts import load_prompts
from agents.saved_research import ResearchRun, finding_from_responses, replay, work_id
from common.search_grounding import extract_search_metadata, is_reused_research
from core.events import JobStarted, RegionsReady, WorkflowError
from core.executor import APP_NAME, WorkflowExecutor
from core.prompts import build_discovery_prompt
from core.research_places import build_places
from core.session_state import SessionStateAccessor
from core.types import ExecutorConfig
from models.research import PlaceEntity, SavedFinding
from models.work import WorkRef
from services.research_store import MAX_TTL_SECONDS, ResearchStore, build_research_store
from services.session_service import create_session_service

BOOK = WorkRef(kind="book", title="Ulysses", creator="James Joyce")
FILM = WorkRef(kind="film", title="The Great Gatsby", creator="Baz Luhrmann")
RESEARCHERS = ["author_researcher", "book_context_researcher", "city_researcher", "landmark_researcher"]

ANSWERS = {
    "book_context_researcher": "Ulysses by James Joyce is set in Dublin.",
    "city_researcher": "Dublin, Ireland.",
    "landmark_researcher": "Sweny's Pharmacy, 1 Lincoln Place: Bloom buys lemon soap.",
    "author_researcher": "James Joyce Centre, Dublin.",
    "book_context_formatter": {
        "matches_requested_book": True, "identified_title": "Ulysses", "identified_author": "James Joyce",
        "primary_locations": ["Dublin"], "themes": ["memory"],
    },
    "city_formatter": {"cities": [{"name": "Dublin", "country": "Ireland", "relevance": "Bloom walks it."}]},
    "landmark_formatter": {"landmarks": [{
        "name": "Sweny's Pharmacy", "city": "Dublin", "address": "1 Lincoln Place",
        "connection": "Bloom buys lemon soap here.", "landmark_type": "in_book",
    }]},
    "author_formatter": {"author_sites": [{"name": "James Joyce Centre", "type": "museum", "city": "Dublin"}]},
    "region_analyzer": {
        "regions": [{
            "region_id": 1, "region_name": "Dublin, Ireland", "country_code": "IE", "primary_locality": "Dublin",
            "cities": [{"name": "Dublin", "country": "Ireland"}], "estimated_days": 2,
            "travel_note": "On foot.", "highlights": "Sweny's Pharmacy",
        }],
        "analysis_note": "",
    },
}


def _answer(text, searched=True, **fields):
    metadata = types.GroundingMetadata(
        web_search_queries=["q1", "q2"],
        grounding_chunks=[types.GroundingChunk(web=types.GroundingChunkWeb(title="joyce.ie", uri="https://r/1"))],
        grounding_supports=[types.GroundingSupport(segment=types.Segment(end_index=len(text.encode())), grounding_chunk_indices=[0])],
    )
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        grounding_metadata=metadata if searched else None,
        finish_reason=types.FinishReason.STOP,
        **fields,
    )


class ScriptedLlm(BaseLlm):
    """One model for every agent; ``world.calls`` logs which agents reached it."""

    world: object

    async def generate_content_async(self, llm_request, stream=False):
        sent = str(llm_request.config.system_instruction)
        agent = next(name for name, text in self.world.instructions.items() if text in sent)
        self.world.calls.append(agent)
        answer = self.world.answers[agent]
        if isinstance(answer, dict):
            yield _answer(json.dumps(answer), searched=False)
        else:
            yield _answer(answer, searched=agent not in self.world.unsearched)


class World:
    """One executor, its scripted model and its prompt set."""

    def __init__(self, monkeypatch, **config):
        self.calls, self.unsearched = [], set()
        self.answers = dict(ANSWERS)
        self.prompts = load_prompts()
        real = orchestrator.create_book_to_place_discovery_workflow

        # The real graph and the real wiring; only the prompt set is ours.
        def build(*args, **kwargs):
            workflow = real(*args, prompts=self.prompts, **kwargs)
            self.instructions = {
                item.name: item.instruction
                for edge in workflow.edges for node in edge
                for item in (node if isinstance(node, tuple) else (node,)) if hasattr(item, "instruction")
            }
            return workflow

        monkeypatch.setattr(ex, "create_book_to_place_discovery_workflow", build)
        settings = {"cache_enabled": False, "research_store_enabled": True, **config}
        self.executor = WorkflowExecutor(
            config=ExecutorConfig(model_name="gemini-test", google_api_key="k", **settings),
            session_service=create_session_service(use_database=False),
            model=ScriptedLlm(model="gemini-test", world=self),
        )

    async def discover(self, title="Ulysses", author="James Joyce"):
        """Run once; returns (events, session state, researchers that reached the model)."""
        self.calls.clear()
        events = [e async for e in self.executor.discover(book_title=title, author=author)]
        job = next(e.job_id for e in events if isinstance(e, JobStarted))
        session = await self.executor.session_service.get_session(
            app_name=APP_NAME, user_id="default", session_id=job
        )
        asked = sorted(c for c in self.calls if c.endswith("_researcher"))
        return events, SessionStateAccessor(session.state), asked


def _change(prompts, *agents):
    return dataclasses.replace(prompts, **{a: getattr(prompts, a) + "\nOne more rule." for a in agents})


# --- what a run reuses -------------------------------------------------------------


async def test_a_composer_only_change_keeps_the_research(monkeypatch):
    world = World(monkeypatch)
    _, state, asked = await world.discover()
    assert asked == RESEARCHERS
    assert set(state.research_source.values()) == {"live"}

    world.prompts = _change(
        world.prompts, "trip_composer", "region_analyzer", "city_formatter", "landmark_formatter",
        "author_formatter", "book_context_formatter", "place_to_book_researcher", "expansion_researcher",
        "book_recommendation_researcher",
    )
    events, state, asked = await world.discover()
    assert asked == [], "no researcher may reach the model, so nothing is searched"
    assert {"landmark_formatter", "region_analyzer"} <= set(world.calls), "later steps run again"
    assert any(isinstance(e, RegionsReady) for e in events)
    assert state.research_source == dict.fromkeys(RESEARCHERS, "reused")
    assert state.unverified_discovery == [], "saved searched research still counts as verified"
    assert "Sweny's Pharmacy" in state.grounding_research_text


async def test_a_landmark_prompt_change_drops_only_the_landmark_research(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    world.prompts = _change(world.prompts, "landmark_researcher")
    _, state, asked = await world.discover()
    assert asked == ["landmark_researcher"]
    assert state.research_source["landmark_researcher"] == "live"
    assert state.research_source["city_researcher"] == "reused"


async def test_a_book_context_change_drops_the_research_built_on_it(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    world.prompts = _change(world.prompts, "book_context_researcher")
    assert (await world.discover())[2] == RESEARCHERS


async def test_unsearched_research_is_not_saved_as_verified(monkeypatch):
    world = World(monkeypatch)
    world.unsearched = {"landmark_researcher"}
    _, state, _ = await world.discover()
    assert state.research_source["landmark_researcher"] == "unsearched"
    places = await world.executor.research_store.places()
    assert {p.agent for p in places} == {"city_researcher", "author_researcher"}

    _, state, asked = await world.discover()
    assert asked == ["landmark_researcher"], "it is asked again, not replayed"
    assert state.unverified_discovery == ["landmark_discovery"]

    world.unsearched = set()
    _, state, _ = await world.discover()
    assert state.unverified_discovery == []


async def test_title_case_is_one_work_and_another_author_is_not(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    assert (await world.discover(title=" ULYSSES ", author="james joyce"))[2] == []
    world.answers["book_context_formatter"] = {
        **ANSWERS["book_context_formatter"], "identified_author": "Alfred Tennyson",
    }
    assert (await world.discover(author="Alfred Tennyson"))[2] == RESEARCHERS


async def test_research_on_the_wrong_book_is_not_saved(monkeypatch):
    world = World(monkeypatch)
    world.answers["book_context_formatter"] = {
        "matches_requested_book": False, "identified_title": "Dead Dead Demon", "identified_author": "Inio Asano",
        "primary_locations": [], "themes": [],
    }
    events, _, _ = await world.discover()
    assert any(isinstance(e, WorkflowError) for e in events)
    assert await world.executor.research_store.places() == []
    assert (await world.discover())[2] == RESEARCHERS


async def test_a_dead_end_on_saved_research_searches_again_next_time(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    world.answers["region_analyzer"] = {"regions": [], "analysis_note": ""}
    events, _, asked = await world.discover()
    assert asked == [] and any(isinstance(e, WorkflowError) for e in events)
    assert (await world.discover())[2] == RESEARCHERS


async def test_off_by_default_and_a_store_fault_never_breaks_discovery(monkeypatch):
    world = World(monkeypatch, research_store_enabled=False)
    assert world.executor.research_store is None
    await world.discover()
    assert (await world.discover())[2] == RESEARCHERS

    world = World(monkeypatch)
    world.executor.research_store.close()
    events, state, asked = await world.discover()
    assert any(isinstance(e, RegionsReady) for e in events)
    assert asked == RESEARCHERS and set(state.research_source.values()) == {"live"}


async def test_a_result_built_on_saved_research_keeps_only_the_days_left(monkeypatch):
    world = World(monkeypatch, cache_enabled=True)
    ttls = []

    async def remember(key, value, ttl_seconds=None):
        ttls.append(ttl_seconds)

    monkeypatch.setattr(world.executor._discovery_cache, "set", remember)
    store = world.executor.research_store
    await world.discover()
    start = datetime.now(timezone.utc)
    store._clock = lambda: start + timedelta(days=20)
    await world.discover()
    assert ttls[0] is None
    assert ttls[1] == pytest.approx(10 * 24 * 3600, abs=5)


# --- the key -----------------------------------------------------------------------


def _keys(prompts, work=BOOK, message=None, model="m", level=None, **inputs):
    message = message or build_discovery_prompt(work.title, work.creator, **inputs)
    run = ResearchRun(ResearchStore(None, 60, 10), work, message, vibe=inputs.get("vibe"))
    orchestrator.create_book_to_place_discovery_workflow(
        model, book_title=work.title, author=work.creator, prompts=prompts, work_kind=work.kind,
        research_run=run, research_thinking_level=level, **inputs,
    )
    return run.keys


@pytest.mark.parametrize("version", ["v9", "v10", "v11", "v12", "v13", "v14", "v15"])
def test_the_versions_that_changed_no_book_researcher_share_one_key(version):
    """The seven bumps that each emptied the Discovery cache would have kept the research."""
    assert _keys(load_prompts(version)) == _keys(load_prompts("v8"))


def test_every_research_input_is_in_the_key():
    prompts = load_prompts()
    base = _keys(prompts)
    changed = {
        "model": _keys(prompts, model="other"),
        "vibe": _keys(prompts, vibe="rainy"),
        "taste": _keys(prompts, taste_context={"titles": ["Dune"], "moods": []}),
        "message": _keys(prompts, message="other"),
        "kind": _keys(orchestrator.for_kind("film"), work=BOOK.model_copy(update={"kind": "film"})),
    }
    for name, keys in changed.items():
        assert not set(keys.values()) & set(base.values()), name
    thinking = _keys(prompts, level="low")
    assert {a for a in base if base[a] != thinking[a]} == {"city_researcher", "landmark_researcher"}


# --- findings ----------------------------------------------------------------------

IDENTITY = {"key": "k", "agent": "landmark_researcher", "model": "m", "work_id": "w", "found_at": "2026-12-15T00:00:00Z"}


def test_a_replay_carries_the_receipts_and_says_it_is_a_replay():
    finding = finding_from_responses([_answer("Sweny's")], **IDENTITY)
    response = replay(finding)
    live, saved = extract_search_metadata(_answer("Sweny's")), extract_search_metadata(response)
    assert (saved.queries, saved.sources) == (live.queries, live.sources)
    assert is_reused_research(response) and not is_reused_research(_answer("Sweny's"))
    assert response.usage_metadata is None


@pytest.mark.parametrize(
    "response",
    [
        _answer("from memory", searched=False),
        _answer("  "),
        _answer("cut").model_copy(update={"finish_reason": types.FinishReason.MAX_TOKENS}),
        _answer("x", error_code="503"),
        _answer("call:google:search{queries:[a]}"),
    ],
    ids=["unsearched", "empty", "cut-off", "error", "written-out-call"],
)
def test_answers_that_are_never_saved(response):
    assert finding_from_responses([response], **IDENTITY) is None


# --- places ------------------------------------------------------------------------


async def test_each_place_is_its_own_row_linked_to_the_work(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    places = {p.name: p for p in await world.executor.research_store.places(work_id(BOOK))}
    assert set(places) == {"Dublin", "Sweny's Pharmacy", "James Joyce Centre"}
    sweny = places["Sweny's Pharmacy"]
    assert (sweny.kind, sweny.role, sweny.city, sweny.country, sweny.address) == (
        "landmark", "in_book", "Dublin", "Ireland", "1 Lincoln Place",
    )
    assert (sweny.work_title, sweny.agent, sweny.scene) == (
        "Ulysses", "landmark_researcher", "Bloom buys lemon soap here.",
    )
    assert [s.title for s in sweny.sources] == ["joyce.ie"]
    assert places["James Joyce Centre"].label == "museum"


async def test_reformatting_replaces_the_places_and_keeps_their_date(monkeypatch):
    world = World(monkeypatch)
    await world.discover()
    store = world.executor.research_store
    found_at = (await store.places())[0].found_at
    start = datetime.now(timezone.utc)
    store._clock = lambda: start + timedelta(days=5)
    world.answers["landmark_formatter"] = {"landmarks": [{
        "name": "Sweny's", "city": "Dublin", "connection": "Lemon soap.", "landmark_type": "in_book",
    }]}
    await world.discover()
    places = await store.places()
    assert "Sweny's Pharmacy" not in {p.name for p in places} and "Sweny's" in {p.name for p in places}
    assert {p.found_at for p in places} == {found_at}


def _finding(agent, **fields):
    return SavedFinding(**{**IDENTITY, "agent": agent, "key": agent, "text": "t", **fields})


def test_sources_come_from_the_row_or_list_item_that_names_the_place():
    row = "| **Café Sweny** | 1 Lincoln Place |"
    item = "*   **Joyce Tower**\n    *   **Type:** Museum"
    text = f"Intro.\n{row}\n| **Davy Byrnes** | Duke Street |\n{item}\n*   **Grave**\n    *   Zurich"

    def at(fragment):
        start = text.encode().index(fragment.encode())
        return types.Segment(start_index=start, end_index=start + len(fragment.encode()))

    # What Gemini marks in a table row is only its last cell border.
    bar = text.encode().index(row.encode()) + len(row.encode()) - 1
    response = _answer(text)
    response.grounding_metadata = types.GroundingMetadata(
        web_search_queries=["q"],
        grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(title=t, uri=f"https://r/{t}")) for t in "abc"
        ],
        grounding_supports=[
            types.GroundingSupport(segment=s, grounding_chunk_indices=[i])
            for i, s in enumerate([types.Segment(start_index=bar, end_index=bar + 1), at("**Type:** Museum"), at("Zurich")])
        ],
    )
    finding = finding_from_responses([response], **IDENTITY)
    marks = [{"name": n, "city": "Dublin", "connection": "x"} for n in ("Café Sweny", "Joyce Tower", "Davy Byrnes")]
    places = build_places(BOOK, {"landmark_researcher": finding}, {"landmark_researcher": {"landmarks": marks}})
    assert {p.name: [s.title for s in p.sources] for p in places} == {
        "Café Sweny": ["a"], "Joyce Tower": ["b"], "Davy Byrnes": [],
    }


def test_a_disk_that_cannot_be_opened_falls_back_to_memory(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    config = ExecutorConfig(
        model_name="m", google_api_key="k", research_store_enabled=True, cache_backend="disk", cache_dir=str(blocker)
    )
    assert build_research_store(config) is not None


def test_film_locations_are_places_and_book_settings_are_not():
    context = {"filming_locations": ["Centennial Park, Sydney, Australia"], "story_locations": ["New York City, USA"]}
    findings = {"book_context_researcher": _finding("book_context_researcher")}
    places = build_places(FILM, findings, {"book_context_researcher": context})
    assert [(p.name, p.kind, p.role, p.city) for p in places] == [
        ("Centennial Park, Sydney, Australia", "location", "filming_location", None),
        ("New York City, USA", "location", "story_location", None),
    ]
    assert build_places(BOOK, findings, {"book_context_researcher": {"primary_locations": ["Hogwarts"]}}) == []


def test_bad_entries_are_dropped_and_unknown_facts_stay_null():
    payload = {"landmarks": [
        {"name": "No connection"}, "text", {"name": " ", "connection": "x"},
        {"name": "Plaza", "city": "New York City", "connection": "Scene.", "landmark_type": "mentioned in book"},
    ]}
    findings = {"landmark_researcher": _finding("landmark_researcher")}
    (plaza,) = build_places(FILM, findings, {"landmark_researcher": payload})
    assert (plaza.name, plaza.role, plaza.label) == ("Plaza", "in_work", "mentioned in book")
    museum = {"name": "Museum", "city": "Vienna", "connection": "x", "landmark_type": "suggested for atmosphere"}
    assert build_places(FILM, findings, {"landmark_researcher": {"landmarks": [museum]}})[0].role == "mood_only"
    assert plaza.country is None and plaza.address is None and plaza.sources == []
    assert build_places(FILM, findings, {"landmark_researcher": "raw model text"}) == []


# --- the store ---------------------------------------------------------------------


async def test_rows_survive_a_restart_and_are_deleted_after_30_days(tmp_path):
    path = str(tmp_path / "research" / "research.db")
    start = datetime(2026, 12, 15, tzinfo=timezone.utc)
    finding = _finding("landmark_researcher")
    places = build_places(BOOK, {"landmark_researcher": finding}, {"landmark_researcher": ANSWERS["landmark_formatter"]})

    store = ResearchStore(path, ttl_seconds=90 * 24 * 3600, max_findings=10, clock=lambda: start)
    assert store.ttl_seconds == MAX_TTL_SECONDS, "a longer config value does not extend it"
    await store.save([finding], places, [finding.key])
    store.close()

    store = ResearchStore(path, 90 * 24 * 3600, 10, clock=lambda: start + timedelta(days=29))
    assert await store.get(finding.key) == finding
    assert await store.places() == places
    store._clock = lambda: start + timedelta(days=30)
    assert await store.get(finding.key) is None
    assert store._db.execute("SELECT (SELECT count(*) FROM findings) + (SELECT count(*) FROM places)").fetchone() == (0,)
    store.close()


async def test_the_oldest_findings_leave_first_with_their_places():
    store = ResearchStore(None, MAX_TTL_SECONDS, max_findings=1, clock=lambda: datetime(2026, 12, 16, tzinfo=timezone.utc))
    for key, day in (("old", 14), ("new", 15)):
        finding = _finding("landmark_researcher", key=key, found_at=f"2026-12-{day}T00:00:00Z")
        await store.save(
            [finding],
            build_places(BOOK, {"landmark_researcher": finding}, {"landmark_researcher": ANSWERS["landmark_formatter"]}),
            [key],
        )
    assert await store.get("old") is None
    assert {p.finding_key for p in await store.places()} == {"new"}


async def test_a_changed_place_shape_starts_the_file_over(tmp_path):
    path = str(tmp_path / "research.db")
    store = ResearchStore(path, 60, 10)
    store._db.execute("DROP TABLE places")
    store._db.execute("CREATE TABLE places (id TEXT)")
    store._db.execute("PRAGMA user_version = 1")
    store._db.commit()
    store.close()
    assert await ResearchStore(path, 60, 10).places() == []


def test_every_place_field_is_documented():
    undocumented = [n for n, f in PlaceEntity.model_fields.items() if not f.description]
    assert undocumented == ["work_kind", "work_title", "work_creator", "name", "city", "region", "country", "address"]


def test_the_app_turns_it_on_and_cache_enabled_turns_it_off(monkeypatch):
    from common.config import load_config

    for key, value in {
        "GOOGLE_API_KEY": "k", "USE_DATABASE": "false", "SESSION_MAX_EVENTS": "1", "MAX_CONTEXT_TOKENS": "1",
        "WORKFLOW_TIMEOUT": "1", "AGENT_TIMEOUT": "1", "LOG_LEVEL": "INFO", "ENABLE_ADK_DEBUG": "false",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("RESEARCH_STORE_ENABLED", "CACHE_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    assert ExecutorConfig.from_config(load_config()).research_store_enabled is True
    monkeypatch.setenv("RESEARCH_STORE_ENABLED", "false")
    assert ExecutorConfig.from_config(load_config()).research_store_enabled is False
    monkeypatch.setenv("RESEARCH_STORE_ENABLED", "true")
    monkeypatch.setenv("CACHE_ENABLED", "false")
    assert ExecutorConfig.from_config(load_config()).research_store_enabled is False

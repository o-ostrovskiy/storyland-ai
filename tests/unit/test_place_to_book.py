"""Unit tests for the place→book reverse-routing capability (AI layer).

Covers the pure helpers (normalization, grounding filter, label invariants,
extraction), the agent/workflow factories, the candidate models, and the
PlaceToBookResolver end-to-end with the Gemini chain stubbed out (no network):
grounded path, literal/vibe labelling, fabricated-title drop, ungroundable
not-found state, and result caching.
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import FunctionTool
from google.adk.workflow import Workflow
from google.genai import types

from agents import (
    create_place_to_book_agents,
    create_place_to_book_workflow,
)
from models.place_to_book import (
    PlaceBookCandidate,
    PlaceToBookCandidates,
    PlaceToBookResult,
)
from core.place_to_book import (
    PlaceToBookResolver,
    normalize_place,
    cache_key,
    validate_place_to_book_candidates,
    extract_place_to_book_from_state,
    filter_grounded_candidates,
    enforce_label_invariants,
)
from agents.place_to_book_agent import PLACE_TO_BOOK_RESEARCHERS
from agents.prompts import load_prompts
from core.cache_version import flow_prompt_label
from core.cache import TTLCache
from core.disk_cache import DiskTTLCache
from core.session_state import SessionStateAccessor, SessionStateKeys


# Fixtures

@pytest.fixture
def mock_google_search_tool():
    def mock_search(query: str) -> str:
        return "Search results for: " + query

    return FunctionTool(mock_search)


def _candidate(title, author="A", match_type="literal", maps_to="Somewhere",
               why="It fits.", description="A real book."):
    return {
        "title": title,
        "author": author,
        "description": description,
        "why_it_fits": why,
        "match_type": match_type,
        "maps_to": maps_to,
    }


# Models

class TestModels:
    def test_candidates_allow_empty(self):
        """Ungroundable place → an empty candidate list is valid (not-found)."""
        result = PlaceToBookCandidates(candidates=[])
        assert result.candidates == []

    def test_candidate_round_trips(self):
        c = PlaceBookCandidate(**_candidate("The Book of Disquiet", match_type="literal",
                                            maps_to="Baixa, Lisbon"))
        assert c.match_type == "literal"
        assert c.maps_to == "Baixa, Lisbon"

    def test_invalid_match_type_rejected(self):
        with pytest.raises(ValidationError, match="match_type"):
            PlaceBookCandidate(**_candidate("X", match_type="bogus"))

    def test_result_not_found_shape(self):
        r = PlaceToBookResult(place="Gotham", query="gotham", found=False,
                              message="We haven't mapped Gotham yet.", candidates=[])
        assert r.found is False
        assert r.candidates == []


# Normalization

class TestNormalize:
    def test_lower_and_strip(self):
        assert normalize_place("  Lisbon  ") == "lisbon"

    def test_keeps_the_country_as_a_code(self):
        # ai-private#114: the country stays in the key, as the backend's
        # qualified_key keeps it (services#141): "<place>|<ISO code>".
        assert normalize_place("Lisbon, Portugal") == "lisbon|pt"
        assert normalize_place("Dublin, Ireland") == "dublin|ie"

    def test_same_town_in_two_countries_gets_two_keys(self):
        """ai-private#114: on 2026-12-08 "Saint Petersburg, USA" was answered
        with Russia's books from the cache entry "Saint Petersburg, Russia" had
        filled at 13:54 UTC (Langfuse: no model run for the USA query)."""
        usa = cache_key("Saint Petersburg, USA")
        assert usa != cache_key("Saint Petersburg, Russia")
        assert usa == cache_key("Saint Petersburg, United States")
        assert normalize_place("Saint Petersburg, USA") == "saint petersburg|us"
        assert normalize_place("Saint Petersburg, Russia") == "saint petersburg|ru"

    def test_an_unqualified_place_keys_as_before(self):
        assert normalize_place("Lisbon") == "lisbon"
        assert cache_key("Lisbon") == cache_key("  lisbon ")
        assert cache_key("Lisbon") != cache_key("Lisbon, Portugal")

    def test_keeps_non_country_comma_tail(self):
        # "Baixa, Lisbon" — Lisbon is not a country suffix, so keep as-is.
        assert normalize_place("Baixa, Lisbon") == "baixa, lisbon"

    def test_collapses_whitespace(self):
        assert normalize_place("the   scottish   highlands") == "the scottish highlands"

    def test_non_string_is_empty(self):
        assert normalize_place(None) == ""
        assert normalize_place(123) == ""

    def test_cache_key_versioned(self):
        assert cache_key("NYC") == f"place2book:v3:{flow_prompt_label('place_to_book')}:nyc"

    def test_a_change_to_the_flows_prompts_changes_the_key(self, monkeypatch):
        """On disk nothing restarts the cache any more, so the key must move."""
        before = cache_key("NYC")
        monkeypatch.setattr("core.place_to_book.flow_prompt_label", lambda flow: "other")
        assert cache_key("NYC") != before


# Extraction / validation

class TestExtraction:
    def test_validate_good_payload(self):
        payload = {"candidates": [_candidate("T1")]}
        out = validate_place_to_book_candidates(payload)
        assert isinstance(out, list) and len(out) == 1
        assert out[0]["title"] == "T1"

    def test_validate_empty_payload(self):
        assert validate_place_to_book_candidates({"candidates": []}) == []

    def test_validate_json_string(self):
        import json
        out = validate_place_to_book_candidates(json.dumps({"candidates": [_candidate("T")]}))
        assert len(out) == 1

    def test_validate_garbage(self):
        assert validate_place_to_book_candidates("not json") is None
        assert validate_place_to_book_candidates(42) is None

    def test_extract_from_state(self):
        state = SessionStateAccessor({SessionStateKeys.LAST_PLACE_TO_BOOK: {"candidates": [_candidate("T")]}})
        out = extract_place_to_book_from_state(state)
        assert out and out[0]["title"] == "T"

    def test_extract_missing_state(self):
        assert extract_place_to_book_from_state(SessionStateAccessor({})) is None


# Grounding filter

class TestGroundingFilter:
    def test_drops_ungrounded_title(self):
        cands = [_candidate("Real Title"), _candidate("Invented Title")]
        text = "The researcher discussed Real Title at length."
        out = filter_grounded_candidates(cands, text)
        assert [c["title"] for c in out] == ["Real Title"]

    def test_dropping_all_is_allowed(self):
        # Unlike book recs, an all-ungrounded result is a valid not-found signal.
        cands = [_candidate("Invented")]
        out = filter_grounded_candidates(cands, "totally unrelated text")
        assert out == []

    def test_fail_open_when_no_researcher_text(self):
        cands = [_candidate("Anything")]
        assert filter_grounded_candidates(cands, "") == cands

    def test_empty_candidates(self):
        assert filter_grounded_candidates([], "text") == []
        assert filter_grounded_candidates(None, "text") == []

    def test_no_substring_false_positive_for_short_title(self):
        # "The Mill" formerly substring-matched "the millionaire" — and here
        # dropping to empty is the valid honest not-found outcome.
        cands = [_candidate("The Mill")]
        out = filter_grounded_candidates(cands, "a profile of the millionaire founder")
        assert out == []

    def test_surface_variant_title_kept(self):
        cands = [_candidate("The Grand Pump Room")]
        out = filter_grounded_candidates(cands, "scenes set in the Pump Room at Bath")
        assert [c["title"] for c in out] == ["The Grand Pump Room"]

    def test_exact_title_kept(self):
        cands = [_candidate("Real Title")]
        out = filter_grounded_candidates(cands, "the researcher covered Real Title fully")
        assert [c["title"] for c in out] == ["Real Title"]


# Label invariants

class TestLabelInvariants:
    def test_vibe_maps_to_forced_none(self):
        cands = [_candidate("V", match_type="vibe", maps_to="Wrongly Set")]
        out = enforce_label_invariants(cands)
        assert out[0]["maps_to"] is None

    def test_literal_without_location_dropped(self):
        cands = [_candidate("L", match_type="literal", maps_to=None)]
        assert enforce_label_invariants(cands) == []

    def test_literal_with_location_kept(self):
        cands = [_candidate("L", match_type="literal", maps_to="Lisbon")]
        out = enforce_label_invariants(cands)
        assert out[0]["maps_to"] == "Lisbon"

    def test_unknown_match_type_dropped(self):
        cands = [{"title": "X", "author": "A", "why_it_fits": "w", "match_type": "other"}]
        assert enforce_label_invariants(cands) == []


# Agent / workflow factories

class TestFactories:
    def test_agent_pair(self, mock_google_search_tool):
        researcher, formatter = create_place_to_book_agents(
            "gemini-2.0-flash", mock_google_search_tool, place="Lisbon"
        )
        assert researcher.name == "place_to_book_researcher"
        assert formatter.name == "place_to_book_formatter"

    def test_researcher_has_search_tool_formatter_does_not(self, mock_google_search_tool):
        researcher, formatter = create_place_to_book_agents(
            "gemini-2.0-flash", mock_google_search_tool, place="Tokyo"
        )
        assert isinstance(researcher, LlmAgent) and researcher.tools
        # Formatter stays tool-less: ADK 2.x allows tools + output_schema, but
        # the researcher/formatter separation is the ADR #2 anti-hallucination
        # contract, kept deliberately.
        assert not formatter.tools

    def test_workflow_is_researcher_to_formatter_graph(self, mock_google_search_tool):
        from google.adk.workflow import Workflow

        wf = create_place_to_book_workflow("gemini-2.0-flash", mock_google_search_tool, place="Dublin")
        assert isinstance(wf, Workflow)
        assert wf.name == "place_to_book_workflow"
        chain = [(e.from_node.name, e.to_node.name) for e in wf.graph.edges]
        for name in PLACE_TO_BOOK_RESEARCHERS:
            assert ("__START__", name) in chain and (name, "place_to_book_join") in chain
        assert chain[-2:] == [
            ("place_to_book_join", "place_to_book_research"),
            ("place_to_book_research", "place_to_book_formatter"),
        ]
        assert len(chain) == 2 * len(PLACE_TO_BOOK_RESEARCHERS) + 2

    def test_a_prompt_version_before_v14_runs_the_general_researcher_alone(self, mock_google_search_tool):
        wf = create_place_to_book_workflow(
            "gemini-2.0-flash", mock_google_search_tool, place="Dublin", prompts=load_prompts("v13")
        )
        assert [(e.from_node.name, e.to_node.name) for e in wf.graph.edges] == [
            ("__START__", "place_to_book_researcher"),
            ("place_to_book_researcher", "place_to_book_formatter"),
        ]


@pytest.fixture(autouse=True)
def _no_top_up(monkeypatch):
    """Most tests answer with one book; TestTopUp turns the second run back on."""
    monkeypatch.setattr("core.place_to_book.TOP_UP_BELOW", 0)


# Resolver (Gemini chain stubbed — no network)

_BOOK_SEARCH = ["novels set in Bath"]


def _make_resolver(
    monkeypatch,
    researcher_text,
    formatter_candidates,
    run_counter=None,
    cache=None,
    state_value=None,
    queries_per_run=None,
):
    """Build a PlaceToBookResolver whose pipeline run is stubbed.

    ``researcher_text`` is emitted as a place_to_book_researcher event; the
    ``formatter_candidates`` list is written to session state under the
    formatter output_key, exactly as the real run does. The researcher event
    carries search receipts (``grounding_metadata.web_search_queries``): run
    N uses ``queries_per_run[N]`` (the last entry repeats), default one book
    search. An entry can be a whole ``GroundingMetadata`` instead of queries.
    """
    import core.place_to_book as p2b
    from services.session_service import create_session_service

    monkeypatch.setattr(p2b, "create_place_to_book_workflow", lambda *a, **k: Workflow(name="stub_workflow"))

    runs_seen = [0]

    class _FakeRunner:
        def __init__(self, *args, **kwargs):
            self._session_service = kwargs.get("session_service")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run_async(self, user_id, session_id, new_message):
            if run_counter is not None:
                run_counter.append(1)
            # Write the formatter output into session state.
            session = await self._session_service.get_session(
                app_name=p2b.APP_NAME, user_id=user_id, session_id=session_id
            )
            from google.adk.events.event_actions import EventActions
            ev_state = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={
                        SessionStateKeys.LAST_PLACE_TO_BOOK: state_value
                        if state_value is not None
                        else {"candidates": formatter_candidates}
                    }
                ),
            )
            await self._session_service.append_event(session, ev_state)
            # Emit a researcher event carrying the grounded text.
            plan = queries_per_run or [_BOOK_SEARCH]
            queries = plan[min(runs_seen[0], len(plan) - 1)]
            runs_seen[0] += 1
            yield Event(
                invocation_id="r",
                author="place_to_book_researcher",
                content=types.Content(role="model", parts=[types.Part(text=researcher_text)]),
                grounding_metadata=queries
                if isinstance(queries, types.GroundingMetadata)
                else types.GroundingMetadata(web_search_queries=queries)
                if queries
                else None,
            )

    monkeypatch.setattr(p2b, "Runner", _FakeRunner)

    return PlaceToBookResolver(
        model=object(),
        session_service=create_session_service(use_database=False),
        cache=cache,
    )


class _SpyCache(TTLCache):
    """A real cache that also records the TTL each write asked for."""

    def __init__(self):
        super().__init__(ttl_seconds=60, max_entries=10)
        self.writes = []

    async def set(self, key, value, ttl_seconds=None):
        self.writes.append((key, ttl_seconds))
        await super().set(key, value, ttl_seconds=ttl_seconds)


class TestPersistentCache:
    """ai#70: answers outlive a restart; only decided answers are written."""

    BATH_TEXT = "Persuasion is set in Bath."
    BATH = [_candidate("Persuasion", match_type="literal", maps_to="Bath")]

    def _disk(self, tmp_path):
        return DiskTTLCache(directory=str(tmp_path / "p2b"), ttl_seconds=60, max_entries=10)

    @pytest.mark.parametrize(
        ("text", "cands"),
        [(BATH_TEXT, BATH), ("no grounded books here", [])],
        ids=["found", "not_found"],
    )
    async def test_an_answer_survives_a_restart_with_zero_model_calls(self, monkeypatch, tmp_path, text, cands):
        runs = []
        first_cache = self._disk(tmp_path)
        first = await _make_resolver(monkeypatch, text, cands, run_counter=runs, cache=first_cache).resolve("Bath")
        first_cache.close()
        assert len(runs) == 1

        restarted = self._disk(tmp_path)
        second = await _make_resolver(monkeypatch, text, cands, run_counter=runs, cache=restarted).resolve("Bath")
        restarted.close()

        assert len(runs) == 1
        assert first.cached is False
        assert second == first.model_copy(update={"cached": True})

    async def test_a_disk_hit_logs_its_line(self, monkeypatch, tmp_path):
        import core.place_to_book as p2b

        events = []
        monkeypatch.setattr(p2b.logger, "info", lambda event, **kw: events.append(event))
        cache = self._disk(tmp_path)
        resolver = _make_resolver(monkeypatch, self.BATH_TEXT, self.BATH, cache=cache)
        await resolver.resolve("Bath")
        await resolver.resolve("Bath")
        cache.close()
        assert "place2book cache hit (disk)" in events

    async def test_found_and_not_found_keep_their_own_ttls(self, monkeypatch):
        import core.place_to_book as p2b

        found = _SpyCache()
        await _make_resolver(monkeypatch, self.BATH_TEXT, self.BATH, cache=found).resolve("Bath")
        assert [ttl for _, ttl in found.writes] == [p2b.PLACE_TO_BOOK_TTL_SECONDS]

        not_found = _SpyCache()
        await _make_resolver(monkeypatch, "no grounded books here", [], cache=not_found).resolve("Wakanda")
        assert [ttl for _, ttl in not_found.writes] == [p2b._NOT_FOUND_TTL_SECONDS]
        assert p2b._NOT_FOUND_TTL_SECONDS < p2b.PLACE_TO_BOOK_TTL_SECONDS

    @pytest.mark.parametrize(
        ("text", "state_value"),
        [("", None), ("Some research text.", "{not json"), ("Some research text.", {"candidates": "nope"})],
        ids=["empty_answer", "malformed_string", "malformed_shape"],
    )
    async def test_couldnt_check_is_never_written(self, monkeypatch, text, state_value):
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(monkeypatch, text, [], run_counter=runs, cache=cache, state_value=state_value)

        result = await resolver.resolve("Lisbon")
        await resolver.resolve("Lisbon")

        assert result.found is False
        assert cache.writes == []
        assert len(runs) == 2  # the next ask checks again

    async def test_a_model_error_is_never_written(self, monkeypatch):
        cache = _SpyCache()
        resolver = _make_resolver(monkeypatch, "x", [], cache=cache)

        async def boom(place, place_qid=None):
            raise RuntimeError("model down")

        monkeypatch.setattr(resolver, "_run_pipeline", boom)
        with pytest.raises(RuntimeError):
            await resolver.resolve("Lisbon")
        assert cache.writes == []

    @pytest.mark.parametrize("corrupt", [{"place": "only"}, "garbage", 42], ids=["old_shape", "string", "number"])
    async def test_a_corrupt_entry_is_a_miss(self, monkeypatch, corrupt):
        runs = []
        cache = TTLCache(ttl_seconds=60, max_entries=10)
        resolver = _make_resolver(monkeypatch, self.BATH_TEXT, self.BATH, run_counter=runs, cache=cache)
        await cache.set(cache_key("Bath"), corrupt)

        result = await resolver.resolve("Bath")

        assert result.found is True
        assert len(runs) == 1

    async def test_a_cache_read_error_is_a_miss(self, monkeypatch):
        runs = []
        cache = TTLCache(ttl_seconds=60, max_entries=10)

        async def unreadable(key):
            raise OSError("database disk image is malformed")

        monkeypatch.setattr(cache, "get", unreadable)
        resolver = _make_resolver(monkeypatch, self.BATH_TEXT, self.BATH, run_counter=runs, cache=cache)

        assert (await resolver.resolve("Bath")).found is True
        assert len(runs) == 1

    async def test_a_cache_write_error_still_answers(self, monkeypatch):
        cache = TTLCache(ttl_seconds=60, max_entries=10)

        async def full(key, value, ttl_seconds=None):
            raise OSError("disk full")

        monkeypatch.setattr(cache, "set", full)
        resolver = _make_resolver(monkeypatch, self.BATH_TEXT, self.BATH, cache=cache)

        assert (await resolver.resolve("Bath")).found is True


def test_the_app_resolver_keeps_its_answers_on_disk(monkeypatch, tmp_path):
    import api.dependencies as deps

    config = SimpleNamespace(
        cache_backend="disk",
        cache_dir=str(tmp_path),
        langfuse_secret_key=None,
        langfuse_public_key=None,
        langfuse_host=None,
        place_films_enabled=False,
        place_mentions_enabled=False,
    )
    state = SimpleNamespace(executor=SimpleNamespace(model=object()), config=config)
    monkeypatch.setattr(deps, "_place_to_book_resolver", None)
    monkeypatch.setattr(deps, "_app_state", state)

    resolver = deps.get_place_to_book_resolver()

    assert isinstance(resolver._cache, DiskTTLCache)
    assert resolver._cache.directory == str(tmp_path / "place2book")
    resolver.close()


class TestResolver:
    async def test_grounded_path_labels(self, monkeypatch):
        researcher_text = (
            "Books set in Lisbon include The Book of Disquiet (Baixa, Lisbon). "
            "A vibe pick is The Shadow of the Wind, set in Barcelona."
        )
        cands = [
            _candidate("The Book of Disquiet", match_type="literal", maps_to="Baixa, Lisbon"),
            _candidate("The Shadow of the Wind", match_type="vibe", maps_to="Barcelona"),
        ]
        resolver = _make_resolver(monkeypatch, researcher_text, cands)
        result = await resolver.resolve("Lisbon")

        assert result.found is True
        assert result.query == "lisbon"
        assert len(result.candidates) == 2
        literal = [c for c in result.candidates if c.match_type == "literal"][0]
        vibe = [c for c in result.candidates if c.match_type == "vibe"][0]
        assert literal.maps_to == "Baixa, Lisbon"
        assert vibe.maps_to is None  # vibe must never claim a setting

    async def test_fabricated_title_dropped_to_not_found(self, monkeypatch):
        # Formatter invents a title the researcher never mentioned.
        researcher_text = "The researcher found nothing solid for this place."
        cands = [_candidate("Totally Invented Novel", match_type="literal", maps_to="Nowhere")]
        resolver = _make_resolver(monkeypatch, researcher_text, cands)
        result = await resolver.resolve("Atlantis")

        assert result.found is False
        assert result.candidates == []
        assert "Atlantis" in result.message

    async def test_ungroundable_empty_candidates(self, monkeypatch):
        resolver = _make_resolver(monkeypatch, "no grounded books here", [])
        result = await resolver.resolve("Wakanda")
        assert result.found is False
        assert result.candidates == []

    async def test_literal_without_location_dropped(self, monkeypatch):
        researcher_text = "Mentions A Real Sounding Book somewhere."
        cands = [_candidate("A Real Sounding Book", match_type="literal", maps_to=None)]
        resolver = _make_resolver(monkeypatch, researcher_text, cands)
        result = await resolver.resolve("Somewhere")
        assert result.found is False

    async def test_cache_hit_skips_second_run(self, monkeypatch):
        researcher_text = "Persuasion is set in Bath."
        cands = [_candidate("Persuasion", match_type="literal", maps_to="Bath")]
        runs = []
        resolver = _make_resolver(monkeypatch, researcher_text, cands, run_counter=runs)

        first = await resolver.resolve("Bath")
        second = await resolver.resolve("  bath ")  # normalizes to "bath"

        assert first.found and second.found
        assert len(runs) == 1  # second call served from cache
        assert first.query == second.query == "bath"

    async def test_a_country_qualified_place_is_never_served_another_countrys_answer(self, monkeypatch):
        """ai-private#114: "Saint Petersburg, USA" was served the entry that
        "Saint Petersburg, Russia" had filled, so the reader got Russia's books."""
        cands = [_candidate("Crime and Punishment", match_type="literal", maps_to="Saint Petersburg")]
        runs = []
        resolver = _make_resolver(monkeypatch, "Crime and Punishment is set in Saint Petersburg.", cands, run_counter=runs)

        russia = await resolver.resolve("Saint Petersburg, Russia")
        usa = await resolver.resolve("Saint Petersburg, USA")
        again = await resolver.resolve("Saint Petersburg, United States")

        assert len(runs) == 2  # the USA query runs; the second USA spelling hits its entry
        assert russia.query == "saint petersburg|ru"
        assert usa.query == again.query == "saint petersburg|us"

    async def test_blank_place_short_circuits(self, monkeypatch):
        runs = []
        resolver = _make_resolver(monkeypatch, "x", [_candidate("Y")], run_counter=runs)
        result = await resolver.resolve("   ")
        assert result.found is False
        assert runs == []  # never ran the pipeline


# Resolver capture under the REAL graph runtime (Codex P2, 2026-07-19 20:48)

class TestResolverCaptureUnderRealGraph:
    """Drive the REAL PlaceToBookResolver._run_pipeline — real workflow, real
    Runner(node=...), scripted model — and prove the researcher-text capture
    path is alive under graph authorship.

    The concern: if Workflow stamped child events with the workflow author,
    capture_authors=("place_to_book_researcher",) would record nothing,
    researcher_text would be empty, and filter_grounded_candidates would FAIL
    OPEN — invented titles returned instead of dropped, on /books-set-in/*
    under a "Verified" badge. The executor pump was refuted separately
    (TestHarnessPumpAgainstRealGraph); this covers the resolver's own capture
    path, the second instance of the class. If it reds, the evidence path is
    dead and the fail-open below returns BOTH titles.
    """

    async def test_researcher_capture_feeds_grounding_filter(self, monkeypatch):
        import json as _json

        import google.adk.models.google_llm as google_llm
        from google.adk.models.llm_response import LlmResponse
        from google.adk.sessions import InMemorySessionService
        from google.genai import types as genai_types

        calls = []

        def _canned(text):
            return LlmResponse(
                content=genai_types.Content(
                    role="model", parts=[genai_types.Part(text=text)]
                ),
                usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=5, candidates_token_count=5, total_token_count=10
                ),
            )

        async def scripted(self, llm_request, *args, **kwargs):
            calls.append(1)
            if llm_request.config and llm_request.config.tools:
                # Researchers: grounded evidence names ONE real title only.
                answer = _canned(
                    "Grounded research: The Book of Disquiet by Pessoa is set in Lisbon."
                )
                answer.grounding_metadata = genai_types.GroundingMetadata(
                    web_search_queries=["novels set in Lisbon"]
                )
                yield answer
            else:
                # Formatter: returns the grounded title AND an invented one.
                yield _canned(_json.dumps({
                    "candidates": [
                        {
                            "title": "The Book of Disquiet",
                            "author": "Fernando Pessoa",
                            "description": "d",
                            "why_it_fits": "w",
                            "match_type": "literal",
                            "maps_to": "Baixa, Lisbon",
                        },
                        {
                            "title": "Totally Invented Title",
                            "author": "Nobody",
                            "description": "d",
                            "why_it_fits": "w",
                            "match_type": "literal",
                            "maps_to": "Lisbon",
                        },
                    ]
                }))

        monkeypatch.setattr(google_llm.Gemini, "generate_content_async", scripted)

        model = google_llm.Gemini(
            model="gemini-2.5-flash-lite", client_kwargs={"api_key": "dummy"}
        )
        resolver = PlaceToBookResolver(
            model, session_service=InMemorySessionService()
        )
        result = await resolver.resolve("Lisbon")

        titles = [c.title for c in result.candidates]
        assert "Totally Invented Title" not in titles, (
            "invented title survived — researcher_text was empty and the "
            "grounding filter failed open: the resolver capture path is dead "
            "under graph authorship"
        )
        assert titles == ["The Book of Disquiet"]
        assert result.found is True


class TestSearchReceiptsAreRegistered:
    """MYS-815 r2 (Codex P2): the reverse-discovery researcher was invisible.

    ``place_to_book_researcher`` is configured with ``google_search``, so it is
    part of the population "do researchers actually search?" measures. The
    resolver's runner registered only ``LoggingPlugin``, and the receipts are
    emitted from ``LangfusePlugin.after_model_callback`` — so every
    /place-to-book cache miss was silently excluded from the numbers rather
    than counted as searched or unsearched.
    """

    def test_runner_gets_the_search_receipt_observer(self, monkeypatch):
        import core.place_to_book as p2b
        from google.adk.plugins.logging_plugin import LoggingPlugin
        from services.session_service import create_session_service

        from plugins.langfuse_plugin import LangfusePlugin

        captured = {}

        class _CapturingRunner:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(p2b, "Runner", _CapturingRunner)
        # No credentials passed: this is the direct-construction path (tests
        # / EVAL / a future BE call, per the class docstring), which must
        # keep working with no Langfuse config at all.
        resolver = PlaceToBookResolver(
            model=object(), session_service=create_session_service(use_database=False)
        )
        created_plugin = resolver._create_langfuse_plugin()
        resolver._build_runner(Workflow(name="place_to_book_workflow"), created_plugin)

        kinds = [type(plugin) for plugin in captured["app"].plugins]
        assert LoggingPlugin in kinds, "the existing logging plugin must survive"
        assert LangfusePlugin in kinds, "no observer means no search receipts on this path"

        observer = next(p for p in captured["app"].plugins if isinstance(p, LangfusePlugin))
        # No credentials configured -> disabled, same as WorkflowExecutor's
        # own LangfusePlugin(secret_key=None, ...) would be.
        assert observer.enabled is False
        assert observer.client is None
        assert observer.root_name == "place_to_book_workflow"

    def test_runner_threads_real_credentials_into_the_observer(self, monkeypatch):
        """The app's Langfuse config now reaches this endpoint's observer.

        Mirrors ``WorkflowExecutor._create_langfuse_plugin``: when the caller
        (``get_place_to_book_resolver``) supplies real credentials, the
        runner's ``LangfusePlugin`` is built WITH them, not the permanently
        credential-less plugin this resolver used to construct.
        """
        import core.place_to_book as p2b
        from google.adk.plugins.logging_plugin import LoggingPlugin
        from services.session_service import create_session_service

        captured_runner = {}
        captured_plugin_kwargs = {}
        real_langfuse_plugin = p2b.LangfusePlugin

        class _CapturingLangfusePlugin(real_langfuse_plugin):
            def __init__(self, **kwargs):
                captured_plugin_kwargs.update(kwargs)
                super().__init__(**kwargs)

        class _CapturingRunner:
            def __init__(self, **kwargs):
                captured_runner.update(kwargs)

        monkeypatch.setattr(p2b, "Runner", _CapturingRunner)
        monkeypatch.setattr(p2b, "LangfusePlugin", _CapturingLangfusePlugin)
        resolver = PlaceToBookResolver(
            model=object(),
            session_service=create_session_service(use_database=False),
            langfuse_secret_key="sk-test",
            langfuse_public_key="pk-test",
            langfuse_host="https://langfuse.example.com",
        )
        created_plugin = resolver._create_langfuse_plugin()
        resolver._build_runner(Workflow(name="place_to_book_workflow"), created_plugin)

        assert captured_plugin_kwargs == {
            "secret_key": "sk-test",
            "public_key": "pk-test",
            "host": "https://langfuse.example.com",
        }
        kinds = [type(plugin) for plugin in captured_runner["app"].plugins]
        assert LoggingPlugin in kinds, "the existing logging plugin must survive"

    def test_the_observer_still_records_receipts_while_disabled(self):
        """The property the fix rests on, asserted rather than assumed.

        If receipts ever move behind the `enabled` gate, registering a
        credential-less plugin becomes a no-op and this path goes quiet again
        with every test above still green.
        """
        from plugins.langfuse_plugin import LangfusePlugin

        plugin = LangfusePlugin()
        assert plugin.enabled is False
        plugin._log_search_grounding(
            SimpleNamespace(
                agent_name="place_to_book_researcher",
                _invocation_context=SimpleNamespace(branch="place_to_book_researcher"),
            ),
            SimpleNamespace(
                usage_metadata=None,
                grounding_metadata=SimpleNamespace(
                    web_search_queries=["books set in Lisbon"], grounding_chunks=[]
                ),
            ),
        )
        assert plugin.unsearched_agents({"place_to_book_researcher": "x"}) == frozenset()
        assert "place_to_book_researcher" in plugin._agents_searched


class TestObserverIsFlushed:
    """Codex review, PR #285: a credentialed observer that outlives the
    ``_build_runner`` call must be flushed, or its buffered trace can be
    lost — the runner and its plugin become unreachable the moment
    ``_run_pipeline`` returns, and nothing downstream can flush them later.
    """

    async def test_a_completed_run_flushes_the_observer(self, monkeypatch):
        import core.place_to_book as p2b

        flushed = []

        class _FakeEnabledLangfusePlugin(BasePlugin):
            def __init__(self, **kwargs):
                super().__init__(name="fake_langfuse")
                self.enabled = True
                self.root_name = None

            def get_session_stats(self):
                return {"total_tokens": 0}

            async def flush(self):
                flushed.append(True)

        monkeypatch.setattr(p2b, "LangfusePlugin", _FakeEnabledLangfusePlugin)
        resolver = _make_resolver(
            monkeypatch,
            researcher_text="Books set in Lisbon include The Book of Disquiet (Baixa, Lisbon).",
            formatter_candidates=[
                {
                    "title": "The Book of Disquiet",
                    "author": "Fernando Pessoa",
                    "match_type": "literal",
                    "maps_to": "Baixa, Lisbon",
                    "confidence": "high",
                }
            ],
        )

        await resolver.resolve("Lisbon")

        assert flushed == [True], "the observer's buffered trace was never flushed"

    async def test_flush_still_happens_when_the_pump_raises(self, monkeypatch):
        """The finally block must not be conditioned on a clean run."""
        import core.place_to_book as p2b

        flushed = []

        class _FakeEnabledLangfusePlugin(BasePlugin):
            def __init__(self, **kwargs):
                super().__init__(name="fake_langfuse")
                self.enabled = True
                self.root_name = None

            def get_session_stats(self):
                return {"total_tokens": 0}

            async def flush(self):
                flushed.append(True)

        class _ExplodingRunner:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def run_async(self, user_id, session_id, new_message):
                raise RuntimeError("simulated pipeline failure")
                yield  # pragma: no cover - makes this an async generator

        monkeypatch.setattr(p2b, "create_place_to_book_workflow", lambda *a, **k: Workflow(name="stub_workflow"))
        monkeypatch.setattr(p2b, "Runner", _ExplodingRunner)
        monkeypatch.setattr(p2b, "LangfusePlugin", _FakeEnabledLangfusePlugin)

        from services.session_service import create_session_service

        resolver = PlaceToBookResolver(
            model=object(), session_service=create_session_service(use_database=False)
        )

        with pytest.raises(RuntimeError, match="simulated pipeline failure"):
            await resolver._run_pipeline("Lisbon")

        assert flushed == [True], "flush must run even when the pump raises"


class TestDropRepeatedTitles:
    """ai-private#71: an answer never lists the same book twice."""

    def _c(self, title, match_type="literal", maps_to="Baixa"):
        return {"title": title, "author": "A", "match_type": match_type,
                "maps_to": maps_to if match_type == "literal" else None}

    def test_case_article_and_punctuation_repeats_are_dropped(self):
        from core.place_to_book import drop_repeated_titles

        out = drop_repeated_titles([
            self._c("The Book of Disquiet"),
            self._c("book of disquiet"),
            self._c("Book of Disquiet!"),
            self._c("Night Train to Lisbon"),
        ])
        assert [c["title"] for c in out] == ["The Book of Disquiet", "Night Train to Lisbon"]

    def test_a_literal_repeat_replaces_a_vibe_entry_in_place(self):
        from core.place_to_book import drop_repeated_titles

        out = drop_repeated_titles([
            self._c("Ulysses", match_type="vibe"),
            self._c("Dubliners"),
            self._c("Ulysses", maps_to="Eccles Street"),
        ])
        assert [(c["title"], c["match_type"]) for c in out] == [
            ("Ulysses", "literal"), ("Dubliners", "literal"),
        ]

    def test_distinct_titles_untouched(self):
        from core.place_to_book import drop_repeated_titles

        cands = [self._c("Emma"), self._c("Persuasion")]
        assert drop_repeated_titles(cands) == cands

    def test_same_title_by_different_authors_keeps_both(self):
        """Codex P2 on ai#302: a title is not a book's identity."""
        from core.place_to_book import drop_repeated_titles

        cands = [
            {"title": "Paris", "author": "Edward Rutherfurd",
             "match_type": "literal", "maps_to": "Île de la Cité"},
            {"title": "Paris", "author": "Julien Green",
             "match_type": "literal", "maps_to": "Montmartre"},
        ]
        assert drop_repeated_titles(cands) == cands

    def test_same_book_with_author_formatting_drift_is_one_book(self):
        from core.place_to_book import drop_repeated_titles

        out = drop_repeated_titles([
            {"title": "Paris", "author": "Edward Rutherfurd",
             "match_type": "literal", "maps_to": "Île de la Cité"},
            {"title": "paris", "author": "edward rutherfurd.",
             "match_type": "literal", "maps_to": "Montmartre"},
        ])
        assert [c["maps_to"] for c in out] == ["Île de la Cité"]

    def test_accented_and_plain_author_are_one_book(self):
        """The same author with and without the accent (NFC, NFD, or none) is one book."""
        import unicodedata

        from core.place_to_book import drop_repeated_titles

        out = drop_repeated_titles([
            {"title": "Blindness", "author": "José Saramago",
             "match_type": "literal", "maps_to": "Chiado"},
            {"title": "Blindness", "author": unicodedata.normalize("NFD", "José Saramago"),
             "match_type": "literal", "maps_to": "Baixa"},
            {"title": "Blindness", "author": "Jose Saramago",
             "match_type": "literal", "maps_to": "Alfama"},
        ])
        assert [c["maps_to"] for c in out] == ["Chiado"]

    def test_missing_author_falls_back_to_title(self):
        from core.place_to_book import drop_repeated_titles

        out = drop_repeated_titles([
            {"title": "Paris", "author": None, "match_type": "literal", "maps_to": "Marais"},
            {"title": "Paris", "author": "", "match_type": "literal", "maps_to": "Bastille"},
        ])
        assert [c["maps_to"] for c in out] == ["Marais"]


async def test_resolve_drops_a_repeated_title(monkeypatch):
    """Wiring: the resolver's answer carries each book once."""
    text = "Persuasion by Jane Austen is set in Bath. Northanger Abbey is set in Bath."
    cands = [
        {"title": "Persuasion", "author": "Jane Austen", "why_it_fits": "w",
         "match_type": "literal", "maps_to": "Bath"},
        {"title": "persuasion", "author": "Jane Austen", "why_it_fits": "w",
         "match_type": "literal", "maps_to": "Bath"},
        {"title": "Northanger Abbey", "author": "Jane Austen", "why_it_fits": "w",
         "match_type": "literal", "maps_to": "Bath"},
    ]
    resolver = _make_resolver(monkeypatch, text, cands, cache=_SpyCache())
    result = await resolver.resolve("Bath")
    assert [c.title for c in result.candidates] == ["Persuasion", "Northanger Abbey"]


class TestPromptV5PlaceToBook:
    """Luga, 2026-11-21: a small real town is searched for books before any
    empty answer, and v4's guardrails all still hold."""

    def _researcher(self):
        from agents.prompts import load_prompts

        return load_prompts("v5").place_to_book_researcher

    def test_v4_guardrails_carry_over(self):
        text = self._researcher()
        for rule in (
            "exists only inside fiction",
            "Do not substitute the real place",
            "AROUND {place}",
            "List each book ONCE",
            "never the translator",
            "region or a country",
        ):
            assert rule in text, rule
        assert text.format(place="Luga")

    def test_small_real_town_is_never_an_early_exit(self):
        text = self._researcher()
        assert "small real town" in text
        assert "NEVER a reason to stop" in text
        assert "ONLY early exit" in text
        # v4's exit fired on "obscure"; v5 must not.
        assert "If {place} is obscure" not in text

    def test_empty_answer_needs_book_searches_first(self):
        text = self._researcher()
        assert "MUST have run at least these two book searches" in text
        assert '"novels set in {place}"' in text and '"{place} in fiction"' in text
        assert "do not count as book searches" in text
        assert "region and country and with the history" in text

    def test_five_is_a_target_not_a_pass_mark(self):
        text = self._researcher()
        assert "never a pass mark" in text
        assert "1 or 2 confirmed books is a complete, valid answer" in text
        assert "at least 5 LITERAL" not in text

    def test_formatter_keeps_one_or_two_books(self):
        from agents.prompts import load_prompts

        text = load_prompts("v5").place_to_book_formatter
        assert "One or two grounded books is a valid answer" in text
        assert "Each book appears ONCE" in text and "MUST be null" in text
        assert text.format(place="Luga")


class TestPromptV4PlaceToBook:
    """ai-private#71: the revised researcher/formatter keep their guardrails."""

    def test_researcher_rules(self):
        from agents.prompts import load_prompts

        text = load_prompts("v4").place_to_book_researcher
        assert "exists only inside fiction" in text  # invented places → empty
        assert "Do not substitute the real place" in text
        assert "AROUND {place}" in text  # literal = inside the place typed
        assert "List each book ONCE" in text
        assert "never the translator" in text
        assert "region or a country" in text  # queries cover regions/countries
        assert "{place}" in text and text.format(place="Lisbon")

    def test_formatter_rules(self):
        from agents.prompts import load_prompts

        text = load_prompts("v4").place_to_book_formatter
        assert "Each book appears ONCE" in text
        assert '"vibe" at most' in text
        assert "MUST be null" in text
        assert text.format(place="Lisbon")


class TestNoBookSearchGuard:
    """Luga, 2026-11-21: an empty answer with no book search is retried once
    before any not-found is cached."""

    REALITY_CHECK = ["is Luga a real place", "where is Luga located"]
    LUGA_TEXT = "The Sixtieth Parallel is partly set near Luga."
    LUGA = [_candidate("The Sixtieth Parallel", match_type="literal", maps_to="Luga")]

    @pytest.mark.parametrize(
        ("queries", "expected"),
        [
            (["novels set in Luga"], True),
            (["Luga in fiction"], True),
            (["Luga, Leningrad Oblast literature"], True),
            (["роман Луга"], True),
            (["best books about Luga"], True),
            (["is Luga a real place", "where is Luga located"], False),
            (["Luga history World War II"], False),
            # ai#316 review: English words that a stem-only foreign
            # alternative used to match. A reality check is not a book search.
            (["Roman ruins in Trier"], False),
            (["Bath Roman baths location"], False),
            (["Romanesque churches near Trier"], False),
            (["livres se déroulant à Trier"], True),
            (["Romane die in Trier spielen"], True),
            (["novelas ambientadas en Lugo"], True),
            ([], False),
        ],
    )
    def test_searched_for_books(self, queries, expected):
        from core.place_to_book import searched_for_books

        assert searched_for_books(queries) is expected

    async def test_no_book_search_reruns_once_and_a_book_answer_is_kept(self, monkeypatch):
        # Run 1 is the Luga trace (reality checks only, empty answer); run 2
        # searches for books. The empty first answer must not be the verdict.
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, self.LUGA_TEXT, self.LUGA, run_counter=runs, cache=cache,
            queries_per_run=[self.REALITY_CHECK, ["novels set in Luga, Russia"]],
        )
        calls = []
        real = resolver._run_pipeline

        async def first_empty(place, place_qid=None):
            candidates, guide, text, queries, lookup = await real(place)
            calls.append(queries)
            return ([], guide, text, queries, lookup) if len(calls) == 1 else (candidates, guide, text, queries, lookup)

        monkeypatch.setattr(resolver, "_run_pipeline", first_empty)
        result = await resolver.resolve("Luga")

        assert len(runs) == 2
        assert result.found is True
        assert [c.title for c in result.candidates] == ["The Sixtieth Parallel"]
        import core.place_to_book as p2b

        assert [ttl for _, ttl in cache.writes] == [p2b.PLACE_TO_BOOK_TTL_SECONDS]

    async def test_a_place_the_researchers_call_invented_is_cached_as_not_found(self, monkeypatch):
        # Wakanda in the 2026-11-21 live eval: Step 0 stops before any book
        # search, twice. That is a verdict; caching it keeps an invented place
        # at two runs an hour instead of two runs per request.
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, "Wakanda is an invented place.", [], run_counter=runs,
            cache=cache, queries_per_run=[["is Wakanda a real place"]],
        )
        import core.place_to_book as p2b

        result = await resolver.resolve("Wakanda")
        await resolver.resolve("Wakanda")

        assert result.found is False
        assert len(runs) == 2  # one re-run, not a loop; the second ask is a cache hit
        assert [ttl for _, ttl in cache.writes] == [p2b._NOT_FOUND_TTL_SECONDS]

    async def test_two_runs_without_a_book_search_say_nothing_about_a_real_place(self, monkeypatch):
        """The Luga trace, twice: only reality checks, and nobody called the town invented."""
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, "I cannot confirm five books set in Luga.", [], run_counter=runs,
            cache=cache, queries_per_run=[self.REALITY_CHECK],
        )
        result = await resolver.resolve("Luga")
        assert (result.found, result.names_invented_place) == (False, False)
        assert cache.writes == [], "not remembered as 'no books here'"
        await resolver.resolve("Luga")
        assert len(runs) == 4, "the next request looks again"

    @pytest.mark.parametrize("text,place,invented", [
        ("Wakanda is an invented place.", "Wakanda", True),
        ("Wakanda is a fictional country and does not exist as a real-world destination.", "Wakanda", True),
        ("**Macondo** is an invented place.\n\nMacondo is a fictional town in a novel.", "Macondo", True),
        ("Macondo is an invented place.", "Macondo, Colombia", True),
        ("Zxqwerty Nonexistent Township is an invented place.", "Zxqwerty Nonexistent Township", True),
        ("", "Luga", False),
        ("I cannot confirm five books set in Luga.", "Luga", False),
        ("Luga is a real town in Russia. No book search was run.", "Luga", False),
        ("Luga is not an invented place.", "Luga", False),
        ("Luga is a town. Macondo is an invented place.", "Luga", False),
        ("Macondo is an invented place.", "Luga", False),
        # The researchers disagree, or one of them is unsure: the question is open.
        ("Luga is an invented place.\n\nLuga lies on the Luga river.", "Luga", False),
        ("Luga is an invented place.", "", False),
    ])
    def test_only_a_plain_statement_makes_a_place_invented(self, text, place, invented):
        from core.place_to_book import says_place_is_invented

        assert says_place_is_invented(text, place) is invented

    async def test_a_rerun_that_cannot_be_checked_is_never_written(self, monkeypatch):
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, "I cannot confirm five books set in Luga.", [], run_counter=runs,
            cache=cache, queries_per_run=[self.REALITY_CHECK],
        )
        real = resolver._run_pipeline
        calls = []

        async def second_malformed(place, place_qid=None):
            candidates, guide, text, queries, lookup = await real(place)
            calls.append(1)
            return (candidates, guide, text, queries, lookup) if len(calls) == 1 else (None, guide, text, queries, lookup)

        monkeypatch.setattr(resolver, "_run_pipeline", second_malformed)
        result = await resolver.resolve("Luga")

        assert result.found is False
        assert len(runs) == 2
        assert cache.writes == []

    async def test_empty_after_a_book_search_is_cached_without_a_rerun(self, monkeypatch):
        # Wakanda: the researcher looked for books and found none. That is a
        # real verdict, cached as not-found, with no second run.
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, "Wakanda is fictional.", [], run_counter=runs, cache=cache,
            queries_per_run=[["is Wakanda a real place", "novels set in Wakanda"]],
        )
        import core.place_to_book as p2b

        result = await resolver.resolve("Wakanda")

        assert result.found is False
        assert len(runs) == 1
        assert [ttl for _, ttl in cache.writes] == [p2b._NOT_FOUND_TTL_SECONDS]

    async def test_rerun_that_searches_books_and_finds_none_is_cached(self, monkeypatch):
        cache = _SpyCache()
        runs = []
        resolver = _make_resolver(
            monkeypatch, "No books found.", [], run_counter=runs, cache=cache,
            queries_per_run=[self.REALITY_CHECK, ["novels set in Zxq"]],
        )
        import core.place_to_book as p2b

        result = await resolver.resolve("Zxq")

        assert result.found is False
        assert len(runs) == 2
        assert [ttl for _, ttl in cache.writes] == [p2b._NOT_FOUND_TTL_SECONDS]


class TestRunCountersAddUp:
    """ai#327 review: the eval times the whole ``resolve()`` call, so its
    tokens and searches must cover every pipeline run, not only the last."""

    def test_add_token_usage(self):
        from core.place_to_book import add_token_usage

        a = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "cost_usd": 0.01, "cost_unknown": False}
        b = {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5, "cost_usd": 0.02, "cost_unknown": True}
        assert add_token_usage(None, None) is None
        assert add_token_usage(None, a) == a
        assert add_token_usage(a, None) == a
        summed = add_token_usage(a, b)
        assert summed["total_tokens"] == 10 and summed["input_tokens"] == 7
        assert summed["cost_usd"] == pytest.approx(0.03)
        assert summed["cost_unknown"] is True
        assert a["total_tokens"] == 5, "the first run's dict is not mutated"

    async def test_a_retried_resolve_reports_both_runs(self, monkeypatch):
        import core.place_to_book as p2b

        stats = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "cost_usd": 0.01, "cost_unknown": False}

        async def fake_usage(plugin):
            return dict(stats)

        monkeypatch.setattr(p2b, "collect_token_usage", fake_usage)
        runs = []
        first = ["is Luga a real place", "where is Luga located"]
        resolver = _make_resolver(
            monkeypatch, TestNoBookSearchGuard.LUGA_TEXT, TestNoBookSearchGuard.LUGA, run_counter=runs,
            cache=_SpyCache(), queries_per_run=[first, ["novels set in Luga, Russia"]],
        )
        real = resolver._run_pipeline
        calls = []

        async def first_empty(place, place_qid=None):
            candidates, guide, text, queries, lookup = await real(place)
            calls.append(1)
            return ([], guide, text, queries, lookup) if len(calls) == 1 else (candidates, guide, text, queries, lookup)

        monkeypatch.setattr(resolver, "_run_pipeline", first_empty)
        await resolver.resolve("Luga")

        assert len(runs) == 2
        assert resolver.last_run["token_usage"]["total_tokens"] == 10
        assert resolver.last_run["token_usage"]["cost_usd"] == pytest.approx(0.02)
        assert resolver.last_run["search_queries"] == 3

        # A fresh call starts from zero, not from the previous call's totals.
        await resolver.resolve("Luga")  # cache hit: no run
        assert resolver.last_run["search_queries"] == 0
        assert resolver.last_run["token_usage"] is None


class TestSearchedEvidence:
    """ai-private#142: a researcher that answered from memory is not evidence."""

    def test_text_of_a_researcher_that_did_not_search_is_left_out(self):
        from core.place_to_book import searched_text
        from core.run_harness import RunCapture

        capture = RunCapture(
            captured_texts={
                "place_to_book_researcher": ["From memory: Ulysses."],
                "place_to_book_nonfiction_researcher": ["Found: Dublin, a history."],
            },
            captured_queries={"place_to_book_nonfiction_researcher": ["nonfiction books about Dublin"]},
        )
        assert searched_text(capture) == "Found: Dublin, a history."

    async def test_a_receipt_with_sources_and_no_queries_is_a_search(self, monkeypatch):
        """Gemini can name the pages it used and leave the queries out."""
        runs = []
        sources = types.GroundingMetadata(
            grounding_chunks=[types.GroundingChunk(web=types.GroundingChunkWeb(title="Bath", uri="https://example.org/bath"))]
        )
        resolver = _make_resolver(
            monkeypatch, "Persuasion is set in Bath.",
            [_candidate("Persuasion", match_type="literal", maps_to="Bath")],
            run_counter=runs, queries_per_run=[sources],
        )
        result = await resolver.resolve("Bath")
        assert result.found is True and [c.title for c in result.candidates] == ["Persuasion"]

    async def test_books_with_no_search_run_once_more_and_are_never_cached(self, monkeypatch):
        cache, runs = _SpyCache(), []
        resolver = _make_resolver(
            monkeypatch, "Persuasion is set in Bath.",
            [_candidate("Persuasion", match_type="literal", maps_to="Bath")],
            run_counter=runs, cache=cache, queries_per_run=[None],
        )
        result = await resolver.resolve("Bath")
        assert result.found is False and len(runs) == 2 and cache.writes == []

    async def test_the_second_run_searches_and_its_books_are_kept(self, monkeypatch):
        runs = []
        resolver = _make_resolver(
            monkeypatch, "Persuasion is set in Bath.",
            [_candidate("Persuasion", match_type="literal", maps_to="Bath")],
            run_counter=runs, queries_per_run=[None, _BOOK_SEARCH],
        )
        result = await resolver.resolve("Bath")
        assert [c.title for c in result.candidates] == ["Persuasion"] and len(runs) == 2


class TestGuide:
    """The pick, the moments and the kind lines point only at books that survived."""

    BOOKS = [
        {"title": "The Siege", "author": "Helen Dunmore", "kind": "history"},
        {"title": "White Nights", "author": "Fyodor Dostoevsky", "kind": "love"},
    ]

    def _keep(self, **guide):
        from core.place_to_book import keep_guide_for

        return keep_guide_for(guide, self.BOOKS)

    def test_a_dropped_book_never_comes_back_through_the_pick_or_a_moment(self):
        out = self._keep(
            pick={"title": "Invented", "why": "w"},
            moments=[{"moment": "ride_home", "title": "Invented", "why": "w"}],
        )
        assert out["pick"] is None and out["moments"] == []

    def test_titles_take_the_candidates_spelling(self):
        out = self._keep(pick={"title": "the siege", "why": "w"})
        assert out["pick"]["title"] == "The Siege"

    def test_a_title_cut_before_its_subtitle_still_finds_the_one_book(self):
        from core.place_to_book import keep_guide_for

        books = [{"title": "The Sochi Project: An Atlas of War"}, {"title": "Paris Noir"}, {"title": "Paris Nights"}]
        def pick(title):
            return keep_guide_for({"pick": {"title": title, "why": "w"}}, books)["pick"]

        assert pick("The Sochi Project")["title"] == "The Sochi Project: An Atlas of War"
        assert pick("Paris") is None, "two books start with it"

    def test_a_moment_and_a_book_are_used_once(self):
        out = self._keep(moments=[
            {"moment": "ride_home", "title": "The Siege", "why": "a"},
            {"moment": "ride_home", "title": "White Nights", "why": "b"},
            {"moment": "in_a_cafe", "title": "The Siege", "why": "c"},
        ])
        assert [(m["moment"], m["title"]) for m in out["moments"]] == [("ride_home", "The Siege")]

    def test_a_line_needs_a_book_of_its_kind(self):
        out = self._keep(kind_lines=[{"kind": "crime", "line": "x"}, {"kind": "love", "line": "y"}])
        assert out["kind_lines"] == [{"kind": "love", "line": "y"}]

    @pytest.mark.parametrize("author", ["Unspecified", "unknown", "", "Various Authors", "Createspace Independent Publishing Platform"])
    def test_a_book_with_no_named_author_is_dropped(self, author):
        from core.place_to_book import drop_unnamed_authors

        assert drop_unnamed_authors([{"title": "T", "author": author}, self.BOOKS[0]]) == [self.BOOKS[0]]


class TestTopUp:
    """ai-private#142: a short list gets one more run, and the two are merged."""

    TEXT = "Persuasion and Northanger Abbey are set in Bath."

    def _resolver(self, monkeypatch, second):
        monkeypatch.setattr("core.place_to_book.TOP_UP_BELOW", 6)
        runs = []
        resolver = _make_resolver(
            monkeypatch, self.TEXT, [_candidate("Persuasion", match_type="literal", maps_to="Bath")],
            run_counter=runs,
        )
        real = resolver._run_pipeline

        async def run(place, place_qid=None):
            first = await real(place)
            return first if len(runs) == 1 else second(first)

        monkeypatch.setattr(resolver, "_run_pipeline", run)
        return resolver, runs

    async def test_new_books_are_added_once(self, monkeypatch):
        more = [
            _candidate("persuasion", match_type="literal", maps_to="Bath"),
            _candidate("Northanger Abbey", match_type="literal", maps_to="Bath"),
            _candidate("Wholly Fabricated Nonsense", match_type="literal", maps_to="Bath"),
        ]
        resolver, runs = self._resolver(monkeypatch, lambda first: (more, *first[1:]))
        result = await resolver.resolve("Bath")
        assert [c.title for c in result.candidates] == ["Persuasion", "Northanger Abbey"]
        assert len(runs) == 2

    async def test_a_failed_second_run_keeps_the_first_answer(self, monkeypatch):
        def boom(first):
            raise RuntimeError("503")

        resolver, _ = self._resolver(monkeypatch, boom)
        assert [c.title for c in (await resolver.resolve("Bath")).candidates] == ["Persuasion"]


# --- books that only name the place (ai-private#86) -----------------------------------------------

BERDYCHIV = "Berdychiv, Ukraine"
LINE = "MENTIONED: Three Sisters by Anton Chekhov | Chebutykin reads aloud that Balzac was married in Berdychiv. | gutenberg.org"
SISTERS = _candidate("Three Sisters", "Anton Chekhov", "mentioned", None) | {
    "mention": "Chebutykin reads aloud that Balzac was married in Berdychiv."}
HUMAN = _candidate("In the Town of Berdichev", "Vasily Grossman", "literal", "Berdychiv")
MOOD = _candidate("Tevye the Dairyman", "Sholem Aleichem", "vibe", None)
RESEARCH = f"In the Town of Berdichev by Vasily Grossman happens in Berdychiv.\nTevye the Dairyman feels like it.\n{LINE}"


def _mentions(monkeypatch, research=RESEARCH, candidates=(MOOD, SISTERS, HUMAN), on=True, **kwargs):
    resolver = _make_resolver(monkeypatch, research, list(candidates), **kwargs)
    resolver.mentions = on
    return resolver


def _requests(**switch):
    """Everything the flow sends that the switch can touch: instructions and output schemas."""
    import json as js

    from google.adk.tools import google_search

    from agents.orchestrator import create_place_to_book_workflow

    workflow = create_place_to_book_workflow("m", google_search, "Dublin", **switch)
    nodes = [n for e in workflow.edges for i in e for n in (i if isinstance(i, tuple) else (i,)) if hasattr(n, "instruction")]
    return {n.name: (n.instruction, js.dumps(n.output_schema.model_json_schema()) if n.output_schema else "") for n in nodes}


def test_with_the_switch_off_the_request_is_v19s():
    """Review of 2026-12-26: hidden mentions cost searches. Off means today's request, word for word."""
    from agents.prompts import load_prompts

    off, on = _requests(), _requests(mentions=True)
    old = load_prompts("v19")
    assert off["place_to_book_researcher"][0] == old.place_to_book_researcher.format(place="Dublin")
    assert off["place_to_book_formatter"][0] == old.place_to_book_formatter.format(place="Dublin")
    assert not [name for name, sent in off.items() if "mention" in sent[1].lower() or "MENTIONED" in sent[0]]
    changed = {name for name in on if on[name] != off[name]}
    assert changed == {"place_to_book_researcher", "place_to_book_formatter"}
    assert '"books that mention DESTINATION"' in on["place_to_book_researcher"][0]
    assert "mentioned" in on["place_to_book_formatter"][1]


def test_saved_answers_stay_and_each_switch_has_its_own():
    assert cache_key("Lisbon") == "place2book:v3:v18:lisbon"
    assert cache_key("Lisbon", mentions=True) not in (cache_key("Lisbon"), cache_key("Lisbon", "both", mentions=True))


@pytest.mark.parametrize("on", [True, False])
async def test_hidden_mentions_never_count_for_the_top_up(monkeypatch, on):
    import core.place_to_book as p2b

    runs = []
    resolver = _mentions(monkeypatch, on=on, run_counter=runs)
    monkeypatch.setattr(p2b, "TOP_UP_BELOW", 3)
    await resolver.resolve(BERDYCHIV)
    assert len(runs) == (1 if on else 2), "two visible books are fewer than three"


async def test_a_mention_comes_back_with_its_line_between_the_scenes_and_the_mood(monkeypatch):
    result = await _mentions(monkeypatch).resolve(BERDYCHIV)
    assert [(c.title, c.match_type) for c in result.candidates] == [
        ("In the Town of Berdichev", "literal"), ("Three Sisters", "mentioned"), ("Tevye the Dairyman", "vibe")]
    assert [c.mention for c in result.candidates] == [None, SISTERS["mention"], None]
    assert result.candidates[1].maps_to is None


@pytest.mark.parametrize("research", [
    RESEARCH.replace(LINE, "Three Sisters by Anton Chekhov mentions Berdychiv."),  # no evidence line
    RESEARCH.replace("| gutenberg.org", "|"), RESEARCH.replace("gutenberg.org", "none"),  # no source
    RESEARCH.replace("gutenberg.org", "my own knowledge"),
    RESEARCH.replace("married in Berdychiv", "married in Ukraine"),  # the line does not name the place
    RESEARCH.replace("Three Sisters by Anton Chekhov |", "Uncle Vanya by Anton Chekhov |") + "\nThree Sisters is a play.",
    RESEARCH.replace("Chebutykin reads aloud that Balzac was married in", "A character comes from"),  # another claim
])
async def test_a_mention_without_its_evidence_is_dropped(monkeypatch, research):
    result = await _mentions(monkeypatch, research).resolve(BERDYCHIV)
    assert [c.title for c in result.candidates] == ["In the Town of Berdichev", "Tevye the Dairyman"]


async def test_a_mention_that_nobody_searched_for_is_dropped(monkeypatch):
    result = await _mentions(monkeypatch, queries_per_run=[None]).resolve(BERDYCHIV)
    assert result.found is False


@pytest.mark.parametrize("maps_to, kept", [("St. Barbara's Church", "St. Barbara's Church"), ("Lviv Opera", None), ("Berdychiv", None)])
async def test_a_mention_has_a_place_on_the_map_only_when_its_line_names_one(monkeypatch, maps_to, kept):
    research = RESEARCH.replace("married in Berdychiv", "married at St. Barbara's Church in Berdychiv")
    result = await _mentions(monkeypatch, research, [{**SISTERS, "maps_to": maps_to}]).resolve(BERDYCHIV)
    assert result.candidates[0].maps_to == kept


async def test_off_leaves_mentions_out_and_never_reads_an_answer_that_has_them(monkeypatch):
    cache = _SpyCache()
    for on, labels in ((True, ["literal", "mentioned", "vibe"]), (False, ["literal", "vibe"]), (True, ["literal", "mentioned", "vibe"])):
        result = await _mentions(monkeypatch, on=on, cache=cache).resolve(BERDYCHIV)
        assert [c.match_type for c in result.candidates] == labels
    assert len(cache.writes) == 2 and result.cached


async def test_only_mentions_while_they_are_off_is_an_honest_not_found(monkeypatch):
    result = await _mentions(monkeypatch, candidates=[SISTERS], on=False).resolve(BERDYCHIV)
    assert (result.found, result.candidates, result.pick) == (False, [], None)


async def test_a_mention_is_never_the_one_book_to_read(monkeypatch):
    state = {"candidates": [SISTERS, HUMAN], "pick": {"title": "Three Sisters", "why": "Balzac was married in Berdychiv."},
             "moments": [{"moment": "on_the_way", "title": "Three Sisters", "why": "A play."}], "kind_lines": []}
    result = await _mentions(monkeypatch, state_value=state).resolve(BERDYCHIV)
    assert result.found and result.pick is None and result.moments == []


def test_the_stronger_label_of_a_repeated_book_stays():
    from core.place_to_book import drop_repeated_titles

    vibe, literal = {**SISTERS, "match_type": "vibe"}, {**SISTERS, "match_type": "literal"}
    assert drop_repeated_titles([vibe, SISTERS]) == [SISTERS]
    assert drop_repeated_titles([SISTERS, literal, vibe]) == [literal]


async def test_the_eval_case_whose_answer_is_a_mention_only(monkeypatch):
    import json

    from evaluation.tools.run_place_to_book_eval import EVALSET_FILE, HARD_METRICS, aggregate_metrics, score_case

    with open(EVALSET_FILE, encoding="utf-8") as f:
        case = next(c for c in json.load(f)["eval_cases"] if c["eval_id"] == "p2b_mention_only_berdychiv")
    assert case["place"] == BERDYCHIV

    async def scored(book, on=True):
        result = await _mentions(monkeypatch, candidates=[book], on=on).resolve(case["place"])
        return score_case(result, case["expect"], case["min_literal"], expected_mentions=case["expected_mentions"])

    right = await scored(SISTERS)
    assert right["pass"] and right["grounding_clean"] and right["n_mentioned"] == 1
    wrong = await scored({**SISTERS, "match_type": "literal", "maps_to": "Berdychiv"})
    assert not wrong["pass"] and wrong["n_mentions_wrong"] == 1
    assert "mentions_correct" in HARD_METRICS and aggregate_metrics([right, wrong])["mentions_correct"] == 0.5
    assert not (await scored(MOOD))["pass"], "the mention has to come back"


def test_only_the_general_researcher_looks_for_mentions():
    from agents.prompts import load_prompts, prompt_block

    new, old = load_prompts("v20"), load_prompts("v19")
    rules = prompt_block("place_to_book_mentions")
    assert "MENTIONED: <title> by <author> |" in rules and "fewer than 5 LITERAL books" in rules
    assert "LITERAL, MENTIONED, VIBE" in prompt_block("place_to_book_mentions_format")
    # Longer story prompts make the model search less (prompt v14), so theirs stays.
    for name in ("place_to_book_researcher", "place_to_book_formatter", "place_to_book_story_researcher"):
        assert getattr(new, name) == getattr(old, name)


@pytest.mark.parametrize("value, on", [(None, False), ("true", True), ("false", False)])
def test_the_app_reads_the_switch(monkeypatch, value, on):
    from common.config import load_config

    monkeypatch.delenv("PLACE_MENTIONS_ENABLED", raising=False)
    if value:
        monkeypatch.setenv("PLACE_MENTIONS_ENABLED", value)
    assert load_config().place_mentions_enabled is on


@pytest.mark.parametrize("heading", [
    "**MENTIONED:**", "MENTIONED: none found", "MENTIONED: Three Sisters by Anton Chekhov - Balzac was married in Berdychiv - gutenberg.org",
    "MENTIONED: Three Sisters by Anton Chekhov | gutenberg.org", "MENTIONED: |", "MENTIONED: ||||",
])
@pytest.mark.parametrize("on", [True, False])
async def test_a_mentioned_line_of_another_shape_is_skipped(monkeypatch, heading, on):
    """Review of 2026-12-26: a line with no pipe raised, and the paid search was lost."""
    books = [(c.title, c.match_type) for c in (await _mentions(
        monkeypatch, RESEARCH.replace(LINE, f"{heading}\n{LINE}"), on=on).resolve(BERDYCHIV)).candidates]
    assert books == [("In the Town of Berdichev", "literal"), *([("Three Sisters", "mentioned")] if on else []), ("Tevye the Dairyman", "vibe")]


async def test_a_fault_in_the_mention_check_costs_only_the_mentions(monkeypatch):
    def broken(_text):
        raise RuntimeError("parser")

    monkeypatch.setattr("core.place_to_book._mention_lines", broken)
    result = await _mentions(monkeypatch).resolve(BERDYCHIV)
    assert [c.title for c in result.candidates] == ["In the Town of Berdichev", "Tevye the Dairyman"]

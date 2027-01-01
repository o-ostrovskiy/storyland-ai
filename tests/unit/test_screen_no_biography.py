"""ai-private#106: a film or series journey never stands on its creator's biography.

The case: an original film (*The Altruist*, no source book) got a Day 1 in its
director's birthplace, with a woods stop tagged "Filmed here" and "vibe" and a
reason about the director's early life. Two deterministic checks now stop it:

* discovery: a screen region must touch a place the context research ties to
  the work (``story_locations`` / ``filming_locations``); with none, discovery
  ends as ``NoRegions``, the site's honest empty state;
* composition: a ``filmed_here`` stop must name its ``filming_scene``; without
  one it is dropped, the demoted ``set_here`` stops included.

Books are untouched by both.
"""

from types import SimpleNamespace

import pytest
from google.adk.events import Event
from google.adk.events.event_actions import EventActions
from google.adk.workflow import Workflow

from core.events import ItineraryReady, Phase, RegionsReady, WorkflowComplete, WorkflowError
from core.executor import SCREEN_JOURNEY_EMPTY, screen_journey_empty_message
from core.extraction import extract_expansion_from_state, extract_itinerary_from_response
from core.guardrails.screen_claims import (
    drop_filmed_here_without_filming_scene,
    drop_unclaimed_screen_stops,
)
from core.guardrails.screen_regions import (
    keep_evidenced_screen_regions,
    region_has_evidence,
    screen_evidence,
)
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from models.work import WorkRef

ALTRUIST = WorkRef(kind="film", title="The Altruist", creator="Kristoffer Borgli", year=2026)


def _stop(name, claim, match_type="vibe", scene=None, source=None):
    return {
        "name": name,
        "type": "landmark",
        "reason": "r",
        "time_of_day": "morning",
        "screen_claim": claim,
        "match_type": match_type,
        "grounding_source": source,
        "filming_scene": scene,
    }


def _city(name, country, *stops):
    return {"name": name, "country": country, "days_suggested": 1, "overview": "o", "stops": list(stops)}


def _region(region_id, *cities, admin_area=None, primary=None):
    return {
        "region_id": region_id,
        "region_name": "r",
        "cities": [{"name": c, "country": k} for c, k in cities],
        "admin_area": admin_area,
        "primary_locality": primary,
        "estimated_days": 2,
        "travel_note": "t",
        "highlights": "h",
    }


# What staging produced for The Altruist (ai-private#106), reduced to its shape.
BIOGRAPHY_ITINERARY = {
    "cities": [
        _city(
            "Sarpsborg",
            "Norway",
            _stop("Sarpsborg Forest Trails", "filmed_here"),  # no filming scene
        )
    ],
    "summary_text": "s",
}


# ── composition: filmed_here needs a filming scene ───────────────────────────


class TestFilmedHereNeedsAScene:
    @pytest.mark.parametrize("scene", [None, "", "   ", 3])
    def test_a_filmed_here_stop_without_a_scene_is_dropped(self, scene):
        it = {
            "cities": [
                _city("Oslo", "Norway", _stop("Akershus", "filmed_here", scene=scene)),
                _city("Bergen", "Norway", _stop("Bryggen", "filmed_here", scene="The harbour scene")),
                _city("Arrived empty", "Norway"),
            ]
        }
        out = drop_filmed_here_without_filming_scene(it, "film")
        # the city this check emptied goes; one that arrived empty is not its business
        assert [c["name"] for c in out["cities"]] == ["Bergen", "Arrived empty"]

    def test_a_filmed_here_stop_with_its_scene_stays(self):
        stop = _stop("Akershus", "filmed_here", scene="The rooftop chase")
        it = {"cities": [_city("Oslo", "Norway", stop)]}
        assert drop_filmed_here_without_filming_scene(it, "series")["cities"][0]["stops"] == [stop]

    def test_set_here_stops_are_left_to_their_own_rule(self):
        stops = [_stop("A", "set_here", "literal", source="s")]
        it = {"cities": [_city("Paris", "France", *stops)]}
        assert drop_filmed_here_without_filming_scene(it, "film")["cities"][0]["stops"] == stops

    def test_a_book_journey_is_untouched(self):
        it = {"cities": [_city("Bath", "UK", _stop("Pump Room", "filmed_here"))]}
        assert len(drop_filmed_here_without_filming_scene(it, "book")["cities"][0]["stops"]) == 1

    def test_expansion_places_are_checked_too(self):
        out = drop_filmed_here_without_filming_scene(
            {"places": [_stop("A", "filmed_here"), _stop("B", "filmed_here", scene="x")]},
            "film",
            stops_path="expansion",
        )
        assert [p["name"] for p in out["places"]] == ["B"]

    @pytest.mark.parametrize("holder", [None, {}, {"cities": "x"}, {"cities": [None, {"stops": None}]}])
    def test_odd_shapes_never_raise(self, holder):
        assert drop_filmed_here_without_filming_scene(holder, "film") == holder


# ── composition: a stop with no claim is not a third kind (ADR #46, 2026-12-07) ──


class TestUnclaimedStopsAreDropped:
    def test_an_unclaimed_stop_is_dropped_and_its_city_goes(self):
        it = {
            "cities": [
                _city("Oslo", "Norway", _stop("Akershus", "filmed_here", scene="The rooftop chase")),
                _city("Sarpsborg", "Norway", {**_stop("Woods", None), "reason": "the director's early life"}),
                _city("Arrived empty", "Norway"),
            ]
        }
        out = drop_unclaimed_screen_stops(it, "series")
        assert [c["name"] for c in out["cities"]] == ["Oslo", "Arrived empty"]

    def test_set_here_and_filmed_here_stops_are_kept(self):
        stops = [_stop("A", "set_here", "literal", source="s"), _stop("B", "filmed_here", scene="x")]
        it = {"cities": [_city("Paris", "France", *stops)]}
        assert drop_unclaimed_screen_stops(it, "film")["cities"][0]["stops"] == stops

    @pytest.mark.parametrize("claim", [None, "", "vibe"])
    def test_any_claim_but_the_two_kinds_counts_as_unclaimed(self, claim):
        it = {"cities": [_city("Paris", "France", _stop("A", claim), _stop("B", "set_here"))]}
        assert [s["name"] for s in drop_unclaimed_screen_stops(it, "film")["cities"][0]["stops"]] == ["B"]

    def test_a_book_journey_is_untouched(self):
        it = {"cities": [_city("Bath", "UK", _stop("Pump Room", None))]}
        assert len(drop_unclaimed_screen_stops(it, "book")["cities"][0]["stops"]) == 1

    @pytest.mark.parametrize("holder", [None, {}, {"cities": "x"}, {"cities": [None, {"stops": None}]}])
    def test_odd_shapes_never_raise(self, holder):
        assert drop_unclaimed_screen_stops(holder, "film") == holder


def _accessor(work_kind, itinerary, expansion=None, suggestions=()):
    return SimpleNamespace(
        grounding_research_text="",
        all_discovery_unverified=False,
        work_kind=work_kind,
        composer_envelope={"itinerary": itinerary, "suggestions": list(suggestions)},
        final_itinerary=None,
        last_expansion=expansion,
        book_context=None,
    )


class TestExtractionPath:
    def test_the_altruist_biography_day_leaves_no_stop_and_no_city(self):
        itinerary, _ = extract_itinerary_from_response(None, _accessor("film", BIOGRAPHY_ITINERARY))
        assert itinerary["cities"] == []

    def test_a_set_here_demoted_without_a_scene_is_dropped_not_relabelled(self):
        it = {
            "cities": [
                _city(
                    "Rome",
                    "Italy",
                    _stop("Piazza", "set_here", "vibe"),  # demoted, no scene → dropped
                    _stop("Spanish Steps", "filmed_here", scene="The opening walk"),
                )
            ],
            "summary_text": "s",
        }
        itinerary, _ = extract_itinerary_from_response(None, _accessor("film", it))
        stops = itinerary["cities"][0]["stops"]
        assert [(s["name"], s["screen_claim"]) for s in stops] == [("Spanish Steps", "filmed_here")]

    def test_a_book_journey_keeps_its_stops(self):
        it = {"cities": [_city("Bath", "UK", _stop("Pump Room", "filmed_here"))], "summary_text": "s"}
        itinerary, _ = extract_itinerary_from_response(None, _accessor("book", it))
        assert [s["name"] for s in itinerary["cities"][0]["stops"]] == ["Pump Room"]

    def test_an_expansion_drops_an_unevidenced_filmed_here(self):
        expansion = {"parent_city": "Oslo", "places": [_stop("Woods", "filmed_here")], "suggestions": []}
        out = extract_expansion_from_state(_accessor("film", {"cities": []}, expansion=expansion))
        assert out["places"] == []

    def test_a_chip_naming_a_city_the_scene_check_emptied_is_removed(self):
        # Codex P2 on #336: Sarpsborg's only stop has no scene, so the city goes;
        # its "Add restaurants" chip must go too, or expand() files the places
        # under Oslo (cities[0]), the MYS-660 defect.
        it = {
            "cities": [
                _city("Oslo", "Norway", _stop("Akershus", "filmed_here", scene="The rooftop chase")),
                _city("Sarpsborg", "Norway", _stop("Woods", "filmed_here")),
            ],
            "summary_text": "s",
        }
        chips = [
            {"label": "Add restaurants", "action_prompt": "Add restaurants in Sarpsborg"},
            {"label": "Add cafes", "action_prompt": "Find cafes in Oslo"},
        ]
        itinerary, suggestions = extract_itinerary_from_response(
            None, _accessor("film", it, suggestions=chips)
        )
        assert [c["name"] for c in itinerary["cities"]] == ["Oslo"]
        assert [s["action_prompt"] for s in suggestions] == ["Find cafes in Oslo"]

    def test_an_unclaimed_biography_stop_is_dropped_with_its_city_and_chip(self):
        # The reviewer's probe on #336: no claim, an "early life" reason.
        it = {
            "cities": [
                _city("Oslo", "Norway", _stop("Akershus", "filmed_here", scene="The rooftop chase")),
                _city("Sarpsborg", "Norway", {**_stop("Woods", None), "reason": "the director's early life"}),
            ],
            "summary_text": "s",
        }
        chips = [{"label": "Add restaurants", "action_prompt": "Add restaurants in Sarpsborg"}]
        itinerary, suggestions = extract_itinerary_from_response(
            None, _accessor("film", it, suggestions=chips)
        )
        assert [c["name"] for c in itinerary["cities"]] == ["Oslo"]
        assert suggestions == []

    def test_a_book_journey_keeps_its_unclaimed_stops(self):
        it = {"cities": [_city("Bath", "UK", _stop("Pump Room", None))], "summary_text": "s"}
        itinerary, _ = extract_itinerary_from_response(None, _accessor("book", it))
        assert [s["name"] for s in itinerary["cities"][0]["stops"]] == ["Pump Room"]

    def test_an_unclaimed_restaurant_expansion_on_a_film_journey_is_kept(self):
        # Item 5 on #336: the expansion formatter writes no screen claim (no
        # screen overlay), so an "Add restaurants" expansion arrives unclaimed.
        # The unclaimed drop is composition-only; here the places stay, with no
        # claim, so the page draws no "Filmed here" or "Set here" pill on them.
        restaurant = {**_stop("Maaemo", None), "type": "restaurant"}
        expansion = {"parent_city": "Oslo", "places": [restaurant], "suggestions": []}
        out = extract_expansion_from_state(_accessor("film", {"cities": []}, expansion=expansion))
        assert [(p["name"], p["type"], p["screen_claim"]) for p in out["places"]] == [
            ("Maaemo", "restaurant", None)
        ]


# ── discovery: a screen region needs the work's own places ───────────────────


class TestScreenRegions:
    def test_with_no_filming_or_story_location_every_region_goes(self):
        ra = {"regions": [_region(1, ("Sarpsborg", "Norway"), ("Fredrikstad", "Norway"))], "analysis_note": "n"}
        out, dropped = keep_evidenced_screen_regions(
            ra, "film", {"story_locations": [], "filming_locations": []}
        )
        assert dropped == 1
        assert out["regions"] == []
        assert out["analysis_note"] == "n"
        assert len(ra["regions"]) == 1  # the input is never mutated

    def test_only_the_region_with_a_filming_location_stays(self):
        ra = {"regions": [_region(1, ("Sarpsborg", "Norway")), _region(2, ("Oslo", "Norway"))]}
        out, dropped = keep_evidenced_screen_regions(
            ra, "film", {"filming_locations": ["Akershus Fortress, Oslo, Norway"]}
        )
        assert dropped == 1
        assert [r["region_id"] for r in out["regions"]] == [2]

    def test_a_story_location_counts_as_evidence(self):
        ra = {"regions": [_region(1, ("Paris", "France"))]}
        assert keep_evidenced_screen_regions(ra, "series", {"story_locations": ["Paris"]}) == (ra, 0)

    @pytest.mark.parametrize(
        "region, entry",
        [
            (_region(1, ("Dubrovnik", "Croatia")), "Dubrovnik Old Town"),
            (_region(1, ("Belfast", "UK"), admin_area="Northern Ireland"), "Northern Ireland"),
            (_region(1, ("New York City", "USA")), "New York, USA"),
            (_region(1, ("Montréal", "Canada")), "Montreal"),
            (_region(1, ("Bergen", "Norway")), "Norway"),  # the sources said only the country
            (_region(1, ("Belfast", "UK")), "United Kingdom"),  # country aliases (Codex P2 on #336)
            (_region(1, ("Belfast", "United Kingdom")), "U.K."),
            # Letters NFKD leaves alone are transliterated first (Codex P2 on 551ea79).
            (_region(1, ("Łódź", "Poland")), "Lodz, Poland"),
            (_region(1, ("Lodz", "Poland")), "Łódź Fabryczna station, Łódź"),
            (_region(1, ("Tromsø", "Norway")), "Tromso, Norway"),
            (_region(1, ("Reykjavik", "Iceland"), admin_area="Höfuðborgarsvæðið"), "Hofudborgarsvaedid"),
        ],
    )
    def test_matching_is_by_whole_place_words(self, region, entry):
        assert region_has_evidence(region, [entry])

    @pytest.mark.parametrize(
        "region, entry",
        [
            (_region(1, ("Rome", "Italy")), "Romeo's Diner, Verona"),
            (_region(1, ("Sarpsborg", "Norway")), "Oslo, Norway"),  # a country part is not the country
            (_region(1, ("Sarpsborg", "Norway")), ""),
            (_region(1, ("Belfast", "UK")), "Ireland"),  # a different country, resolved
        ],
    )
    def test_a_region_away_from_the_evidence_does_not_match(self, region, entry):
        assert not region_has_evidence(region, [entry])

    def test_a_book_is_untouched(self):
        ra = {"regions": [_region(1, ("Bath", "UK"))]}
        assert keep_evidenced_screen_regions(ra, "book", {}) == (ra, 0)

    @pytest.mark.parametrize("ra", [None, {}, {"regions": "x"}])
    def test_odd_shapes_never_raise(self, ra):
        assert keep_evidenced_screen_regions(ra, "film", None) == (ra, 0)

    def test_evidence_reads_only_the_two_typed_lists(self):
        ctx = {"story_locations": ["Paris", 3, " "], "filming_locations": ["Nice"], "time_period": "1990s"}
        assert screen_evidence(ctx) == ["Paris", "Nice"]
        assert screen_evidence(None) == []


def _make_executor(monkeypatch, region_analysis, book_context):
    """A WorkflowExecutor whose discovery run writes the given state, no model."""
    import core.executor as ex
    from core.executor import APP_NAME, WorkflowExecutor
    from services.session_service import create_session_service

    monkeypatch.setattr(
        "core.flows.discovery.create_book_to_place_discovery_workflow", lambda *a, **k: Workflow(name="stub_workflow")
    )

    class _FakeRunner:
        def __init__(self, *args, **kwargs):
            self._session_service = kwargs.get("session_service")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run_async(self, user_id, session_id, new_message):
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=session_id
            )
            await self._session_service.append_event(
                session,
                Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(
                        state_delta={
                            SessionStateKeys.REGION_ANALYSIS: region_analysis,
                            SessionStateKeys.BOOK_CONTEXT: book_context,
                        }
                    ),
                ),
            )
            if False:  # an async generator that yields no events
                yield None

    monkeypatch.setattr(ex, "Runner", _FakeRunner)
    config = ExecutorConfig(model_name="gemini-2.0-flash", google_api_key="test-key")
    return WorkflowExecutor(
        config=config, session_service=create_session_service(use_database=False), model=object()
    )


class TestDiscoverySeam:
    async def test_an_original_film_with_only_biography_regions_ends_as_no_regions(self, monkeypatch):
        executor = _make_executor(
            monkeypatch,
            {"regions": [_region(1, ("Sarpsborg", "Norway"))], "analysis_note": "n"},
            {"story_locations": [], "filming_locations": [], "is_fictional_world": None},
        )
        events = [e async for e in executor.discover("The Altruist", "Kristoffer Borgli", work=ALTRUIST)]
        assert not any(isinstance(e, RegionsReady) for e in events)
        errors = [e for e in events if isinstance(e, WorkflowError)]
        assert [e.error_type for e in errors] == ["NoRegions"]
        assert any(isinstance(e, WorkflowComplete) for e in events)

    async def test_only_the_evidenced_region_is_emitted(self, monkeypatch):
        executor = _make_executor(
            monkeypatch,
            {"regions": [_region(1, ("Sarpsborg", "Norway")), _region(2, ("Oslo", "Norway"))]},
            {"filming_locations": ["Oslo"]},
        )
        events = [e async for e in executor.discover("The Altruist", "Kristoffer Borgli", work=ALTRUIST)]
        ready = [e for e in events if isinstance(e, RegionsReady)]
        assert [r["region_id"] for r in ready[0].regions] == [2]

    async def test_a_book_keeps_every_region(self, monkeypatch):
        executor = _make_executor(
            monkeypatch,
            {"regions": [_region(1, ("Chawton", "England"))]},
            {"primary_locations": ["Bath"]},
        )
        events = [e async for e in executor.discover("Persuasion", "Jane Austen")]
        ready = [e for e in events if isinstance(e, RegionsReady)]
        assert [r["region_id"] for r in ready[0].regions] == [1]


# ── compose: a screen journey the checks emptied ends as NoRegions ───────────


def _compose_events(monkeypatch, work, itinerary):
    """The real discover → compose path with an Oslo region and a stubbed composer."""
    import json

    from tests.unit.test_golden_stream import _make_executor as _golden_executor
    from tests.unit.test_golden_stream import _state_writing_runner

    executor, ex = _golden_executor(monkeypatch)
    monkeypatch.setattr(
        ex,
        "Runner",
        _state_writing_runner(
            lambda: {
                SessionStateKeys.REGION_ANALYSIS: {
                    "regions": [_region(1, ("Oslo", "Norway"))],
                    "analysis_note": "n",
                },
                SessionStateKeys.BOOK_CONTEXT: {"filming_locations": ["Oslo"], "story_locations": []},
            }
        ),
    )
    kwargs = {"book_title": "The Altruist", "author": "Kristoffer Borgli"}
    if work is not None:
        kwargs["work"] = work
    job_id = None

    async def run():
        nonlocal job_id
        async for ev in executor.discover(**kwargs):
            job_id = getattr(ev, "job_id", job_id)
        envelope = {"itinerary": itinerary, "suggestions": []}
        monkeypatch.setattr(
            ex,
            "Runner",
            _state_writing_runner(
                lambda: {SessionStateKeys.COMPOSER_ENVELOPE: json.loads(json.dumps(envelope))}
            ),
        )
        return [ev async for ev in executor.compose(job_id=job_id, region_ids=[1])]

    return run()


EMPTIED_BY_THE_CHECKS = {
    "cities": [
        _city(
            "Oslo",
            "Norway",
            _stop("Woods", "filmed_here"),  # no scene
            {**_stop("Childhood home", None), "reason": "the director's early life"},
        )
    ],
    "summary_text": "Day 1 in Oslo, where the director grew up.",
}


class TestComposeSeam:
    async def test_a_film_compose_the_checks_emptied_ends_as_screen_journey_empty(self, monkeypatch):
        events = await _compose_events(monkeypatch, ALTRUIST, EMPTIED_BY_THE_CHECKS)
        assert not any(isinstance(e, ItineraryReady) for e in events)
        errors = [e for e in events if isinstance(e, WorkflowError)]
        assert [(e.error_type, e.phase) for e in errors] == [(SCREEN_JOURNEY_EMPTY, Phase.COMPOSITION)]
        # Its own words, not the book "check the spelling" empty state (Gatsby 2013).
        assert errors[0].message == screen_journey_empty_message("film")
        assert "spelling" not in errors[0].message and "book" not in errors[0].message
        assert any(isinstance(e, WorkflowComplete) for e in events)

    async def test_a_film_compose_with_an_evidenced_stop_is_ready(self, monkeypatch):
        it = {
            "cities": [_city("Oslo", "Norway", _stop("Akershus", "filmed_here", scene="The rooftop chase"))],
            "summary_text": "s",
        }
        events = await _compose_events(monkeypatch, ALTRUIST, it)
        ready = [e for e in events if isinstance(e, ItineraryReady)]
        assert [c["name"] for c in ready[0].itinerary["cities"]] == ["Oslo"]
        assert not any(isinstance(e, WorkflowError) for e in events)

    async def test_a_book_compose_is_untouched(self, monkeypatch):
        it = {"cities": [_city("Oslo", "Norway", _stop("Akershus", None))], "summary_text": "s"}
        events = await _compose_events(monkeypatch, None, it)
        assert any(isinstance(e, ItineraryReady) for e in events)


# ── ai-private#143 follow-up: a region's own highlights can name the evidence ──

_STAR_WARS_RESEARCH = {
    "story_locations": [],
    # prod 2026-12-14, trace 8509953d: Death Valley came back as its spots, Elstree without its town
    "filming_locations": [
        "Matmata, Tunisia", "Nefta, Tunisia", "Chott el Djerid, Tunisia", "Sidi Bouhlel, Tunisia",
        "Stovepipe Wells, United States", "Artists Palette, United States", "Desolation Canyon, United States",
        "Elstree Studios, United Kingdom", "Tikal, Guatemala",
    ],
}


def _described(region_id, highlights, *cities, admin_area=None, primary=None):
    return {**_region(region_id, *cities, admin_area=admin_area, primary=primary), "highlights": highlights}


class TestHighlightsAsEvidence:
    def test_the_star_wars_regions_dropped_on_prod_now_stay(self):
        death_valley = _described(
            2, "Mesquite Flat Sand Dunes, Artist's Palette, and Desolation Canyon provided the landscape backdrops "
               "for the planet Tatooine.",
            ("Death Valley National Park", "USA"), admin_area="California", primary="Death Valley National Park",
        )
        elstree = _described(
            4, "Elstree Studios in Borehamwood housed the interior sets.",
            ("Borehamwood", "England"), admin_area="Hertfordshire", primary="Borehamwood",
        )
        tunisia = _region(1, ("Matmata", "Tunisia"), ("Nefta", "Tunisia"))
        ra = {"regions": [tunisia, death_valley, elstree]}
        out, dropped = keep_evidenced_screen_regions(ra, "film", _STAR_WARS_RESEARCH)
        assert dropped == 0
        assert [r["region_id"] for r in out["regions"]] == [1, 2, 4]

    def test_a_one_word_place_in_the_highlights_is_not_enough(self):
        # A biography region must not pass because its text names a city of the work.
        hometown = _described(1, "The director grew up here, an hour from Oslo.", ("Sarpsborg", "Norway"))
        out, dropped = keep_evidenced_screen_regions({"regions": [hometown]}, "film", {"filming_locations": ["Oslo, Norway"]})
        assert dropped == 1

    def test_codex_p2_a_hometown_naming_the_story_city_goes(self):
        # Codex P2 on #372: "grew up in Cincinnati before moving to New York, where the film is set".
        hometown = _described(
            1, "The director grew up here before moving to New York City, where the film is set.",
            ("Cincinnati", "United States"),
        )
        new_york = _region(2, ("New York City", "United States"))
        out, dropped = keep_evidenced_screen_regions(
            {"regions": [hometown, new_york]}, "film", {"story_locations": ["New York City, United States"]}
        )
        assert dropped == 1
        assert [r["region_id"] for r in out["regions"]] == [2]

    def test_a_described_place_in_another_country_does_not_count(self):
        hometown = _described(1, "Close to the Desolation Canyon of the film, in spirit.", ("Sarpsborg", "Norway"))
        out, dropped = keep_evidenced_screen_regions(
            {"regions": [hometown]}, "film", {"filming_locations": ["Desolation Canyon, United States"]}
        )
        assert dropped == 1

    def test_highlights_without_an_evidenced_place_do_not_count(self):
        hometown = _described(1, "Kristoffer Borgli's birthplace and early life.", ("Sarpsborg", "Norway"))
        assert not region_has_evidence(hometown, ["Desolation Canyon, United States"])

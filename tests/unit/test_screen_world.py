"""A film or series journey tells the site its world (storyland-ai-private#102).

The site draws a world line ("Westeros is fictional ...") on a screen journey.
It needs two facts that used to stay inside discovery: the world's name and
whether the world is invented. Both ride on the itinerary dict, the same path
that already carries ``screen_claim`` (the ``itinerary`` SSE event).

Rules from the card:
- book journeys carry neither field (absent: not ``false``, not ``""``);
- an undecided answer stays undecided (the flag is absent, never ``false``).
"""

import json

import pytest

from api.streaming import domain_event_to_sse
from core.events import ItineraryReady
from core.extraction import extract_itinerary_from_response, stamp_screen_world
from core.session_state import SessionStateAccessor, SessionStateKeys
from models.screen import ScreenResearch
from models.work import WorkRef

from tests.unit.test_golden_stream import (
    _ENVELOPE,
    _REGIONS,
    _make_executor,
    _state_writing_runner,
)

FILM = {"kind": "film", "title": "Persuasion", "creator": "Carrie Cracknell", "year": 2022}

WORLD_KEYS = ("world_name", "is_fictional_world")

FANTASY_SERIES = {
    "story_locations": [],
    "filming_locations": ["Dubrovnik", "Belfast"],
    "is_fictional_world": True,
    "world_name": "Westeros",
    "time_period": None,
}
REAL_WORLD_FILM = {
    "story_locations": ["Paris"],
    "filming_locations": ["Paris"],
    "is_fictional_world": False,
    "world_name": None,
    "time_period": "1920s",
}
UNDECIDED = {
    "story_locations": [],
    "filming_locations": ["Prague"],
    "is_fictional_world": None,
    "world_name": None,
    "time_period": None,
}


def _itinerary(kind, book_context):
    state = {
        SessionStateKeys.COMPOSER_ENVELOPE: json.loads(json.dumps(_ENVELOPE)),
        SessionStateKeys.WORK_KIND: kind,
        SessionStateKeys.BOOK_CONTEXT: book_context,
    }
    itinerary, _suggestions = extract_itinerary_from_response(
        None, SessionStateAccessor(state)
    )
    return itinerary


def _filmed_envelope():
    """The golden envelope with its stop claimed and evidenced: a film stop
    without both is dropped (ai-private#106). A book journey clears the claim."""
    envelope = json.loads(json.dumps(_ENVELOPE))
    stop = envelope["itinerary"]["cities"][0]["stops"][0]
    stop.update(screen_claim="filmed_here", filming_scene="The opening walk")
    return envelope


class TestTheItineraryCarriesTheWorld:
    def test_a_fantasy_series_says_its_world_is_invented_and_names_it(self):
        itinerary = _itinerary("series", FANTASY_SERIES)
        assert itinerary["is_fictional_world"] is True
        assert itinerary["world_name"] == "Westeros"

    def test_a_real_world_film_says_false_and_names_no_world(self):
        itinerary = _itinerary("film", REAL_WORLD_FILM)
        assert itinerary["is_fictional_world"] is False
        assert "world_name" not in itinerary

    def test_an_undecided_answer_leaves_the_flag_absent_not_false(self):
        itinerary = _itinerary("film", UNDECIDED)
        for key in WORLD_KEYS:
            assert key not in itinerary

    def test_a_film_with_no_research_in_state_carries_neither_field(self):
        itinerary = _itinerary("film", None)
        for key in WORLD_KEYS:
            assert key not in itinerary

    def test_a_book_journey_carries_neither_field_even_with_a_stray_flag(self):
        # A BookContext never has these keys, but a book must not inherit them
        # from anywhere: absent, not false and not "".
        book_context = {"key_locations": ["Bath"], "is_fictional_world": False, "world_name": "Bath"}
        itinerary = _itinerary("book", book_context)
        for key in WORLD_KEYS:
            assert key not in itinerary

    def test_a_flag_that_is_not_a_bool_is_treated_as_undecided(self):
        itinerary = _itinerary("series", {**FANTASY_SERIES, "is_fictional_world": "yes"})
        for key in WORLD_KEYS:
            assert key not in itinerary

    def test_a_blank_world_name_is_absent(self):
        itinerary = _itinerary("series", {**FANTASY_SERIES, "world_name": "   "})
        assert itinerary["is_fictional_world"] is True
        assert "world_name" not in itinerary


class TestStampScreenWorld:
    def test_none_itinerary_passes_through(self):
        assert stamp_screen_world(None, "film", FANTASY_SERIES) is None

    def test_a_book_drops_keys_a_composer_could_have_left(self):
        out = stamp_screen_world({"cities": [], "is_fictional_world": False, "world_name": ""}, "book", None)
        for key in WORLD_KEYS:
            assert key not in out


class TestScreenResearchModel:
    def test_the_flag_defaults_to_undecided_not_false(self):
        assert ScreenResearch().is_fictional_world is None
        assert ScreenResearch().world_name is None

    def test_a_world_name_is_kept_only_for_an_invented_world(self):
        assert ScreenResearch(is_fictional_world=False, world_name="Paris").world_name is None
        assert ScreenResearch(is_fictional_world=None, world_name="Narnia").world_name is None
        assert ScreenResearch(is_fictional_world=True, world_name="  Narnia ").world_name == "Narnia"

    def test_an_invented_world_still_has_no_real_setting(self):
        research = ScreenResearch(is_fictional_world=True, world_name="Westeros", story_locations=["Paris"])
        assert research.story_locations == []


class TestTheSiteReceivesIt:
    def test_the_itinerary_sse_event_carries_both_fields(self):
        itinerary = _itinerary("series", FANTASY_SERIES)
        frame = domain_event_to_sse(ItineraryReady(itinerary=itinerary, suggestions=[], book_recommendation_chip=None))
        assert frame["event"] == "itinerary"
        payload = json.loads(frame["data"])
        assert payload["itinerary"]["is_fictional_world"] is True
        assert payload["itinerary"]["world_name"] == "Westeros"

    @pytest.mark.parametrize(
        "work,expected",
        [
            (None, {}),
            ("film", {"is_fictional_world": True, "world_name": "Westeros"}),
        ],
    )
    async def test_end_to_end_compose_ships_the_world_only_for_a_screen_work(
        self, monkeypatch, work, expected
    ):
        """The real discover → compose path. Discovery writes a fantasy world's
        research into state either way; only the film journey may carry it."""
        executor, ex = _make_executor(monkeypatch)
        monkeypatch.setattr(
            ex,
            "Runner",
            _state_writing_runner(
                lambda: {
                    # ai-private#106: a screen region must touch a filming location
                    SessionStateKeys.REGION_ANALYSIS: {
                        "regions": [{**_REGIONS[0], "cities": [{"name": "Dubrovnik", "country": "Croatia"}]}],
                        "analysis_note": "note",
                    },
                    SessionStateKeys.BOOK_CONTEXT: {**FANTASY_SERIES},
                }
            ),
        )
        kwargs = {"book_title": "Persuasion", "author": "Jane Austen"}
        if work == "film":
            kwargs = {"book_title": "Persuasion", "author": "Carrie Cracknell", "work": WorkRef(**FILM)}
        job_id = None
        async for ev in executor.discover(**kwargs):
            job_id = getattr(ev, "job_id", job_id)
        monkeypatch.setattr(
            ex,
            "Runner",
            _state_writing_runner(lambda: {SessionStateKeys.COMPOSER_ENVELOPE: _filmed_envelope()}),
        )
        itineraries = [
            ev.itinerary
            async for ev in executor.compose(job_id=job_id, region_ids=[1])
            if type(ev).__name__ == "ItineraryReady"
        ]
        assert itineraries
        assert {k: itineraries[0][k] for k in WORLD_KEYS if k in itineraries[0]} == expected

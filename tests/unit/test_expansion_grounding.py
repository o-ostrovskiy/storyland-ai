"""An expansion's new places pass the compose path's grounding check (storyland-ai-private#17).

Offline: the real expansion graph on a scripted model (``FlowDesk``).
"""

import pytest

from core.events import ExpansionReady
from core.extraction import extract_expansion_from_state
from core.session_state import SessionStateAccessor
from core.session_state import SessionStateKeys as Keys
from tests.unit.test_side_flow_cache import FlowDesk, _stop, a_repeat, errors, ready

CLAIM = {"match_type": "literal", "grounding_source": "Chapter 8", "book_hook": "Bloom eats a cheese sandwich here."}


def _desk(monkeypatch, *places):
    desk = FlowDesk(monkeypatch)
    desk.answers["expansion_formatter"]["places"] = list(places)
    return desk


def _claims(place):
    return place["match_type"], place["grounding_source"], place["book_hook"]


async def test_an_unsupported_literal_place_leaves_as_vibe_fresh_and_saved(monkeypatch):
    """The second reader is served from the saved answer, through the same check."""
    desk = _desk(
        monkeypatch,
        _stop("Davy Byrne's", address="21 Duke Street, Dublin", **CLAIM),
        _stop("Invented Lantern Tearoom", address="9 Bay Street, Dublin", **CLAIM),
    )
    (fresh, paid, fresh_state), (hit, calls, hit_state) = await a_repeat(desk, "expand")
    assert paid and calls == []
    for events, state in ((fresh, fresh_state), (hit, hit_state)):
        assert not errors(events)
        known, invented = ready(events, ExpansionReady).places
        assert _claims(known) == ("literal", "Chapter 8", "Bloom eats a cheese sandwich here.")
        assert _claims(invented) == ("vibe", None, None)
        # The saved journey says the same as the event.
        saved = {s["name"]: s for c in state[Keys.FINAL_ITINERARY]["cities"] for s in c["stops"]}
        assert _claims(saved["Invented Lantern Tearoom"]) == ("vibe", None, None)


async def test_what_the_researcher_wrote_without_a_search_supports_nothing(monkeypatch):
    desk = _desk(monkeypatch, _stop("Davy Byrne's", address="21 Duke Street, Dublin", **CLAIM))
    desk.unsearched = {"expansion_researcher"}
    job, _ = await desk.journey()
    events, _ = await desk.expand(job)
    assert _claims(ready(events, ExpansionReady).places[0]) == ("vibe", None, None)


def _state(place, **more):
    return SessionStateAccessor(
        {Keys.LAST_EXPANSION: {"parent_city": "Dublin", "places": [place], "suggestions": []}, **more}
    )


@pytest.mark.parametrize("state, text, searched, expected", [
    # The job's own discovery research supports a name too.
    ({Keys.CITY_DISCOVERY: "Davy Byrne's pub, Dublin"}, "", False, "literal"),
    ({}, "Davy Byrne's is on Duke Street", True, "literal"),
    # A near-me journey has no discovery research. No search either: nothing to stand on.
    ({}, "Davy Byrne's is on Duke Street", False, "vibe"),
    # A search whose text we could not read proves nothing either way.
    ({}, "", True, "literal"),
])
def test_which_text_counts_as_support(state, text, searched, expected):
    out = extract_expansion_from_state(_state(_stop("Davy Byrne's", **CLAIM), **state), text, searched)
    assert out["places"][0]["match_type"] == expected


@pytest.mark.parametrize("match_type", ["thematic", "vibe"])
def test_the_check_never_strengthens_a_claim(match_type):
    place = _stop("Davy Byrne's", match_type=match_type)
    out = extract_expansion_from_state(_state(place), "Davy Byrne's is on Duke Street", True)
    assert out["places"][0]["match_type"] == match_type


def test_a_film_place_that_loses_its_support_loses_set_here_too():
    place = _stop("Invented Lantern Tearoom", screen_claim="set_here", filming_scene="Bond orders tea here.", **CLAIM)
    out = extract_expansion_from_state(_state(place, work_kind="film"), "Davy Byrne's", True)
    assert [(p["screen_claim"], p["match_type"]) for p in out["places"]] == [("filmed_here", "vibe")]

"""Class guard: every demotion path clears the v7 ``book_hook``.

The hook ("Where the king lived") asserts the very claim a demotion rejects, so
a stop that leaves a demotion helper weaker than it came in must not keep it.
Round 3 of ai#326 fixed the book path; round 4 found the screen path
(``_demote``) still kept the hook. This file runs every demotion helper on a
stop that carries a hook, and lists the helpers by name, so a new
``downgrade_*``/``demote_*`` helper fails here until it is added and covered.
"""

import inspect

import pytest

import core.extraction as extraction
import core.guardrails.screen_claims as screen_claims
from core.extraction import downgrade_ungrounded_match_types
from core.guardrails.screen_claims import (
    demote_set_here_described_as_filming,
    demote_set_here_in_filming_only_cities,
    demote_set_here_that_lost_grounding,
    downgrade_unsupported_set_here_claims,
)

HOOK = "Where the king lived"


def _stop(match_type, claim=None, source=None):
    return {
        "name": "Nowhere Palace",
        "type": "landmark",
        "reason": "r",
        "time_of_day": "morning",
        "match_type": match_type,
        "grounding_source": source,
        "screen_claim": claim,
        "book_hook": HOOK,
    }


def _itinerary(stop):
    return {"cities": [{"name": "Paris", "country": "France", "stops": [stop]}]}


def _run_book_path():
    stop = _stop("literal", source="chapter 3")
    downgrade_ungrounded_match_types(_itinerary(stop), "research about somewhere else entirely")
    return stop


def _run_screen_unsupported():
    stop = _stop("vibe", claim="set_here")
    downgrade_unsupported_set_here_claims(_itinerary(stop), "film")
    return stop


def _run_screen_unsupported_expansion():
    stop = _stop("vibe", claim="set_here")
    downgrade_unsupported_set_here_claims({"places": [stop]}, "series", stops_path="expansion")
    return stop


def _run_screen_lost_grounding():
    # The book-path downgrade already weakened it to vibe; this helper finishes the job.
    stop = _stop("vibe", claim="set_here")
    demote_set_here_that_lost_grounding([stop])
    return stop


def _run_screen_filming_only_city():
    stop = _stop("literal", claim="set_here", source="the opening")
    demote_set_here_in_filming_only_cities(
        _itinerary(stop), "film", {"filming_locations": ["Paris, France"], "story_locations": ["Rome"]}
    )
    return stop


def _run_screen_text_describes_filming():
    stop = _stop("literal", claim="set_here", source="the opening")
    stop["reason"] = "It was used as the location for the scene."
    demote_set_here_described_as_filming(_itinerary(stop), "film")
    return stop


DEMOTION_RUNS = {
    "downgrade_ungrounded_match_types": _run_book_path,
    "downgrade_unsupported_set_here_claims": _run_screen_unsupported,
    "downgrade_unsupported_set_here_claims (expansion)": _run_screen_unsupported_expansion,
    "demote_set_here_that_lost_grounding": _run_screen_lost_grounding,
    "demote_set_here_in_filming_only_cities": _run_screen_filming_only_city,
    "demote_set_here_described_as_filming": _run_screen_text_describes_filming,
}


SCREEN_DEMOTIONS = {name for name in DEMOTION_RUNS if name != "downgrade_ungrounded_match_types"}


@pytest.mark.parametrize("name", sorted(DEMOTION_RUNS))
def test_every_demotion_clears_the_book_hook(name):
    stop = DEMOTION_RUNS[name]()
    assert stop["match_type"] == "vibe", f"{name} did not demote the stop, so this test proves nothing"
    if name in SCREEN_DEMOTIONS:
        # The screen stops start as vibe, so match_type alone can't show a demotion ran.
        assert stop["screen_claim"] == "filmed_here", f"{name} did not demote the stop, so this test proves nothing"
    assert stop["book_hook"] is None, f"{name} demoted the stop but kept its hook"


def test_every_demotion_helper_is_covered_here():
    """A new public ``downgrade_*``/``demote_*`` helper must join DEMOTION_RUNS."""
    found = {
        name
        for module in (extraction, screen_claims)
        for name, fn in inspect.getmembers(module, inspect.isfunction)
        if fn.__module__ == module.__name__ and name.startswith(("downgrade_", "demote_"))
    }
    covered = {name.split(" ")[0] for name in DEMOTION_RUNS}
    assert found == covered, f"uncovered demotion helpers: {sorted(found - covered)}"


def test_a_screen_stop_that_keeps_its_claim_keeps_its_hook():
    stop = _stop("literal", claim="set_here", source="the script, scene 12")
    downgrade_unsupported_set_here_claims(_itinerary(stop), "film")
    assert stop["screen_claim"] == "set_here"
    assert stop["book_hook"] == HOOK

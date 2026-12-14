"""ai-private#143: a film's "story happens here" stop must not say it was filmed there.

Staging, 2026-12-14: The Great Gatsby (2013), shot in Sydney, had a set_here stop
at Sands Point Preserve saying "The film used these spaces to show the lifestyle
of the old-money characters". The place is a true story place (a model for East
Egg); only the sentence is false. The text check sends it to the text-only
rewrite, which keeps the stop.
"""

import copy

import pytest

from core.journey_rewrite import build_prompt, text_problem

SANDS_POINT = {
    "name": "Sands Point Preserve",
    "address": "127 Middle Neck Road, Sands Point, USA",
    "screen_claim": "set_here",
    "match_type": "historical",
    "filming_scene": None,
    "grounding_source": "F. Scott Fitzgerald's inspiration for the East Egg estates",
    "book_hook": "The location used for the Buchanan estate.",
    "reason": "The grounds and architecture here provided the setting for the Buchanan home. "
              "The film used these spaces to show the lifestyle of the old-money characters.",
}


def _journey(stop):
    return {
        "headline": "Walk with Nick Carraway from Manhattan to East Egg",
        "summary_text": "Nick Carraway moves to New York. He visits Daisy and Tom Buchanan in East Egg.",
        "cities": [{"name": "Sands Point", "country": "USA", "days_suggested": 1,
                    "overview": "Daisy and Tom Buchanan live on this shore in the novel.", "stops": [stop]}],
    }


def test_the_sands_point_sentence_is_a_problem():
    problem = text_problem(_journey(copy.deepcopy(SANDS_POINT)), "", "The Great Gatsby")
    assert problem is not None and problem.startswith("filming claim:")
    assert "Sands Point Preserve" in problem


@pytest.mark.parametrize("sentence", [
    "The film used these spaces for the party scenes.",
    "This mansion was filmed for the opening.",
    "The production showed the estate from the water.",
    "It was used as the location for Daisy's house.",
    "The house stood in for the Buchanan home.",
])
def test_filming_wording_on_a_story_only_stop(sentence):
    stop = {**SANDS_POINT, "book_hook": "", "reason": sentence}
    assert text_problem(_journey(stop), "", "The Great Gatsby").startswith("filming claim:")


@pytest.mark.parametrize("stop", [
    # the story itself: Gatsby is shot in the novel, not "filmed"
    {**SANDS_POINT, "book_hook": "", "reason": "Gatsby was shot in his pool after Myrtle's death in the Valley of Ashes."},
    # both set and filmed: saying so is true
    {**SANDS_POINT, "filming_scene": "Daisy's dock scenes", "book_hook": "", "reason": "The film used this dock for Daisy's light."},
    # a filmed_here stop says it was filmed, as it should
    {**SANDS_POINT, "screen_claim": "filmed_here", "filming_scene": "Gatsby's mansion",
     "book_hook": "", "reason": "The film used this college for Gatsby's mansion."},
    # a book stop has no screen claim
    {**{k: v for k, v in SANDS_POINT.items() if k != "screen_claim"}, "book_hook": "",
     "reason": "The movie shows the estate, and the novel's East Egg is modeled on this shore."},
])
def test_no_problem_where_the_claim_is_true_or_not_a_screen_claim(stop):
    problem = text_problem(_journey(stop), "", "The Great Gatsby")
    assert problem is None or not problem.startswith("filming claim:")


def test_the_rewrite_prompt_says_not_to_keep_the_false_filming_fact():
    prompt = build_prompt(_journey(copy.deepcopy(SANDS_POINT)), "The Great Gatsby", "Baz Luhrmann", "film", None)
    assert 'never say the film used, shot, filmed or showed it, even if the old text did' in prompt

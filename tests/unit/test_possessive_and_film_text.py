"""QA 2026-12-09 on a fresh "Notting Hill" film journey (items 48 and 51).

48: "William Thackers home", "Tonys restaurant". Langfuse trace 93613ee6 shows
the trip_composer wrote these itself; the research it read had no possessive
at all. The shared clarity block now asks for the apostrophe, and
core/reading_highlights.py repairs a possessive of a name the journey knows.

51: "This itinerary follows…", "For the moderate budget traveller". Films ran
v8's composer text through the screen overlay; screen_v3 stops replacing it
(test_screen_prompts.py pins the composer text).
"""

from agents.prompts import JOURNEY_CLARITY_BLOCK
from agents.work_prompts import SCREEN_PROMPT_VERSION, for_kind
from core.reading_highlights import (
    apply_reading_highlights,
    restore_itinerary_possessives,
    restore_possessive_apostrophes,
)


def _qa_journey() -> dict:
    return {
        "headline": "Follow William Thacker and Anna Scott through Notting Hill.",
        "summary_text": "William Thacker runs a travel bookshop. William's friend Tony opens a restaurant.",
        "cities": [
            {
                "overview": "Notting Hill is where William Thacker lives.",
                "stops": [
                    {
                        "reason": "The door of William Thackers home is famous.",
                        "book_hook": "William Thackers home with the blue door.",
                        "filming_scene": "The entrance to William Thackers apartment throughout the film.",
                        "notes": "Tonys restaurant was filmed nearby.",
                    }
                ],
            }
        ],
    }


def test_the_qa_journey_gets_its_apostrophes_back():
    out = restore_itinerary_possessives(_qa_journey(), ["Notting Hill", "Roger Michell"])
    stop = out["cities"][0]["stops"][0]
    assert stop["book_hook"] == "William Thacker's home with the blue door."
    assert stop["filming_scene"] == "The entrance to William Thacker's apartment throughout the film."
    assert stop["reason"] == "The door of William Thacker's home is famous."
    assert stop["notes"] == "Tony's restaurant was filmed nearby."


def test_runs_inside_apply_reading_highlights():
    out = apply_reading_highlights(_qa_journey(), ["Notting Hill"])
    assert "Thackers" not in str(out) and "Tonys" not in str(out)


def test_real_names_ending_in_s_and_plurals_are_left_alone():
    # "Dicken" is never a known bare name: no journey writes it without the s.
    known = {"William", "Thacker", "Tony", "Buchanan"}
    evidence = "William Thacker. Tony. Tom Buchanan."
    for text in (
        "Dickens house on Doughty Street.",  # a real name ending in s
        "Tennessee Williams house in Key West.",  # "William" is known, "Tennessee William" is not
        "The Buchanans house in East Egg.",  # a family plural after "the"
        "the Tonys ceremony",  # after "the", and "ceremony" is not on the noun list
        "Spikes are everywhere.",  # the next word is not a possessed noun
        "William Thacker's home",  # already right
    ):
        assert restore_possessive_apostrophes(text, known, evidence) == text, text


def test_an_unknown_name_is_not_guessed():
    # "Hugh" never appears without the s, so "Hughs house" is not changed.
    assert restore_possessive_apostrophes("Hughs house", {"Tony"}, "Tony") == "Hughs house"


def test_non_strings_pass_through():
    assert restore_possessive_apostrophes(None, {"Tony"}) is None
    assert restore_itinerary_possessives(None) is None


def test_the_block_asks_for_apostrophes_and_the_word_journey():
    assert "a possessive keeps its apostrophe" in JOURNEY_CLARITY_BLOCK
    assert '"William Thacker\'s house"' in JOURNEY_CLARITY_BLOCK
    assert 'Call the trip a "journey", never an "itinerary"' in JOURNEY_CLARITY_BLOCK


def test_films_get_the_current_composer_rules():
    assert SCREEN_PROMPT_VERSION in ("screen_v3", "screen_v4", "screen_v5", "screen_v6", "screen_v7")
    for kind in ("film", "series"):
        composer = for_kind(kind).trip_composer
        assert "use defaults: moderate budget" not in composer
        assert "Explicitly mention one preference" not in composer
        assert "Never mark bold yourself" in composer
        assert 'never an "itinerary"' in composer
        assert "Step 6: Film or series journey" in composer


def test_step6_carries_the_qa_49_and_52_lines_for_films():
    # QA 49: a scene's location is filmed_here; QA 52: days follow the stops.
    for kind in ("film", "series"):
        composer = for_kind(kind).trip_composer
        assert '"provided the location for…"' in composer
        assert '"set_here" is only for a place where the story itself happens' in composer
        assert 'a "full_day" stop is a day of its own' in composer
        # screen_v2's Step 6 lines survive the re-pin.
        assert "Never leave screen_claim empty" in composer
        assert "setting-only city" in composer

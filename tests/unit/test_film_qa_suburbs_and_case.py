"""QA 2026-12-10, The Great Gatsby (2013).

79: Sydney's suburbs (Manly, Bronte, Rozelle, Parramatta) each got their own
city and day, one stop a day. The composer was told to "Include ALL cities
from the selected regions", and the region lists the suburbs as cities.
80: the text wrote "long island" in lowercase.
"""

from types import SimpleNamespace

from core.extraction import extract_itinerary_from_response
from core.prompts import build_composition_prompt
from core.reading_highlights import restore_itinerary_place_case, restore_place_case

CONTEXT = {"story_locations": ["Long Island, New York, United States", "New York City, New York"]}


def _journey(text):
    return {
        "headline": "Follow Gatsby",
        "summary_text": f"From Sydney to the green light of {text}.",
        "cities": [
            {
                "name": "Parramatta",
                "country": "Australia",
                "days_suggested": 1,
                "overview": f"Here the film built its {text} mansions.",
                "stops": [
                    {
                        "name": "The King's School",
                        "type": "landmark",
                        "reason": f"It stood in for a {text} estate.",
                        "time_of_day": "morning",
                    }
                ],
            }
        ],
    }


def test_lowercase_long_island_gets_its_case_back():
    it = restore_itinerary_place_case(_journey("long island"), CONTEXT)
    assert it["summary_text"] == "From Sydney to the green light of Long Island."
    assert it["cities"][0]["overview"] == "Here the film built its Long Island mansions."
    assert it["cities"][0]["stops"][0]["reason"] == "It stood in for a Long Island estate."


def test_mixed_case_is_left_as_written_and_one_word_names_are_never_touched():
    assert restore_place_case("the LONG island shore", ["Long Island"]) == "the LONG island shore"
    # "Nice" or "Bath" are ordinary words too: only multi-word names are restored.
    it = restore_itinerary_place_case(
        {"summary_text": "a nice bath in the long island sound", "cities": [{"name": "Nice", "stops": []}]},
        {"story_locations": ["Bath", "Long Island"]},
    )
    assert it["summary_text"] == "a nice bath in the Long Island sound"


def test_odd_shapes_never_raise():
    for holder in (None, {}, {"cities": ["x", {"stops": ["y"]}]}):
        assert restore_itinerary_place_case(holder, CONTEXT) is holder
    assert restore_place_case(None, ["Long Island"]) is None


def test_the_real_extraction_path_restores_the_case():
    accessor = SimpleNamespace(
        grounding_research_text="",
        all_discovery_unverified=False,
        work_kind="book",
        composer_envelope={"itinerary": _journey("long island"), "suggestions": []},
        final_itinerary=None,
        last_expansion=None,
        book_context=CONTEXT,
    )
    itinerary, _ = extract_itinerary_from_response(None, accessor)
    assert "Long Island" in itinerary["summary_text"]


def test_the_composer_is_told_suburbs_are_part_of_their_city():
    prompt = build_composition_prompt("The Great Gatsby", "Baz Luhrmann", [{"region_id": 1}])
    assert "Include ALL cities from the selected regions" in prompt
    assert "is not a city of its own: put its stops under that bigger city" in prompt
    assert "several stops a day" in prompt

"""services#378 (2026-12-10): a book stop is never only its town's name,
unless the book names that town ("Aracataca", "Ithaca" stay)."""

from types import SimpleNamespace

from core.extraction import extract_itinerary_from_response
from core.guardrails.journey_text import drop_town_only_book_stops
from core.prompts import build_composition_prompt


def _stop(name):
    return {"name": name, "type": "landmark", "reason": "r", "time_of_day": "morning", "match_type": "vibe"}


def _city(name, *stops):
    return {"name": name, "country": "UK", "days_suggested": 1, "overview": "o", "stops": list(stops)}


def _names(it):
    return [(c["name"], [s["name"] for s in c["stops"]]) for c in it["cities"]]


def test_bakewell_and_matlock_are_not_stops():
    it = {"cities": [
        _city("Bakewell", _stop("Chatsworth House"), _stop("Bakewell")),
        _city("Matlock", _stop("Matlock")),
        _city("Leeds", _stop("Harewood House")),
    ]}
    drop_town_only_book_stops(it, {"landmarks": [{"name": "Chatsworth House", "landmark_type": "model"}]})
    assert _names(it) == [("Bakewell", ["Chatsworth House"]), ("Leeds", ["Harewood House"])]


def test_a_town_the_book_names_stays():
    research = {"landmarks": [
        {"name": "Aracataca", "landmark_type": "model"},
        {"name": "Ithaca", "landmark_type": "in_book"},
    ]}
    it = {"cities": [_city("Aracataca", _stop("Aracataca")), _city("Ithaca, Greece", _stop("Ithaca")), _city("Pylos", _stop("Pylos"))]}
    drop_town_only_book_stops(it, research)
    assert _names(it) == [("Aracataca", ["Aracataca"]), ("Ithaca, Greece", ["Ithaca"])]


def test_a_named_spot_in_the_town_stays_and_odd_shapes_never_raise():
    it = {"cities": [_city("Bakewell", _stop("Bakewell Old Bridge"), _stop("Bakewell, Derbyshire"))]}
    drop_town_only_book_stops(it, None)
    assert _names(it) == [("Bakewell", ["Bakewell Old Bridge"])]
    for holder in (None, {}, {"cities": ["x", {"name": None, "stops": ["y"]}]}):
        assert drop_town_only_book_stops(holder, None) is holder


def _accessor(work_kind, itinerary, landmarks=None):
    return SimpleNamespace(
        grounding_research_text="", all_discovery_unverified=False, work_kind=work_kind,
        composer_envelope={"itinerary": itinerary, "suggestions": []}, final_itinerary=None,
        last_expansion=None, book_context=None, landmark_discovery=landmarks, unverified_discovery=(),
    )


def test_the_real_path_drops_it_for_a_book_and_not_for_an_outing():
    def journey():
        return {"summary_text": "s", "cities": [_city("Bakewell", _stop("Chatsworth House"), _stop("Bakewell"))]}

    itinerary, _ = extract_itinerary_from_response(None, _accessor("book", journey()))
    assert _names(itinerary) == [("Bakewell", ["Chatsworth House"])]
    outing, _ = extract_itinerary_from_response(None, _accessor("book", journey()), flow="local_atmosphere")
    assert _names(outing) == [("Bakewell", ["Chatsworth House", "Bakewell"])]


def test_the_composer_is_asked_for_a_spot_not_a_town():
    prompt = build_composition_prompt("Pride and Prejudice", "Jane Austen", [{"region_id": 1}], landmark_discovery={"landmarks": [{"name": "x"}]})
    assert "never the town itself" in prompt

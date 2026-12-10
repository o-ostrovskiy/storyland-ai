"""QA 2026-12-10: a dropped town leaves the summary (97); one building is one stop (99)."""

from types import SimpleNamespace

from core.extraction import extract_itinerary_from_response
from core.guardrails.journey_text import drop_removed_city_mentions, merge_same_address_stops


def test_goulburn_leaves_the_summary_and_headline():
    it = {
        "headline": "Follow the filming locations across Sydney and Goulburn.",
        "summary_text": "Follow the filming locations of the 2013 adaptation across Sydney and Goulburn. "
        "Goulburn's streets stood in for the valley. The harbour opens the film.",
    }
    drop_removed_city_mentions(it, ["Goulburn"])
    assert it["headline"] == "Follow the filming locations across Sydney."
    assert it["summary_text"] == (
        "Follow the filming locations of the 2013 adaptation across Sydney. The harbour opens the film."
    )


def test_a_list_and_a_leading_name_and_the_only_sentence():
    it = {"summary_text": "From Goulburn and Sydney to Manly.", "headline": "Goulburn by night."}
    drop_removed_city_mentions(it, ["Goulburn"])
    assert it["summary_text"] == "From Sydney to Manly."
    # The only sentence is never emptied.
    assert it["headline"] == "Goulburn by night."


def test_no_removed_names_or_odd_shapes():
    it = {"summary_text": "Sydney and Goulburn."}
    assert drop_removed_city_mentions(it, []) is it and it["summary_text"] == "Sydney and Goulburn."
    for holder in (None, {}, {"summary_text": None}):
        assert drop_removed_city_mentions(holder, ["Goulburn"]) is holder


def _stop(name, address, match_type="literal"):
    return {"name": name, "address": address, "match_type": match_type, "type": "landmark", "reason": "r", "time_of_day": "morning"}


def test_the_bad_apartment_and_the_museum_are_one_stop():
    it = {"cities": [{"name": "Moscow", "stops": [
        _stop("The Bad Apartment", "10 Bolshaya Sadovaya Street, Apt. 50, Moscow", "literal"),
        _stop("Patriarch's Ponds", "Patriarch's Ponds, Moscow"),
        _stop("Mikhail Bulgakov Museum", "10 Bolshaya Sadovaya Street, Moscow", "historical"),
    ]}]}
    merge_same_address_stops(it)
    assert [s["name"] for s in it["cities"][0]["stops"]] == [
        "The Bad Apartment (Mikhail Bulgakov Museum)",
        "Patriarch's Ponds",
    ]


def test_the_stronger_stop_wins_and_a_square_is_not_a_building():
    it = {"cities": [{"name": "Moscow", "stops": [
        _stop("Museum", "10 Bolshaya Sadovaya Street, Moscow", "vibe"),
        _stop("The Bad Apartment", "10 Bolshaya Sadovaya Street, Apt 50, Moscow", "literal"),
        _stop("Lenin's Mausoleum", "Red Square, Moscow"),
        _stop("St Basil's Cathedral", "Red Square, Moscow"),
    ]}]}
    merge_same_address_stops(it)
    names = [s["name"] for s in it["cities"][0]["stops"]]
    # The literal stop is the stronger one and keeps its name first.
    assert names[0] == "The Bad Apartment (Museum)"
    assert len(names) == 3
    assert "Lenin's Mausoleum" in names and "St Basil's Cathedral" in names


def test_odd_shapes_never_raise():
    for holder in (None, {}, {"cities": ["x", {"stops": ["y", {"address": None}]}]}):
        assert merge_same_address_stops(holder) is holder


def test_the_real_path_drops_goulburn_from_the_summary():
    it = {
        "summary_text": "Follow the filming locations across Sydney and Goulburn.",
        "cities": [
            {"name": "Sydney", "country": "Australia", "days_suggested": 1, "overview": "o", "stops": [
                {"name": "Centennial Park", "type": "landmark", "reason": "r", "time_of_day": "morning",
                 "screen_claim": "filmed_here", "match_type": "vibe", "filming_scene": "Nick's bungalow"},
            ]},
            {"name": "Goulburn", "country": "Australia", "days_suggested": 1, "overview": "o", "stops": [
                {"name": "Goulburn", "type": "landmark", "reason": "r", "time_of_day": "full_day",
                 "screen_claim": "filmed_here", "match_type": "vibe", "filming_scene": "Exterior shots"},
            ]},
        ],
    }
    accessor = SimpleNamespace(
        grounding_research_text="", all_discovery_unverified=False, work_kind="film",
        composer_envelope={"itinerary": it, "suggestions": []}, final_itinerary=None,
        last_expansion=None, book_context=None,
    )
    itinerary, _ = extract_itinerary_from_response(None, accessor)
    assert [c["name"] for c in itinerary["cities"]] == ["Sydney"]
    assert itinerary["summary_text"] == "Follow the filming locations across Sydney."

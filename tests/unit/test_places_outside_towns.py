"""A film's mountains and lakes are stops, not towns (storyland-ai-private#193).

Brokeback Mountain, live eval of 2026-12-28: the seven filming places of Kananaskis Country stand outside any
town. The composer gave each one a heading of its own name, the "only a town" check removed all seven, and the
reader of that region got an error.
"""

import pytest

from core.extraction import drop_off_trip_expansion_places, extract_itinerary_from_response
from core.session_state import SessionStateAccessor, SessionStateKeys as Keys
from tests.unit.test_side_flow_cache import _stop

SPOTS = {
    "Upper Kananaskis Lake": "Kananaskis Improvement District", "Elbow Falls": "Highway 66", "Goat Creek": "Spray Lakes Road",
    "Canyon Creek": "Canyon Creek Road", "Moose Mountain": "Moose Mountain Road", "Mount Lougheed": "Bow Valley Wildland Provincial Park",
    "Fortress Mountain": "Kananaskis Trail",
}
REGION = {"region_id": 2, "region_name": "Kananaskis Country, Canada", "highlights": "Scenes in the mountains were filmed across Kananaskis Country.",
          "cities": [{"name": n, "country": "Canada"} for n in SPOTS]}


def _mark(name, region, label="filmed", city=None):
    return {"name": name, "city": city, "region": region, "connection": "A scene was shot here.", "landmark_type": label}


KANANASKIS = [_mark(n, f"{road}, Kananaskis Country") for n, road in SPOTS.items()]


def _result(headings, marks, region=REGION, unverified=(), kind="film", cities=(), sceneless=(), chips=()):
    """``headings``: (heading, its stops' names)."""
    state = SessionStateAccessor({
        Keys.WORK_KIND: kind, Keys.BOOK_CONTEXT: {"story_locations": [], "filming_locations": ["Canada"], "is_fictional_world": False},
        Keys.LANDMARK_DISCOVERY: {"landmarks": marks}, Keys.CITY_DISCOVERY: {"cities": [{"name": c, "country": "Canada", "relevance": "r"} for c in cities]},
        Keys.UNVERIFIED_DISCOVERY: list(unverified), Keys.SELECTED_REGIONS: [region], Keys.COMPOSER_ENVELOPE: {"itinerary": {
            "cities": [{"name": h, "country": "Canada", "days_suggested": 1, "overview": f"About {h}.", "stops": [
                _stop(s, screen_claim="filmed_here", match_type="vibe", filming_scene=None if s in sceneless else "A scene.",
                      time_of_day=("morning", "afternoon", "evening")[i % 3]) for s in stops]} for i, (h, stops) in enumerate(headings)],
            "summary_text": "Jack and Ennis fish below Moose Mountain.", "headline": "Two men in the mountains"},
            "suggestions": [{"id": c, "label": f"Eat near {c}", "action_prompt": f"Find restaurants near {c}"} for c in chips]}})
    return extract_itinerary_from_response(None, state)


def _journey(*args, **more):
    return _result(*args, **more)[0]


def _shape(itinerary):
    return [(c["name"], [s["name"] for s in c["stops"]]) for c in itinerary["cities"]]


def test_the_seven_places_of_kananaskis_are_one_day_out():
    itinerary = _journey([(n, [n]) for n in SPOTS], KANANASKIS)
    assert _shape(itinerary) == [("Kananaskis Country", list(SPOTS))]
    (city,) = itinerary["cities"]
    assert city["country"] == "Canada" and city["days_suggested"] <= 3, "seven stops, not seven days"
    assert city["overview"] == REGION["highlights"]
    assert "Moose Mountain" in itinerary["summary_text"], "no heading was lost, so its name stays in the text"


def test_a_town_in_the_same_journey_stays_as_it_is():
    headings = [("Calgary", ["King Edward Hotel"]), ("Elbow Falls", ["Elbow Falls"]), ("Goat Creek", ["Goat Creek"])]
    itinerary = _journey(headings, [*KANANASKIS, _mark("King Edward Hotel", None, city="Calgary")])
    assert _shape(itinerary) == [("Calgary", ["King Edward Hotel"]), ("Kananaskis Country", ["Elbow Falls", "Goat Creek"])]


@pytest.mark.parametrize("name, region", [("Grand Teton National Park", "Moose, Wyoming"), ("Elbow Falls", "Highway 66, Kananaskis Country")])
def test_a_single_place_keeps_its_own_heading(name, region):
    assert _shape(_journey([(name, [name])], [_mark(name, region)])) == [(name, [name])]


@pytest.mark.parametrize("name", ["Mt. Fuji", "Loch Ness", "Moose Mountain"])
def test_a_place_with_a_neighbor_under_its_heading_stays(name):
    headings = [(name, [name, "Old Trailhead"])]
    assert _shape(_journey(headings, [_mark(name, "Somewhere")])) == [(name, [name, "Old Trailhead"])]


def test_places_join_the_section_that_the_region_already_has():
    headings = [("Elbow Falls", ["Elbow Falls"]), ("Kananaskis Country", ["Old Trailhead"]), ("Goat Creek", ["Goat Creek"])]
    itinerary = _journey(headings, KANANASKIS)
    assert _shape(itinerary) == [("Kananaskis Country", ["Old Trailhead", "Elbow Falls", "Goat Creek"])]
    assert itinerary["cities"][0]["overview"] == "About Kananaskis Country."


def test_a_region_without_a_text_does_not_borrow_one():
    itinerary = _journey([(n, [n]) for n in list(SPOTS)[:2]], KANANASKIS, {**REGION, "highlights": ""})
    assert itinerary["cities"][0]["overview"] == ""


def test_a_place_that_went_leaves_no_trace_and_no_chip_names_a_heading_that_is_gone():
    """Goat Creek has no scene, so the scene check removes it before the places are put together."""
    headings = [("Calgary", ["King Edward Hotel"]), *((n, [n]) for n in ("Elbow Falls", "Moose Mountain", "Goat Creek"))]
    itinerary, chips = _result(headings, [*KANANASKIS, _mark("King Edward Hotel", None, city="Calgary")],
                               sceneless=("Goat Creek",), chips=("Calgary", "Elbow Falls", "Goat Creek"))
    assert _shape(itinerary) == [("Calgary", ["King Edward Hotel"]), ("Kananaskis Country", ["Elbow Falls", "Moose Mountain"])]
    assert [c["label"] for c in chips] == ["Eat near Calgary"]
    assert "Moose Mountain" in itinerary["summary_text"]


@pytest.mark.parametrize("name", ["Wyoming High Country, USA", "Wyoming, USA"])
def test_places_of_a_wide_area_are_not_put_together(name):
    """Two ranges in one state are hours apart: only the region that the reader chose is a heading."""
    marks = [_mark("Wind River Range", "Shoshone National Forest, Wyoming"), _mark("Grand Teton National Park", "Moose, Wyoming")]
    region = {**REGION, "region_name": name, "admin_area": "Wyoming"}
    itinerary = _journey([(m["name"], [m["name"]]) for m in marks], marks, region)
    assert _shape(itinerary) == [(m["name"], [m["name"]]) for m in marks]


@pytest.mark.parametrize("name, marks, more", [
    ("Goulburn", [], {}),  # QA 2026-12-10: a whole town with no named spot
    ("Goulburn", [_mark("Goulburn", "New South Wales")], {}),
    ("Great Neck", [_mark("Great Neck", "North Shore, Long Island", "set")], {}),  # a village with no city in the research
    ("Sands Point", [_mark("Sands Point", "Port Washington, Long Island", "set")], {}),
    ("Salt Lake City", [_mark("Salt Lake City", "Utah")], {}),
    ("Lake Placid", [_mark("Lake Placid", "Adirondacks")], {"cities": ["Lake Placid"]}),  # the city list knows it is a town
    ("Elbow Falls", [_mark("Elbow Falls", "Highway 66", city="Bragg Creek")], {}),  # it has a town
    ("Elbow Falls", KANANASKIS, {"unverified": (Keys.LANDMARK_DISCOVERY,)}),  # nobody searched
    ("Moose Mountain", [_mark("Elbow Falls", "Highway 66, Kananaskis Country")], {}),  # another place
])
def test_a_town_is_still_no_stop(name, marks, more):
    headings = [("Sydney", ["Centennial Park"]), (name, [name])]
    assert _shape(_journey(headings, marks, **more)) == [("Sydney", ["Centennial Park"])]


def test_a_place_added_near_a_grouped_stop_is_on_the_trip():
    """The research knows Elbow Falls as a city, and its heading is gone: a cafe there was dropped as off the route."""
    known = [{"name": n, "country": "Canada"} for n in (*SPOTS, "Riverton")]
    cities = _journey([(n, [n]) for n in ("Elbow Falls", "Goat Creek")], KANANASKIS)["cities"]
    places = [{"name": "Trailhead Cafe", "address": "Trailhead Cafe, Elbow Falls, Alberta, Canada"},
              {"name": "Diner", "address": "1 Main St, Riverton, Canada"}]
    kept, dropped = drop_off_trip_expansion_places(cities, 0, places, known)
    assert ([p["name"] for p in kept], [p["name"] for p in dropped]) == (["Trailhead Cafe"], ["Diner"])
    # Asked for near Calgary, the same cafe does not end up under Calgary.
    calgary = {"name": "Calgary", "country": "Canada", "stops": [{"name": "King Edward Hotel"}]}
    kept, dropped = drop_off_trip_expansion_places([calgary, *cities], 0, places, known)
    assert (kept, len(dropped)) == ([], 2)


def test_a_book_is_not_touched():
    itinerary = _journey([("Elbow Falls", ["Elbow Falls"]), ("Goat Creek", ["Goat Creek"])], [{**m, "landmark_type": "in_book"} for m in KANANASKIS], kind="book")
    assert "Kananaskis Country" not in [c["name"] for c in itinerary["cities"]]

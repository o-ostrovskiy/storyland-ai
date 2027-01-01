"""A place outside any town keeps its place on the route, by one fixed rule (storyland-ai-private#45).

The journey is Wild (Cheryl Strayed): a trail, not a city.
"""

import copy

import pytest

from core.events import ItineraryReady
from core.route_backfill import backfill_book_places, with_gateway_towns
from tests.unit.test_side_flow_cache import FlowDesk, _envelope, errors, job_of, ready

MEADOWS = {"name": "Kennedy Meadows", "region": "Sierra Nevada, California", "landmark_type": "in_book",
           "connection": "Cheryl resupplies here and drops half of her pack."}
SIERRA = {"region_id": 1, "region_name": "Sierra Nevada, California", "admin_area": "California",
          "primary_locality": "Lone Pine", "cities": [{"name": "Tehachapi", "country": "USA"}, {"name": "Lone Pine", "country": "USA"}]}
OREGON = {"region_id": 2, "region_name": "Southern Oregon", "admin_area": "Oregon", "primary_locality": "Ashland",
          "cities": [{"name": "Ashland", "country": "USA"}]}


def _route(*towns):
    return {"cities": [
        {"name": t, "country": "USA", "days_suggested": 1, "stops": [{"name": f"{t} Diner"}]} for t in towns
    ]}


def _filled(route, *landmarks, regions=(SIERRA, OREGON), selected=(SIERRA,)):
    out, _ = backfill_book_places(route, {"landmarks": list(landmarks)}, regions=list(regions), selected_regions=list(selected))
    return {c["name"]: [s["name"] for s in c["stops"][1:]] for c in out["cities"]}


def test_it_goes_to_the_principal_town_of_its_region_every_time():
    for _ in range(3):
        assert _filled(_route("Tehachapi", "Lone Pine"), MEADOWS) == {"Tehachapi": [], "Lone Pine": ["Kennedy Meadows"]}


def test_a_town_that_its_own_address_names_comes_first():
    near = {**MEADOWS, "address": "Trailhead east of Tehachapi"}
    assert _filled(_route("Lone Pine", "Tehachapi"), near) == {"Lone Pine": [], "Tehachapi": ["Kennedy Meadows"]}


def test_without_its_principal_town_the_first_town_of_the_region_takes_it():
    assert _filled(_route("Tehachapi"), MEADOWS) == {"Tehachapi": ["Kennedy Meadows"]}
    assert _filled(_route("Ridgecrest"), MEADOWS) == {"Ridgecrest": ["Kennedy Meadows"]}, "a gateway the composer named"


def test_the_stop_never_says_that_it_is_in_that_town():
    route = _route("Lone Pine")
    _filled(route, MEADOWS)
    stop = route["cities"][0]["stops"][-1]
    assert stop["address"] == "Kennedy Meadows, Sierra Nevada, California"
    assert "Lone Pine" not in str(stop)


@pytest.mark.parametrize("landmark, regions, selected", [
    (MEADOWS, (SIERRA, OREGON), (OREGON,)),  # the reader chose the other region
    ({**MEADOWS, "region": "Mojave Desert"}, (SIERRA, OREGON), (SIERRA,)),  # nothing ties it to a region
    # Two regions of California fit equally well: no guess.
    ({**MEADOWS, "region": "California"}, (SIERRA, {**OREGON, "region_name": "Bay Area, California"}), (SIERRA,)),
    ({**MEADOWS, "landmark_type": "scenic_stop"}, (SIERRA,), (SIERRA,)),  # only the book's own places come back
    (MEADOWS, (), ()),  # no regions known: as before
])
def test_otherwise_it_is_left_out_as_before(landmark, regions, selected):
    route = _route("Ashland")
    before = copy.deepcopy(route)
    _filled(route, landmark, regions=regions, selected=selected)
    assert route == before


def test_a_landmark_with_a_city_is_placed_as_before():
    diner = {"name": "Whitney Portal", "city": "Lone Pine", "address": "Whitney Portal Rd", "landmark_type": "in_book",
             "connection": "She looks up."}
    with_regions, without = _route("Tehachapi", "Lone Pine"), _route("Tehachapi", "Lone Pine")
    _filled(with_regions, diner)
    backfill_book_places(without, {"landmarks": [diner]})
    assert with_regions == without


async def test_a_composed_trail_journey_keeps_the_place_fresh_and_saved(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["landmark_formatter"] = {"landmarks": [MEADOWS]}
    desk.answers["city_formatter"] = {"cities": [{"name": "Lone Pine", "country": "USA", "relevance": "Near the trail."}]}
    desk.answers["region_analyzer"] = {"analysis_note": "", "regions": [{
        **SIERRA, "cities": [{"name": "Lone Pine", "country": "USA"}], "country_code": "US", "estimated_days": 1,
        "travel_note": "By car.", "highlights": "The trail."}]}
    desk.answers["trip_composer"] = _envelope("Lone Pine", "Sierra Diner")
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Wild", "Cheryl Strayed")
        events, _calls = await desk.run("compose", job_of(events), [1])
        assert not errors(events)
        (town,) = ready(events, ItineraryReady).itinerary["cities"]
        assert [s["name"] for s in town["stops"]] == ["Sierra Diner", "Kennedy Meadows"]


# --- what the composer is sent (prompt v20) ----------------------------------------------------


def test_the_composer_gets_the_same_town_as_the_backfill():
    diner = {"name": "Whitney Portal", "city": "Lone Pine", "landmark_type": "in_book", "connection": "She looks up."}
    elsewhere = {**MEADOWS, "name": "Crater Lake", "region": "Southern Oregon"}
    found = {"landmarks": [MEADOWS, diner, elsewhere]}
    before = copy.deepcopy(found)
    for _ in range(3):
        out = with_gateway_towns(found, [SIERRA, OREGON], [SIERRA])
        # A place in a town, and one of a region that was not chosen, are sent as they are.
        assert out["landmarks"] == [{**MEADOWS, "gateway_town": "Lone Pine"}, diner, elsewhere]
    assert found == before
    assert _filled(_route("Tehachapi", "Lone Pine"), MEADOWS)["Lone Pine"] == ["Kennedy Meadows"]


@pytest.mark.parametrize("found", [
    {"landmarks": [{"name": "Whitney Portal", "city": "Lone Pine"}]}, {"landmarks": []}, {}, None, "text",
    {"landmarks": [{**MEADOWS, "region": "Mojave Desert"}, "not a landmark"]},
])
def test_with_nothing_to_place_the_same_payload_is_sent(found):
    assert with_gateway_towns(found, [SIERRA, OREGON], [SIERRA]) is found


@pytest.mark.parametrize("kind", ["book", "film"])
async def test_the_composers_message_names_the_town_for_a_book(monkeypatch, kind):
    from models.work import WorkRef

    sent = []
    import core.flows.composition as composition_flow

    real = composition_flow.build_composition_prompt
    monkeypatch.setattr("core.flows.composition.build_composition_prompt", lambda *a, **k: sent.append(real(*a, **k)) or sent[-1])
    desk = FlowDesk(monkeypatch)
    desk.answers["landmark_formatter"] = {"landmarks": [MEADOWS]}
    desk.answers["city_formatter"] = {"cities": [{"name": "Lone Pine", "country": "USA", "relevance": "Near the trail."}]}
    desk.answers["region_analyzer"] = {"analysis_note": "", "regions": [{
        **SIERRA, "cities": [{"name": "Lone Pine", "country": "USA"}], "country_code": "US", "estimated_days": 1,
        "travel_note": "By car.", "highlights": "The trail."}]}
    desk.answers["trip_composer"] = _envelope("Lone Pine", "Sierra Diner")
    extra = {}
    if kind == "film":
        desk.answers["book_context_formatter"] = {
            "story_locations": ["Lone Pine, California, USA"], "filming_locations": ["Lone Pine, California, USA"],
            "is_fictional_world": False, "time_period": None}
        extra = {"work": WorkRef(kind="film", title="Wild", creator="Jean-Marc Vallée", year=2014)}
    events, _calls = await desk.run("discover", "Wild", "Cheryl Strayed", **extra)
    await desk.run("compose", job_of(events), [1])
    assert sent and all(('"gateway_town": "Lone Pine"' in text) is (kind == "book") for text in sent)


def test_the_composer_is_told_what_a_gateway_town_is():
    from agents.prompts import load_prompts

    text = load_prompts("v20").trip_composer
    assert "put its stop under the CityPlan of that town and under no other" in text
    assert "its text never says that the place is in that town" in text
    assert "gateway_town" not in load_prompts("v19").trip_composer

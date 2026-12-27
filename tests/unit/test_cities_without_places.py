"""A city where the research found no place is named, not filled (storyland-ai-private#163)."""

import copy

import pytest

from core.events import ItineraryReady, RegionsReady
from core.guardrails.cities_without_places import (
    drop_cities_without_places,
    keep_regions_with_researched_places,
    passing_line,
)
from tests.unit.test_side_flow_cache import FlowDesk, _stop, errors, job_of, ready

LINE = "The story also passes through {}, but we found no exact places there."


def _city(name, role="setting", country="France"):
    return {"name": name, "country": country, "relevance": "r", "city_role": role}


def _mark(name, city=None, label="in_book", **more):
    return {"name": name, "city": city, "connection": "c", "landmark_type": label, **more}


# The Glass Room, as the check of 2026-12-15 found it.
CITIES = [_city("Brno"), _city("Venice"), _city("Paris"), _city("Geneva"), _city("Zurich")]
GLASS_ROOM = [{"cities": CITIES}, {"landmarks": [_mark("Villa Tugendhat", "Brno", "model"), _mark("Rialto", "Venice")]}, {"author_sites": []}]


VILLA = {"landmarks": GLASS_ROOM[1]["landmarks"][:1]}  # Brno's place alone


def _regions(*groups):
    return {"regions": [{"region_id": i, "region_name": " and ".join(g), "cities": [{"name": n} for n in g]} for i, g in enumerate(groups, 1)]}


def _journey(**stops):
    return {"summary_text": "s", "cities": [{"name": name, "stops": copy.deepcopy(found)} for name, found in stops.items()]}


def _ids(result):
    return [r["region_id"] for r in result[0]["regions"]]


# --- the region options --------------------------------------------------------------------


def test_a_region_of_cities_without_a_place_is_not_offered():
    analysis = _regions(["Brno"], ["Venice"], ["Paris", "Geneva", "Zurich"])
    before = copy.deepcopy(analysis)
    assert _ids(keep_regions_with_researched_places(analysis, GLASS_ROOM)) == [1, 2] and analysis == before


@pytest.mark.parametrize("cities, landmarks", [
    ([_city("Brno"), _city("Trieste", "author")], [_mark("Villa Tugendhat", "Brno")]),     # the author's own town
    ([_city("Brno"), {"name": "Trieste"}], [_mark("Villa Tugendhat", "Brno")]),            # no role: not sure
    ([_city("Brno"), _city("Trieste")], [_mark("Villa Tugendhat", "Brno"), _mark("A trail", region="Karst")]),  # whose trail?
    ([_city("Brno"), _city("Trieste")], []),                                               # no region has a place
])
def test_when_it_is_not_sure_every_region_stays(cities, landmarks):
    analysis = _regions(["Brno"], ["Trieste"])
    assert keep_regions_with_researched_places(analysis, [{"cities": cities}, {"landmarks": landmarks}]) == (analysis, 0)


def test_a_mood_is_no_place_and_a_remembered_place_protects():
    marks = {"landmarks": [_mark("Villa Tugendhat", "Brno"), _mark("Café de Flore", "Paris", "mood_only")]}
    analysis = _regions(["Brno"], ["Paris"])
    assert _ids(keep_regions_with_researched_places(analysis, [{"cities": CITIES}, marks])) == [1]
    home = {"author_sites": [{"name": "His flat", "type": "home", "city": "Paris"}]}
    assert keep_regions_with_researched_places(analysis, [{"cities": CITIES}, marks], [home]) == (analysis, 0)


def test_a_researcher_that_did_not_search_drops_nothing_and_says_nothing():
    analysis, journey = _regions(["Brno"], ["Paris"]), _journey(Brno=[_stop("Villa")], Paris=[_stop("Café de Flore")])
    searched, remembered = [{"cities": CITIES}], [GLASS_ROOM[1]]
    assert keep_regions_with_researched_places(analysis, searched, remembered) == (analysis, 0)
    assert len(drop_cities_without_places(journey, searched, remembered)["cities"]) == 2
    assert passing_line(journey, searched, remembered) is None


# --- the cities of a journey ----------------------------------------------------------------


def test_a_namesake_in_another_country_keeps_its_own_role():
    cities = [_city("Brno"), _city("Cambridge", country="England"), _city("Cambridge", "author", "United States")]
    analysis = _regions(["Brno"], ["Cambridge"], ["Cambridge"])
    for region, country in zip(analysis["regions"], ("Czechia", "United Kingdom", "USA")):
        region["cities"][0]["country"] = country
    assert _ids(keep_regions_with_researched_places(analysis, [{"cities": cities}, VILLA])) == [1, 3]


@pytest.mark.parametrize("stop, stays", [
    (_stop("Café de Flore", match_type="vibe"), False),
    (_stop("Café de Flore", match_type="literal", grounding_source="Chapter 9"), True),    # its claim was checked
    (_stop("Studio", type="filming_location"), True),
    (_stop("Rialto Bridge", match_type="vibe"), True),                                    # a researched name
])
def test_a_city_of_mood_stops_goes_and_a_tied_one_stays(stop, stays):
    journey = drop_cities_without_places(_journey(Brno=[_stop("Villa Tugendhat")], Paris=[stop]), GLASS_ROOM)
    assert [c["name"] for c in journey["cities"]] == (["Brno", "Paris"] if stays else ["Brno"])


@pytest.mark.parametrize("more", [[], [_city("Lyon", "unknown")], [_city("Lyon", None)]])
def test_a_city_whose_role_is_not_known_stays(more):
    journey = _journey(Brno=[_stop("Villa Tugendhat")], Lyon=[_stop("A café", match_type="vibe")])
    assert len(drop_cities_without_places(journey, [{"cities": [*CITIES, *more]}, GLASS_ROOM[1]])["cities"]) == 2


@pytest.mark.parametrize("name, town, address", [
    ("Munich", "München", None), ("Florence", "Firenze", None), ("Prague", "Praha 1", None), ("Cologne", "Köln", None),
    ("Dublin", "Sandycove", "Sandycove Point, Dublin"),                    # a suburb
])
def test_a_city_with_a_place_under_another_name_has_a_place(name, town, address):
    research = [{"cities": [_city("Brno"), _city(name)]}, {"landmarks": [*VILLA["landmarks"], _mark("A square", town, address=address)]}]
    analysis = _regions(["Brno"], [name])
    journey = _journey(**{"Brno": [_stop("Villa Tugendhat")], name: [_stop("A park", match_type="vibe")]})
    assert keep_regions_with_researched_places(analysis, research) == (analysis, 0)
    assert len(drop_cities_without_places(journey, research)["cities"]) == 2
    assert passing_line(_journey(Brno=[]), research) is None


def test_a_place_in_a_town_that_the_city_list_forgot_changes_nothing_for_the_others():
    # The Glass Room, live on 2026-12-27: Vevey and Vienna have places and are not in the city list.
    marks = {"landmarks": [*VILLA["landmarks"], _mark("Hôtel des Trois Couronnes", "Vevey"), _mark("Hotel Sacher", "Vienna")]}
    assert passing_line(_journey(Brno=[]), [{"cities": [_city("Brno"), _city("Paris")]}, marks]) == LINE.format("Paris")


def test_a_journey_is_never_emptied_and_odd_shapes_never_raise():
    only = _journey(Paris=[_stop("Café de Flore")])
    assert drop_cities_without_places(copy.deepcopy(only), GLASS_ROOM) == only
    for holder in (None, "x", {}, {"cities": None}, {"cities": [None, {"name": "Paris"}]}):
        assert drop_cities_without_places(holder, GLASS_ROOM) is holder
        passing_line(holder, GLASS_ROOM)
    assert keep_regions_with_researched_places(None, GLASS_ROOM) == (None, 0)


# --- the line -------------------------------------------------------------------------------


@pytest.mark.parametrize("cities, names", [
    ([_city("Brno"), _city("Paris")], "Paris"),
    ([_city("Brno"), _city("Paris"), _city("Geneva")], "Paris and Geneva"),
    (CITIES, "Paris, Geneva and Zurich"),
    ([_city("Brno"), _city("Paris"), _city("Paris")], "Paris"),
])
def test_the_line_names_the_cities_of_the_story(cities, names):
    assert passing_line(_journey(Brno=[], Venice=[]), [{"cities": cities}, VILLA]) == LINE.format(names)


@pytest.mark.parametrize("cities", [
    [_city("Brno")],                                                     # it has a place
    [_city("Brno"), _city("London", "author"), _city("Prague", "filmed_only")],   # the story does not go there
    [_city("Brno")] + [_city(n) for n in ("Paris", "Geneva", "Zurich", "Rome", "Nice")],  # a list, not a line
])
def test_there_is_no_line_when_there_is_nothing_true_to_say(cities):
    assert passing_line(_journey(Brno=[]), [{"cities": cities}, VILLA]) is None


def test_a_city_that_is_on_the_route_is_not_named():
    assert passing_line(_journey(Paris=[]), [{"cities": [_city("Brno"), _city("Paris")]}, VILLA]) is None


async def test_an_answer_saved_before_the_rule_is_checked_too(monkeypatch):
    desk = FlowDesk(monkeypatch)
    await desk.run("discover", "Ulysses", "James Joyce")
    cache = desk.executor._discovery_cache
    (key,) = list(cache._store)
    bundle = copy.deepcopy(await cache.get(key))
    bundle["city_discovery"], bundle["landmark_discovery"] = {"cities": [_city("Dublin", country="Ireland")]}, {"landmarks": []}
    bundle["author_sites"] = {"author_sites": []}
    await cache.set(key, bundle)
    events, calls = await desk.run("discover", "Ulysses", "James Joyce")
    assert calls == [] and [e.error_type for e in errors(events)] == ["NoRegions"]


# --- the whole flow ---------------------------------------------------------------------------


async def test_the_reader_sees_the_route_without_paris_and_one_line(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["city_formatter"] = {"cities": [_city("Dublin", country="Ireland"), _city("Paris"), _city("Zurich", country="Switzerland")]}
    desk.answers["region_analyzer"] = copy.deepcopy(desk.answers["region_analyzer"])  # shared by every test
    (region,) = desk.answers["region_analyzer"]["regions"]
    region["cities"] = [{"name": "Dublin", "country": "Ireland"}, {"name": "Paris", "country": "France"}]
    # Lausanne is the analyzer's own: the city check removes it first, on a fresh search and on a saved one.
    desk.answers["region_analyzer"]["regions"].append(
        {**copy.deepcopy(region), "region_id": 2, "region_name": "Zurich, Switzerland", "primary_locality": "Zurich",
         "country_code": "CH", "cities": [{"name": "Zurich", "country": "Switzerland"}, {"name": "Lausanne", "country": "Switzerland"}]})
    journey = desk.answers["trip_composer"]["itinerary"]
    journey["cities"].append({**copy.deepcopy(journey["cities"][0]), "name": "Paris", "country": "France",
                              "stops": [_stop("Café de Flore", match_type="vibe")]})
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
        assert [r["region_id"] for r in ready(events, RegionsReady).regions] == [1]
        events, _calls = await desk.run("compose", job_of(events), [1])
        assert not errors(events)
        shown = ready(events, ItineraryReady).itinerary
        assert [c["name"] for c in shown["cities"]] == ["Dublin"]
        assert shown["summary_text"].endswith(LINE.format("Paris and Zurich")) and shown["summary_text"].count("passes through") == 1

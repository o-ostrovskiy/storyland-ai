"""A book with no places of its own gets no journey (storyland-ai-private#119)."""

import copy

import pytest

from core.events import ItineraryReady, RegionsReady
from core.guardrails.own_places import drop_author_errands, has_no_places_of_its_own, keep_regions_with_places
from core.session_state import SessionStateKeys as Keys
from tests.unit.test_side_flow_cache import FlowDesk, _stop, errors, job_of, ready


def _city(name, role="author", country="United States"):
    return {"name": name, "country": country, "relevance": "r", "city_role": role}


def _research(cities, landmarks=(), sites=(), settings=()):
    return [
        {"primary_locations": list(settings)}, {"cities": list(cities)},
        {"landmarks": [{"connection": "c", **m} for m in landmarks]}, {"author_sites": list(sites)},
    ]


def _regions(*towns):
    return {"regions": [{"region_id": i, "cities": [{"name": t, "country": "x"}]} for i, t in enumerate(towns, 1)]}


def _left(stops, payloads, city="Washington, D.C.", author=""):
    journey = {"cities": [{"name": city, "stops": copy.deepcopy(stops)}]}
    drop_author_errands(journey, payloads, author)
    return [s["name"] for c in journey["cities"] for s in c["stops"]]


# The three journeys of the card, as prod and the preview showed them.
FANTASY = _research([_city("Washington, D.C.")], sites=[{"name": "Birthplace", "type": "birthplace", "city": "Washington, D.C."}],
                    settings=["Navarre", "Basgiath War College"])
ESSAYS = _research([_city("Moscow", country="Russia")], sites=[
    {"name": "RUDN University", "type": "workplace", "city": "Moscow"},
    {"name": "Institute of Art Education", "type": "research institute", "city": "Moscow"}],
    settings=["Russia", "Moscow", "California"])  # live on 2026-12-27: the "setting" was the author's own cities
MEMOIR = _research([_city("New York", "setting")], settings=["New York"],
                   landmarks=[{"name": "Central Park", "city": "New York", "landmark_type": "in_book"}])


@pytest.mark.parametrize("research, town", [(FANTASY, "Washington, D.C."), (ESSAYS, "Moscow")])
def test_an_authors_life_alone_is_no_journey(research, town):
    assert keep_regions_with_places(_regions(town), research) == ({"regions": []}, 1)


@pytest.mark.parametrize("research", [
    MEMOIR,
    _research([_city("Oxford"), _city("Matamata", "filmed_only")], landmarks=[{"name": "Hobbiton", "landmark_type": "filmed_only"}]),
    _research([_city("Oxford"), {"name": "Paris", "country": "France"}]),               # a city with no role
    _research([_city("Oxford")], landmarks=[{"name": "Magdalen Deer Park", "landmark_type": "model"}]),
    _research([_city("Oxford")], landmarks=[{"name": "The Kilns"}]),                     # a place with no label
    _research([_city("Oxford")], settings=["Oxford, England"], landmarks=[{"name": "Matterhorn", "landmark_type": "model"}]),
    _research([]),
])
def test_when_the_book_has_a_place_or_it_is_not_sure_nothing_goes(research):
    analysis = _regions("Oxford")
    assert keep_regions_with_places(analysis, research) == (analysis, 0)
    assert not has_no_places_of_its_own(research)


def test_a_city_that_only_hosts_a_production_is_nothing_to_visit():
    # Threshing Day, live on 2026-12-27: no place of the book, and a series "to be shot" in Vancouver.
    research = _research([_city("Colorado Springs"), _city("Vancouver", "filmed_only", "Canada")], settings=["Navarre"])
    assert keep_regions_with_places(_regions("Colorado Springs", "Vancouver"), research) == ({"regions": []}, 2)


def test_a_place_outside_towns_keeps_its_region():
    # Codex on ai#404: Hobbiton has a region and no city.
    research = _research([_city("Wellington", "filmed_only"), _city("Hamilton", "filmed_only"), _city("Oxford")], landmarks=[
        {"name": "Mount Victoria", "city": "Wellington", "landmark_type": "filmed_only"},
        {"name": "Hobbiton", "city": None, "region": "Waikato", "landmark_type": "filmed_only"}])
    analysis = _regions("Wellington", "Hamilton", "Oxford")
    for region, name in zip(analysis["regions"], ("Wellington, New Zealand", "Waikato, New Zealand", "Oxfordshire, England")):
        region["region_name"] = name
    kept, dropped = keep_regions_with_places(analysis, research)
    assert ([r["region_id"] for r in kept["regions"]], dropped) == ([1, 2], 1)


def test_a_researcher_that_did_not_search_can_only_protect():
    context, cities, landmarks, sites = _research(
        [_city("Oxford"), _city("Leeds")], landmarks=[{"name": "The Kilns", "city": "Oxford", "landmark_type": "model"}],
        sites=[{"name": "Tolkien House Museum", "type": "museum", "city": "Leeds"}, {"name": "Pembroke", "type": "college", "city": "Oxford"}])
    analysis, stop = _regions("Oxford", "Leeds", "York"), [_stop("Pembroke")]
    # Nobody searched for the book's places: no answer is not the answer "there are none".
    assert keep_regions_with_places(analysis, [context, cities, sites], [landmarks]) == (analysis, 0)
    assert keep_regions_with_places(analysis, [context, cities, sites]) == (analysis, 0)
    assert not has_no_places_of_its_own([context, cities, sites])
    # They found none, and the author's museum is only remembered: it still keeps its region.
    kept, _ = keep_regions_with_places(analysis, [context, cities, {"landmarks": []}], [sites])
    assert [r["region_id"] for r in kept["regions"]] == [2]
    # A workplace that is only remembered costs no stop.
    journey = {"cities": [{"name": "Oxford", "stops": stop}]}
    assert drop_author_errands(journey, [context, cities, landmarks], "", [sites])["cities"][0]["stops"] == stop


def test_the_region_of_the_model_stays_and_the_authors_college_goes():
    # A Court of Splintered Harmony, live on 2026-12-27.
    research = _research([_city("Clinton"), _city("Zermatt", country="Switzerland")], settings=["Prythian"], landmarks=[
        {"name": "Matterhorn", "region": "Zermatt", "landmark_type": "model"}, {"name": "Hinterdorf", "city": "Zermatt", "landmark_type": "model"}])
    kept, dropped = keep_regions_with_places(_regions("Zermatt", "Clinton"), research)
    assert ([r["region_id"] for r in kept["regions"]], dropped) == ([1], 1)


def test_a_setting_where_the_author_wrote_has_a_place():
    site = {"name": "Palazzo Poggi", "type": "university", "city": "Bologna", "written_here": "He wrote the novel here."}
    assert has_no_places_of_its_own(_research([_city("Bologna", "setting")]))
    assert not has_no_places_of_its_own(_research([_city("Bologna", "setting")], sites=[site]))
    assert has_no_places_of_its_own(_research([_city("Bologna", "setting")], sites=[{**site, "written_here": None}]))
    # Codex on ai#405: the same city under its own name.
    assert not has_no_places_of_its_own(_research([_city("Munich", "setting")], sites=[{"name": "His flat", "type": "home", "city": "München"}]))


def test_a_literary_walk_or_a_mood_is_no_place_of_the_book():
    marks = [{"name": "A talk", "landmark_type": "experience"}, {"name": "A forest", "landmark_type": "mood_only"}]
    assert has_no_places_of_its_own(_research([_city("Boston")], landmarks=marks))


@pytest.mark.parametrize("name, kind", [
    ("Roald Dahl House Museum", "museum"), ("Bateman's", "house museum"), ("Casa Museo Unamuno", "museum"),
])
def test_the_authors_house_museum_keeps_its_region_and_only_that(name, kind):
    research = _research([_city("Tampere"), _city("Helsinki")], sites=[
        {"name": name, "type": kind, "city": "Tampere, Finland"}, {"name": "Birthplace", "type": "birthplace", "city": "Helsinki"}])
    analysis = _regions("Tampere", "Helsinki")
    before = copy.deepcopy(analysis)
    kept, dropped = keep_regions_with_places(analysis, research)
    assert ([r["region_id"] for r in kept["regions"]], dropped) == ([1], 1) and analysis == before
    assert _left([_stop(name), _stop("A park")], research, "Tampere") == [name]


@pytest.mark.parametrize("town, kept", [("Washington, D.C.", [1]), ("Cedar Hill", [1, 2])])
def test_a_house_museum_never_loses_its_region_over_the_name_of_a_town(town, kept):
    # Codex on ai#404. In the second case no region is known to hold it, so nothing goes.
    research = _research([_city("Washington, D.C."), _city("Boston")], sites=[
        {"name": "Frederick Douglass House Museum", "type": "museum", "city": town}])
    left, _ = keep_regions_with_places(_regions("Washington, D.C.", "Boston"), research)
    assert [r["region_id"] for r in left["regions"]] == kept


def test_one_place_that_no_region_is_known_to_hold_keeps_them_all():
    research = _research([_city("Oxford"), _city("Leeds")], landmarks=[{"name": "The Kilns", "city": "Oxford", "landmark_type": "model"}],
                         sites=[{"name": "Tolkien House Museum", "type": "museum", "city": "West Riding"}])
    analysis = _regions("Oxford", "Leeds")
    assert keep_regions_with_places(analysis, research) == (analysis, 0)


def test_a_museum_the_author_only_visited_is_no_house_museum():
    research = _research([_city("New York")], sites=[{"name": "The Metropolitan Museum of Art", "type": "museum", "city": "New York"}])
    assert keep_regions_with_places(_regions("New York"), research)[1] == 1


# --- the stops of any book ---------------------------------------------------------------


def test_the_authors_workplace_goes_from_a_book_that_has_places():
    research = _research([_city("Lisbon", "setting"), _city("Berlin")], landmarks=[{"name": "Rua Augusta", "landmark_type": "in_book"}],
                         sites=[{"name": "Free University of Berlin", "type": "university", "city": "Berlin"}])
    assert _left([_stop("Free University of Berlin")], research, "Berlin") == []
    assert _left([_stop("Free University of Berlin")], research, "Munich") == ["Free University of Berlin"]


@pytest.mark.parametrize("site", [
    {"type": "university", "written_here": "He wrote the novel here."},
    {"type": "school and childhood home"},
    {"type": "former office, now a museum"},
])
def test_a_place_where_the_book_was_written_or_a_sight_stays(site):
    research = _research([_city("Bologna", "setting")], sites=[{"name": "Palazzo Poggi", "city": "Bologna", **site}],
                         landmarks=[{"name": "Archiginnasio", "city": "Bologna", "landmark_type": "in_book"}])
    assert _left([_stop("Palazzo Poggi")], research, "Bologna") == ["Palazzo Poggi"]


def test_a_workplace_that_the_book_names_stays():
    research = _research([_city("London", "setting")], landmarks=[{"name": "Broadcasting House", "landmark_type": "model"}],
                         sites=[{"name": "BBC Broadcasting House", "type": "workplace", "city": "London"}])
    assert _left([_stop("BBC Broadcasting House")], research, "London") == ["BBC Broadcasting House"]


@pytest.mark.parametrize("reason, stays", [
    ("A bookstore that carries Belle Burden's memoir.", False),
    ("The resort where she gave an author talk.", False),
    ("The shop where Clarissa buys the flowers.", True),
    ("Holly looks at the windows before breakfast.", True),
])
def test_shops_that_sell_the_book_and_author_talks_go(reason, stays):
    assert _left([_stop("A place", reason=reason)], MEMOIR, "New York") == (["A place"] if stays else [])


def test_odd_shapes_never_raise():
    for holder in (None, "x", {}, {"cities": None}, {"cities": [None, {"name": "Paris", "stops": [None]}]}):
        assert drop_author_errands(holder, MEMOIR) is holder
    assert keep_regions_with_places(None, FANTASY) == (None, 0)


# --- the whole flow ------------------------------------------------------------------------


def _desk(monkeypatch, role, sites=(), landmarks=()):
    desk = FlowDesk(monkeypatch)
    desk.answers["book_context_formatter"] = {**desk.answers["book_context_formatter"], "primary_locations": ["Narnia"]}
    desk.answers["city_formatter"] = {"cities": [_city("Dublin", role, "Ireland")]}
    desk.answers["landmark_formatter"] = {"landmarks": list(landmarks)}
    desk.answers["author_formatter"] = {"author_sites": list(sites)}
    return desk


async def test_the_reader_is_told_that_no_places_were_found(monkeypatch):
    desk = _desk(monkeypatch, "author")
    events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
    assert [e.error_type for e in errors(events)] == ["NoRegions"]
    assert not [e for e in events if isinstance(e, RegionsReady)]
    events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
    assert [e.error_type for e in errors(events)] == ["NoRegions"], "an empty answer is never saved as a good one"


SWENYS = {"name": "Sweny's Pharmacy", "city": "Dublin", "connection": "Bloom buys soap.", "landmark_type": "in_book"}


async def test_a_book_with_a_place_in_its_setting_is_planned_as_before(monkeypatch):
    events, _calls = await _desk(monkeypatch, "setting", landmarks=[SWENYS]).run("discover", "Ulysses", "James Joyce")
    assert not errors(events) and ready(events, RegionsReady).regions


async def test_a_setting_where_nobody_found_a_place_is_no_journey_either(monkeypatch):
    events, _calls = await _desk(monkeypatch, "setting").run("discover", "Ulysses", "James Joyce")
    assert [e.error_type for e in errors(events)] == ["NoRegions"]  # ai-private#163


async def test_a_journey_left_with_no_stop_ends_as_an_error(monkeypatch):
    desk = _desk(monkeypatch, "setting", landmarks=[{**SWENYS, "city": "Galway"}])  # so nothing is put back in Dublin
    (city,) = desk.answers["trip_composer"]["itinerary"]["cities"]
    city["stops"] = [_stop("Hodges Figgis", reason="A shop that sells the novel.")]
    events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
    events, _calls = await desk.run("compose", job_of(events), [1])
    assert [e.error_type for e in errors(events)] == ["NoRegions"]
    assert not [e for e in events if isinstance(e, ItineraryReady)]


async def test_a_researcher_that_never_searched_proves_nothing(monkeypatch):
    desk = _desk(monkeypatch, "author")
    regions = desk.executor._book_regions_with_places(
        _regions("Dublin"), {Keys.CITY_DISCOVERY: {"cities": [_city("Dublin")]}, Keys.UNVERIFIED_DISCOVERY: [Keys.CITY_DISCOVERY]},
        "job", "book")
    assert regions == (_regions("Dublin"), 0)

"""A filming-only place is never shown as a place of the book (storyland-ai-private#85)."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.prompts import load_prompts
from core.events import ItineraryReady, RegionsReady
from core.extraction import extract_expansion_from_state, extract_itinerary_from_response
from core.guardrails.filming_places import label_filming_only_stops, name_filming_only_cities
from core.research_places import build_places
from core.session_state import SessionStateAccessor, SessionStateKeys as Keys
from evaluation.tools.place_recall_scorers import aggregate, filming_only_problems
from evaluation.tools.run_place_recall_eval import EVALSET_FILE, main, release_verdict
from tests.unit.test_research_store import BOOK, _finding
from tests.unit.test_side_flow_cache import FlowDesk, _stop, job_of, ready

# The Master and Margarita as prod showed it on 2026-11-21, with the research v20 asks for.
FILMED_LINE = "The 2005 series was filmed in St. Petersburg."
CITIES = {"cities": [
    {"name": "Moscow", "country": "Russia", "relevance": "The novel happens here.", "city_role": "setting"},
    {"name": "St. Petersburg", "country": "Russia", "relevance": FILMED_LINE, "city_role": "filmed_only"},
]}
LANDMARKS = {"landmarks": [
    {"name": "Patriarch's Ponds", "city": "Moscow", "connection": "Berlioz meets Woland.", "landmark_type": "in_book"},
    {"name": "Yusupov Palace", "city": "St. Petersburg", "landmark_type": "filmed_only",
     "connection": "The ball scene of the 2005 series was shot in its rooms."},
]}
CONTEXT = {"primary_locations": ["Moscow", "Jerusalem"]}
PAYLOADS = [CONTEXT, CITIES, LANDMARKS]
CLAIM = {"match_type": "literal", "grounding_source": "Chapter 23", "book_hook": "Where Satan's ball takes place."}


def _labeled(stop, city="St. Petersburg", payloads=PAYLOADS, **kwargs):
    stop = copy.deepcopy(stop)
    label_filming_only_stops({"cities": [{"name": city, "stops": [stop]}]}, payloads, **kwargs)
    return stop


def _state(stops, city="St. Petersburg", **more):
    return SessionStateAccessor({
        Keys.CITY_DISCOVERY: CITIES, Keys.LANDMARK_DISCOVERY: LANDMARKS, Keys.BOOK_CONTEXT: CONTEXT,
        Keys.UNVERIFIED_DISCOVERY: [], Keys.COMPOSER_ENVELOPE: {"itinerary": {
            "cities": [{"name": city, "country": "Russia", "days_suggested": 1, "overview": "o", "stops": stops}],
            "summary_text": "s"}, "suggestions": []}, **more})


# --- the stops -------------------------------------------------------------------------


@pytest.mark.parametrize("stop_type", ["museum", "filming_location"])
def test_a_filming_only_stop_never_leaves_as_a_place_of_the_book(stop_type):
    state = _state([_stop("Yusupov Palace", **{**CLAIM, "type": stop_type})])
    (stop,) = extract_itinerary_from_response(None, state)[0]["cities"][0]["stops"]
    assert (stop["type"], stop["match_type"]) == ("filming_location", "vibe")
    assert stop["book_hook"] is None and stop["grounding_source"] is None
    assert stop["filming_scene"] == "The ball scene of the 2005 series was shot in its rooms."


def test_what_the_composer_itself_calls_a_filming_location_makes_no_claim_on_the_book():
    """Harry Potter on prod, 2026-12-10: Alnwick Castle, a filming location and "In the book"."""
    out = _labeled(_stop("Alnwick Castle", **{**CLAIM, "type": "Filming location"}), city="Alnwick")
    assert (out["type"], out["match_type"], out["book_hook"]) == ("filming_location", "vibe", None)


def test_in_a_filming_only_city_a_claim_goes_and_the_type_stays():
    out = _labeled(_stop("Hermitage", **CLAIM))
    assert (out["type"], out["match_type"], out["book_hook"]) == ("landmark", "vibe", None)
    out = _labeled(_stop("Hermitage", **{**CLAIM, "reason": "The hall was used as the location for the ball."}))
    assert out["type"] == "filming_location"


BOOK_STOP = _stop("Patriarch's Ponds", **CLAIM)


@pytest.mark.parametrize("stop, city, payloads, kwargs", [
    # The book names it, also when a scene was shot there.
    (BOOK_STOP, "Moscow", PAYLOADS, {}),
    # Tied to the author: a museum in a city where the series was shot too.
    (_stop("Anna Akhmatova Museum", **{**CLAIM, "type": "museum"}), "St. Petersburg",
     [*PAYLOADS, {"author_sites": [{"name": "Akhmatova Museum", "type": "museum", "city": "St. Petersburg"}]}], {}),
    # The book's own locations name the city, so it is not filming-only.
    (_stop("Hermitage", **CLAIM), "St. Petersburg",
     [{"primary_locations": ["Saint Petersburg, Russia"]}, CITIES], {}),
    # Another place with a word in common is not this one; "York" is not "New York".
    (_stop("Ponte Vecchio", **CLAIM), "Florence", [{"landmarks": [
        {"name": "Palazzo Vecchio", "city": "Florence", "landmark_type": "filmed_only", "connection": "c"},
        {"name": "Florence Cathedral", "city": "Florence", "landmark_type": "filmed_only", "connection": "c"}]}], {}),
    (_stop("The Shambles", **CLAIM), "York",
     [{"cities": [{"name": "New York", "country": "USA", "relevance": "Filmed.", "city_role": "filmed_only"}]}], {}),
    # The researcher did not search: its label is no evidence, but it still protects.
    (_stop("Yusupov Palace", **CLAIM), "St. Petersburg", [CONTEXT], {"unverified": [CITIES, LANDMARKS]}),
    # A mood stop claims nothing, so it keeps its line.
    (_stop("Neva Embankment", match_type="vibe", book_hook="A wide river like Margarita's."), "St. Petersburg", PAYLOADS, {}),
])
def test_when_it_is_not_sure_the_stop_stays_as_it_is(stop, city, payloads, kwargs):
    assert _labeled(stop, city, payloads, **kwargs) == stop


@pytest.mark.parametrize("name, payloads, unverified", [
    ("Patriarch's Ponds", PAYLOADS, ()), ("Patriarch's Ponds", [CONTEXT], (LANDMARKS,)),
    ("Bulgakov House", [{"author_sites": [{"name": "Bulgakov House", "type": "museum", "city": "Moscow"}]}], ()),
])
def test_a_place_of_the_book_is_never_labeled_as_a_filming_location(name, payloads, unverified):
    """Review of 2026-12-26: the site prints "Filmed here" by the type alone."""
    stop = _stop(name, **{**CLAIM, "type": "filming_location", "filming_scene": "The 2005 series opens here."})
    assert _labeled(stop, "Moscow", payloads, unverified=unverified) == {**stop, "type": "landmark"}
    # A name that only resembles the book's place protects the claim and changes nothing.
    other = {**stop, "name": f"{name} Hotel"} if name.startswith("Patriarch") else stop
    assert _labeled(other, "Moscow", payloads, unverified=unverified)["match_type"] == "literal"


def test_a_film_journey_is_left_to_its_own_rules():
    stop = _stop("Yusupov Palace", type="palace", match_type="literal", grounding_source="The ball",
                 screen_claim="set_here", filming_scene="The ball")
    (out,) = extract_itinerary_from_response(None, _state([stop], work_kind="series"))[0]["cities"][0]["stops"]
    assert out["type"] == "palace"


def test_an_expansion_follows_the_same_rule():
    places = [_stop("Yusupov Palace", **CLAIM)]
    state = SessionStateAccessor({
        Keys.CITY_DISCOVERY: CITIES, Keys.LANDMARK_DISCOVERY: LANDMARKS, Keys.UNVERIFIED_DISCOVERY: [],
        Keys.LAST_EXPANSION: {"parent_city": "St. Petersburg", "places": places, "suggestions": []}})
    (place,) = extract_expansion_from_state(state)["places"]
    assert (place["type"], place["match_type"], place["book_hook"]) == ("filming_location", "vibe", None)


# --- the stop's own text (ai-private#170) ------------------------------------------------

# The Stand on prod, 2026-12-26. The research knew the filming city and not the park.
STAND_CITIES = {"cities": [
    {"name": "Boulder", "country": "USA", "relevance": "Survivors gather here to build the Free Zone."},
    {"name": "Salt Lake City", "country": "USA", "relevance": "The production team used this city and its local parks to "
     "film scenes that represent other parts of the United States in the television adaptation."}]}
STAND_LANDMARKS = {"landmarks": [
    {"name": "Pearl Street Mall", "city": "Boulder", "connection": "Survivors congregate here.", "landmark_type": "in_book"}]}
AS_COMPOSED = ("This expansive urban park provided settings for the production team to represent the transformed "
               "landscapes in the television version of the story.")
AS_SHOWN = "The production team used this park to film sequences for the television version of the story."


@pytest.mark.parametrize("reason", [AS_COMPOSED, AS_SHOWN])
@pytest.mark.parametrize("role", [None, "filmed_only"])
@pytest.mark.parametrize("claim", [CLAIM, {"match_type": "vibe", "book_hook": "Used to film scenes for the adaptation."}])
def test_the_stand_labels_its_filming_park_and_keeps_its_book_stops(reason, role, claim):
    cities = copy.deepcopy(STAND_CITIES)
    cities["cities"][1]["city_role"] = role
    park, mall = _stop("Liberty Park", **{**claim, "reason": reason}), _stop("Pearl Street Mall", **CLAIM)
    journey = {"cities": [{"name": "Boulder", "stops": [copy.deepcopy(mall)]}, {"name": "Salt Lake City", "stops": [park]}]}
    label_filming_only_stops(journey, [cities, STAND_LANDMARKS], author="Stephen King")
    assert (park["type"], park["match_type"], park["book_hook"]) == ("filming_location", "vibe", None)
    assert park["reason"] == reason
    assert journey["cities"][0]["stops"] == [mall]


@pytest.mark.parametrize("reason", [
    # Real stop texts, 2026-12: about the book, a model or a museum, or not only about filming.
    "These moors provided the setting for the isolation Jane Eyre feels during her travels.",
    "This site stands in for the ruined church where Santiago sleeps and dreams of treasure near the pyramids.",
    # Codex on ai#403: "series" and "shot" without a screen.
    "This courtyard provided the setting for a series of secret meetings between the protagonists.",
    "Celal was shot on this corner.",
    # Codex on ai#403: one sentence with a story event and the filming, in any order.
    "This station is where Harry boards the Hogwarts Express and was also used as a filming location for the adaptation.",
    "This station was used as a filming location for the adaptation and is where Harry boards the Hogwarts Express.",
    "This station was a filming location for the movie, and Harry boards the Hogwarts Express here.",
    "Harry boards the train at this station used as a filming location for the movie.",
    # Codex on ai#403: a denied, planned or uncertain use is no filming.
    "This castle was never used as a filming location for the television adaptation.",
    "This castle wasn't used as a filming location for the movie.",
    "This castle was considered as a filming location for the movie.",
    "This castle may have been used as a filming location for the movie.",
    "This port area reflects the working port life that Annie Proulx studied for the book and was used as a filming location.",
    "This suburban house served as the filming location for 4 Privet Drive. It is where Harry lives in the cupboard under the stairs.",
    "This museum displays original costumes and script materials used in the filming of the movie.",
])
def test_a_text_that_says_more_than_filming_changes_nothing(reason):
    stop = _stop("Some Place", **{**CLAIM, "reason": reason})
    assert _labeled(stop, "Boulder", [STAND_CITIES, STAND_LANDMARKS]) == stop


@pytest.mark.parametrize("reason", [  # real stop texts, 2026-12
    "Michael Cacoyannis used this beach to film the scene where Alexis Zorba teaches the narrator the syrtaki dance.",
    "Film crews used this site to film scenes for movie versions of the book.",
    "This area served as the filming location for key sequences in the cinematic version of the story.",
])
def test_a_text_only_about_filming_is_enough(reason):
    out = _labeled(_stop("Some Place", **{**CLAIM, "reason": reason}), "Boulder", [STAND_CITIES, STAND_LANDMARKS])
    assert (out["type"], out["match_type"], out["book_hook"]) == ("filming_location", "vibe", None)


@pytest.mark.parametrize("label", ["in_book", None])
def test_research_on_the_place_itself_outweighs_its_text(label):
    place = {"name": "Liberty Park", "city": "Salt Lake City", "connection": "Stu rests here.", "landmark_type": label}
    stop = _stop("Liberty Park", **{**CLAIM, "reason": AS_SHOWN})
    assert _labeled(stop, "Salt Lake City", [STAND_CITIES, {"landmarks": [place]}]) == stop


# --- the region summaries ----------------------------------------------------------------


def _highlights(text, *towns, payloads=PAYLOADS):
    analysis = {"regions": [{"region_name": "r", "highlights": text, "cities": [{"name": t} for t in towns]}]}
    before = copy.deepcopy(analysis)
    out = name_filming_only_cities(analysis, payloads)["regions"][0]["highlights"]
    assert analysis == before
    return out


BOTH = ("Moscow", "St. Petersburg")


@pytest.mark.parametrize("text, towns, expected", [
    ("Patriarch's Ponds opens the novel. St. Petersburg is where Margarita flies.", BOTH,
     f"Patriarch's Ponds opens the novel. {FILMED_LINE}"),
    ("The palaces where Margarita flies in St. Petersburg.", ("St. Petersburg",), FILMED_LINE),
    # The place is named, not its city.
    ("Yusupov Palace, where the ball takes place.", BOTH, FILMED_LINE),
    # One sentence about both: nothing true is lost, and the fact follows.
    ("Patriarch's Ponds and the St. Petersburg roofs where Margarita flies.", BOTH,
     f"Patriarch's Ponds and the St. Petersburg roofs where Margarita flies. {FILMED_LINE}"),
])
def test_a_highlight_says_that_the_city_was_only_filmed(text, towns, expected):
    assert _highlights(text, *towns) == expected


@pytest.mark.parametrize("text, towns, payloads", [
    ("Patriarch's Ponds; St. Petersburg, where the 2005 series was shot.", BOTH, PAYLOADS),
    ("Patriarch's Ponds.", BOTH, PAYLOADS),
    ("St. Petersburg is where Margarita flies.", ("Moscow",), PAYLOADS),
    # Not known to be filming-only.
    ("St. Petersburg is where Margarita flies.", BOTH, [CONTEXT, {"cities": [{**CITIES["cities"][1], "city_role": None}]}]),
    # The research gives no sentence to use, and nothing else is left: logged, not emptied.
    ("St. Petersburg is where Margarita flies.", ("St. Petersburg",),
     [CONTEXT, {"cities": [{**CITIES["cities"][1], "relevance": "A city of the novel."}]}]),
])
def test_a_highlight_with_nothing_to_correct_is_unchanged(text, towns, payloads):
    assert _highlights(text, *towns, payloads=payloads) == text


async def test_the_regions_and_the_journey_are_checked_fresh_and_saved(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["book_context_formatter"] = {**desk.answers["book_context_formatter"], "primary_locations": ["Dublin"]}
    desk.answers["city_formatter"] = {"cities": [
        {"name": "Dublin", "country": "Ireland", "relevance": "Bloom walks it.", "city_role": "setting"},
        {"name": "Galway", "country": "Ireland", "relevance": "The 1967 film was shot in Galway.", "city_role": "filmed_only"}]}
    # One researched place keeps Galway on the route (ai-private#163).
    desk.answers["landmark_formatter"] = {"landmarks": [*desk.answers["landmark_formatter"]["landmarks"], {
        "name": "Salthill Promenade", "city": "Galway", "connection": "The film shot its beach here.", "landmark_type": "filmed_only"}]}
    (region,) = desk.answers["region_analyzer"]["regions"]
    region["cities"] = [{"name": "Dublin", "country": "Ireland"}, {"name": "Galway", "country": "Ireland"}]
    region["highlights"] = "Bloom's Dublin. Galway is where Molly sings."
    cities = desk.answers["trip_composer"]["itinerary"]["cities"]
    cities.append({**copy.deepcopy(cities[0]), "name": "Galway", "stops": [_stop("Eyre Square", **CLAIM)]})
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
        assert ready(events, RegionsReady).regions[0]["highlights"] == "Bloom's Dublin. The 1967 film was shot in Galway."
        events, _calls = await desk.run("compose", job_of(events), [1])
        (stop,) = ready(events, ItineraryReady).itinerary["cities"][1]["stops"]
        assert stop["match_type"] == "vibe" and stop["book_hook"] is None


# --- the saved places, the prompt --------------------------------------------------------


def test_the_saved_place_of_a_filming_only_city_is_no_setting():
    places = build_places(BOOK, {"city_researcher": _finding("city_researcher")}, {"city_researcher": CITIES})
    assert {p.name: p.role for p in places} == {"Moscow": "setting", "St. Petersburg": "filming_location"}


def test_every_step_of_the_prompt_keeps_the_label():
    prompts = load_prompts("v20")
    assert "FILMED ONLY" in prompts.city_researcher and "FILMED_ONLY" in prompts.landmark_researcher
    assert 'city_role: "setting", "author" or "filmed_only"' in prompts.city_formatter
    assert '"filmed_only"' in prompts.landmark_formatter
    assert "only a film or series was shot there" in prompts.region_analyzer
    composer = prompts.trip_composer
    assert '"thematic" or "vibe", never "literal" or "historical". book_hook and grounding_source: null.' in composer
    assert 'type: "filming_location". Use this type for no other stop' in composer
    old = load_prompts("v19")
    assert "FILMED" not in old.landmark_researcher and "Step 2c" not in old.trip_composer


# --- the eval cases ------------------------------------------------------------------------

CASES = {c["eval_id"]: c for c in json.loads(Path(EVALSET_FILE).read_text())["eval_cases"]}


def _output(city, highlights="", overview="", **stop):
    itinerary = {"cities": [{"name": city, "overview": overview, "stops": [_stop("A palace", **stop)]}]}
    return {"itineraries": [itinerary], "regions": [{"cities": [city], "highlights": highlights}]}


FILMED = {"type": "filming_location", "match_type": "vibe"}


@pytest.mark.parametrize("case, city", [
    ("pr_master_and_margarita", "Saint Petersburg"), ("pr_my_brilliant_friend", "Marcianise"),
])
def test_the_eval_fails_a_filming_only_city_shown_as_a_place_of_the_story(case, city):
    def problems(**kw):
        return filming_only_problems(CASES[case], _output(city, **kw))

    assert problems(match_type="literal") and problems(match_type="historical", type="filming_location")
    assert problems(**FILMED, book_hook="Where she flies.", overview="The series was shot here.")
    # Another stop there may stay, as long as it claims nothing for the book.
    assert problems(type="museum", match_type="vibe", overview="The series was shot here.") == []
    assert problems(**FILMED, highlights=f"{city}, where she flies.", overview="The series was shot here.")
    assert problems(**FILMED, overview="A city of the novel."), "the overview must say it too"
    assert problems(**FILMED, highlights=f"{city}, where the series was filmed.", overview="The series was shot here.") == []
    assert filming_only_problems(CASES[case], _output("Moscow", match_type="literal")) == []
    assert filming_only_problems(CASES["pr_ulysses"], _output(city, match_type="literal")) is None


FILMING_CITY_STOPS = [
    _stop("Yusupov Palace", **CLAIM), _stop("Hermitage", **{**CLAIM, "type": "museum"}),
    _stop("Hermitage", type="museum", match_type="vibe"), _stop("Neva", match_type="thematic", book_hook="A wide river."),
    _stop("Palace Bridge", **{**CLAIM, "type": "filming_location", "match_type": "historical"}),
]


@pytest.mark.parametrize("stop", FILMING_CITY_STOPS, ids=lambda s: f"{s['name']}-{s['type']}-{s.get('match_type')}")
@pytest.mark.parametrize("overview", ["The city of the ball.", "The 2005 series was shot here."])
def test_what_the_guard_lets_through_is_what_the_eval_accepts(stop, overview):
    """Review of 2026-12-26: the eval blocked a museum that the guard keeps by design."""
    journey = {"cities": [{"name": "St. Petersburg", "overview": overview, "stops": [copy.deepcopy(stop)]}]}
    label_filming_only_stops(journey, PAYLOADS)
    assert filming_only_problems(CASES["pr_master_and_margarita"], {"itineraries": [journey]}) == []
    assert journey["cities"][0]["overview"].startswith(overview)


@pytest.mark.parametrize("text", [
    "St. Petersburg is where Margarita flies.", "Patriarch's Ponds and the St. Petersburg roofs where Margarita flies.",
    "Patriarch's Ponds.", "The 2005 series was filmed in St. Petersburg.",
])
def test_a_corrected_highlight_passes_the_eval_too(text):
    raw = {"regions": [{"highlights": "St. Petersburg is where Margarita flies."}]}
    assert filming_only_problems(CASES["pr_master_and_margarita"], raw), 'control: "St." ends no sentence'
    region = {"region_name": "r", "highlights": text, "cities": [{"name": "Moscow"}, {"name": "St. Petersburg"}]}
    out = name_filming_only_cities({"regions": [region]}, PAYLOADS)
    assert filming_only_problems(CASES["pr_master_and_margarita"], out) == []


def test_only_a_filming_only_city_gets_the_sentence():
    for city, payloads in (("Moscow", PAYLOADS), ("St. Petersburg", [CONTEXT])):
        journey = {"cities": [{"name": city, "overview": "A city of the ball.", "stops": []}]}
        assert label_filming_only_stops(journey, payloads)["cities"][0]["overview"] == "A city of the ball."


def test_the_prompts_say_the_same_rule():
    prompts = load_prompts("v20")
    assert "run ONE search for its filming spots" in prompts.landmark_researcher
    assert "Do not run extra searches" not in prompts.landmark_researcher
    assert "Another stop in such a city claims nothing for the book" in prompts.trip_composer


def test_one_such_city_blocks_the_release(tmp_path, capsys):
    good = {"status": "ok", "research": None, "landmark_discovery": None, **_output("Moscow", match_type="literal")}
    for output, clean in ((good, 1.0), ({**good, **_output("St. Petersburg", match_type="literal")}, 0.0)):
        path = tmp_path / "outputs.json"
        path.write_text(json.dumps({"pr_master_and_margarita": output}))
        main(["--outputs", str(path), "--no-judge", "--books", "pr_master_and_margarita", "--output-dir", str(tmp_path)])
        summary = json.loads(max(tmp_path.glob("place_recall_2*.json")).read_text())
        assert summary["metrics"]["filming_only_clean"] == clean
        gate = {"metrics": {"route": {"recall_in_book": 1.0}, "filming_only_clean": clean}, "total": 1, "evaluated": 1,
                "research": "live"}
        assert release_verdict(gate) == (0 if clean else 1)
        for file in tmp_path.glob("place_recall_2*"):
            file.unlink()
    assert aggregate([{"filming_only_problems": None}]).get("filming_only_clean") is None


# --- the same name in another town (Codex on ai#401) ---------------------------------------------


def _station(label, city="Manchester", **place):
    return [{"primary_locations": ["London"]}, {"landmarks": [{
        "name": "Victoria Station", "city": city, "landmark_type": label,
        "connection": "The 2010 series was shot on its platforms.", **place}]}]


LONDON_STOP = _stop("Victoria Station", **{**CLAIM, "address": "Victoria Street, London, UK"})


def test_a_place_in_another_town_neither_labels_nor_weakens_its_namesake():
    assert _labeled(LONDON_STOP, "London", _station("filmed_only")) == LONDON_STOP
    # Nor does the book's London station make the filming place in Manchester a landmark.
    filmed = _stop("Victoria Station", type="filming_location", match_type="vibe", filming_scene="A platform scene.")
    assert _labeled(filmed, "Manchester", _station("in_book", city="London"))["type"] == "filming_location"


@pytest.mark.parametrize("town, address, place", [
    ("Manchester", "Hunts Bank", {}),
    # The journey files the stop under a bigger or a nearby town; an address names the place's own.
    ("Salford", "Hunts Bank, Manchester, UK", {}),
    ("Haworth", "Main Street", {"city": "Haworth, West Yorkshire"}),
    ("Alnwick", "The Castle", {"city": None, "region": "Alnwick, Northumberland"}),
    ("Ashland", "Rim Village, Crater Lake National Park", {"city": None, "region": "Crater Lake National Park"}),
    ("Leeds", "Station Road", {"city": "Goathland", "address": "Cow Wath Bank, Leeds"}),
    # Jørundgard in Kristin Lavransdatter (a paid run of 2026-12-26): no town, one shared village.
    ("Sel", "Nord-Sel, Sel, Norway", {"city": None, "region": "Gudbrandsdalen", "address": "Kristin Lavransdatters veg 4, Nord-Sel"}),
])
def test_the_same_town_in_any_of_its_spellings_still_fits(town, address, place):
    out = _labeled({**LONDON_STOP, "address": address}, town, _station("filmed_only", **place))
    assert (out["type"], out["match_type"]) == ("filming_location", "vibe")


@pytest.mark.parametrize("country", ["UK", "England", "United Kingdom"])
@pytest.mark.parametrize("place", [{"city": "Manchester"}, {"city": None, "region": "Greater Manchester"}])
def test_a_shared_country_is_no_shared_town(place, country):
    stop = {**LONDON_STOP, "address": f"Victoria Street, London, {country}"}
    research = _station("filmed_only", **place, address=f"Hunts Bank, Manchester, {country}")
    assert _labeled(stop, "London", research) == stop


def test_a_films_labels_need_the_town_too():
    from core.guardrails.filming_places import mood_stops_to_keep, stops_shot_where_they_happen

    stops = [_stop("Victoria Station", screen_claim=None), _stop("Big Ben", screen_claim="set_here")]
    for town, found in (("London", []), ("Manchester", ["Victoria Station"])):
        journey = {"cities": [{"name": town, "stops": copy.deepcopy(stops)}]}
        assert [s["name"] for s in stops_shot_where_they_happen(journey, _station("filmed_and_set")[1])] == found
        assert [s["name"] for s in mood_stops_to_keep(journey, _station("mood_only")[1])] == found

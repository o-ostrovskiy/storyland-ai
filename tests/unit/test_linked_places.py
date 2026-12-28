"""Places linked to a film or a series: what inspired it, a museum about it (storyland-ai-private#140)."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from google.genai import types

from agents.prompts import load_prompts
from agents.work_prompts import SCREEN_PROMPT_VERSION, for_kind
from core.events import ItineraryReady
from core.extraction import extract_expansion_from_state, extract_itinerary_from_response, validate_trip_itinerary
from core.guardrails.linked_places import _about_the_creators_life
from core.research_places import build_places
from core.session_state import SessionStateAccessor, SessionStateKeys as Keys
from core.reliable_sources import reliable_name
from core.route_backfill import _fold
from core.source_links import keep_sourced_linked_stops
from evaluation.tools.run_screen_eval import HARD_METRICS, load_cases
from evaluation.tools.screen_scorers import LINKED_PLACES_SOURCED, score_case
from models.research import PlaceEntity, ResearchSource
from models.work import WorkRef
from tests.unit import test_research_store as world
from tests.unit.test_research_store import _finding
from tests.unit.test_side_flow_cache import FlowDesk, _stop, errors, job_of, ready

WORK = WorkRef(kind="film", title="Forrest Gump", creator="Robert Zemeckis", year=1994)
NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)
V6, V7 = (json.loads(Path(f"agents/prompts/screen_{v}.json").read_text(encoding="utf-8")) for v in ("v6", "v7"))
CONTEXT = {"story_locations": ["Savannah, Georgia, USA"], "filming_locations": ["Savannah, Georgia, USA"],
           "is_fictional_world": False, "time_period": "1981"}
SQUARE = {"name": "Chippewa Square", "city": "Savannah", "connection": "Forrest waits for a bus here.", "landmark_type": "filmed_and_set"}
MUSEUM = {"name": "Savannah History Museum", "city": "Savannah", "landmark_type": "fan_place",
          "connection": "Visitors see one of the benches used in the film. (The Atlanta Journal-Constitution)"}


# --- the prompt --------------------------------------------------------------------------------


def test_three_agents_changed_and_books_read_none_of_it():
    changed = {(p, n) for p in ("replace", "append") for n in V6[p] if V6[p][n] != V7[p][n]}
    assert changed == {("replace", "landmark_researcher"), ("replace", "landmark_formatter"), ("append", "trip_composer")}
    assert SCREEN_PROMPT_VERSION == "screen_v7" and for_kind("book") is load_prompts()


@pytest.mark.parametrize("kind", ["film", "series"])
def test_the_label_goes_from_the_researcher_to_the_composer(kind):
    prompts = for_kind(kind)
    assert "- INSPIRED:" in prompts.landmark_researcher and "- FAN_PLACE:" in prompts.landmark_researcher
    assert '"inspired", "fan_place"' in prompts.landmark_formatter
    assert 'screen_claim "linked"' in prompts.trip_composer and "At most 2 in the whole journey" in prompts.trip_composer
    # The three texts that said "two kinds of stop" now know the third.
    assert '"filmed_here", "set_here" or "linked"' in prompts.trip_composer
    assert "third kind of stop" not in prompts.trip_composer


# --- the claim comes from the research ----------------------------------------------------------


def _composed(*marks, unverified=(), sites=(), kind="film", creator="Robert Zemeckis", flow="compose", stops=None, **stop):
    museum = _stop(stop.pop("name", MUSEUM["name"]), **{"address": "303 Martin Luther King Jr. Blvd, Savannah, Georgia",
        "type": "museum", "reason": "The museum displays one of the benches used in the film.", "book_hook": "One of Forrest's benches",
        "screen_claim": "linked", "match_type": "vibe", "grounding_source": "The Atlanta Journal-Constitution", **stop})
    square = _stop(SQUARE["name"], address="Chippewa Square, Savannah, Georgia", screen_claim="filmed_here", match_type="vibe",
                   filming_scene="Forrest tells his story on the bench.")
    state = SessionStateAccessor({
        Keys.WORK_KIND: kind, Keys.AUTHOR: creator, Keys.BOOK_CONTEXT: CONTEXT, Keys.LANDMARK_DISCOVERY: {"landmarks": [SQUARE, *marks]},
        Keys.AUTHOR_SITES: {"author_sites": list(sites)}, Keys.UNVERIFIED_DISCOVERY: list(unverified),
        Keys.COMPOSER_ENVELOPE: {"itinerary": {"cities": [{
            "name": "Savannah", "country": "United States", "days_suggested": 1, "overview": "o", "stops": stops or [square, museum]}],
            "summary_text": "s"}, "suggestions": []}})
    return extract_itinerary_from_response(None, state, flow=flow)[0]


def _museum(itinerary):
    return next((s for c in itinerary["cities"] for s in c["stops"] if s["name"].startswith(MUSEUM["name"])), None)


@pytest.mark.parametrize("label", ["fan_place", "inspired", "Fan place"])
def test_a_linked_place_stays_with_its_kind_and_claims_nothing_else(label):
    stop = _museum(_composed({**MUSEUM, "landmark_type": label}, filming_scene="A scene.", type="filming_location"))
    assert (stop["screen_claim"], stop["link_kind"], stop["link_work"]) == ("linked", label.lower().replace(" ", "_"), "film")
    assert _museum(_composed(MUSEUM, kind="series"))["link_work"] == "series"
    assert (stop["match_type"], stop["filming_scene"]) == ("vibe", None)
    assert stop["type"] in ("museum", "landmark")
    assert (stop["grounding_source"], stop["source_name"]) == (None, "The Atlanta Journal-Constitution")
    assert stop["book_hook"] == "One of Forrest's benches"


@pytest.mark.parametrize("claim, match, scene", [("filmed_here", "vibe", None), ("set_here", "vibe", None), (None, "vibe", None)])
def test_the_research_corrects_the_composer(claim, match, scene):
    assert _museum(_composed(MUSEUM, screen_claim=claim, match_type=match, filming_scene=scene))["screen_claim"] == "linked"


@pytest.mark.parametrize("marks, more", [
    ((), {}),  # the composer's own idea
    (({**MUSEUM, "name": "Telfair Museums"},), {}),  # the label is another place's
    (({**MUSEUM, "city": "Atlanta"},), {"address": None}),  # a museum of that name elsewhere
    ((MUSEUM,), {"unverified": (Keys.LANDMARK_DISCOVERY,)}),  # nobody searched
    ((MUSEUM,), {"reason": "Zemeckis lived in this building while he wrote the script."}),
    (({**MUSEUM, "connection": "The childhood home of director Robert Zemeckis."},), {}),
    (({**MUSEUM, "name": "Zemeckis's Studio"},), {"name": "Zemeckis's Studio"}),
    ((MUSEUM,), {"reason": "The bus scenes were filmed in this hall."}),  # no research says so
], ids=["no label", "another place", "another town", "no search", "he lived here", "his home", "his studio", "says filmed"])
def test_a_stop_that_the_research_does_not_link_goes(marks, more):
    itinerary = _composed(*marks, **more)
    assert _museum(itinerary) is None and [s["name"] for s in itinerary["cities"][0]["stops"]] == ["Chippewa Square"]


def test_a_place_where_scenes_were_shot_is_filmed_here():
    filmed = {**MUSEUM, "landmark_type": "filmed", "connection": "The bus station scene was shot in the old depot."}
    stop = _museum(_composed(MUSEUM, filmed))
    assert (stop["screen_claim"], stop["filming_scene"]) == ("filmed_here", filmed["connection"])
    studio = {"name": MUSEUM["name"], "type": "studio_tour", "city": "Savannah"}
    assert _museum(_composed(MUSEUM, sites=[studio], filming_scene="The hall scenes."))["screen_claim"] == "filmed_here"
    # The story place of a mixed answer is not taken away either.
    both = _composed(MUSEUM, {**MUSEUM, "landmark_type": "set"}, screen_claim="set_here", match_type="literal",
                     grounding_source="Chippewa Square and Savannah History Museum")
    assert _museum(both)["screen_claim"] != "linked"


def test_the_live_run_of_2026_12_27():
    """Friends: the research writes the trade mark, the composer does not. The Grand Budapest Hotel: the
    composer left the source's name out."""
    shown = "The FRIENDS Experience: The One in New York City"
    mark = {"name": "The FRIENDS™ Experience: The One in New York City", "city": "Savannah", "landmark_type": "fan_place",
            "connection": "A permanent exhibition with show costumes and original props. (NYC Tourism + Conventions)"}
    itinerary = _composed(mark, name=shown, kind="series", grounding_source=None)
    stop = next(s for s in itinerary["cities"][0]["stops"] if s["name"] == shown)
    assert (stop["screen_claim"], stop["source_name"]) == ("linked", "NYC Tourism + Conventions")
    (kept,) = _after(itinerary | {"cities": [{**itinerary["cities"][0], "stops": [stop]}]}, _place(mark["name"], ("iloveny.com", "https://r/ny")))
    assert kept["source_name"] == "I LOVE NY"
    hotel = {**MUSEUM, "landmark_type": "inspired", "connection": "The designer cited it as the inspiration. (National Geographic)"}
    stop = _museum(_composed(hotel, grounding_source=None))
    (kept,) = _after({"cities": [{"name": "Savannah", "days_suggested": 1, "stops": [stop]}]},
                     _place(MUSEUM["name"], ("nationalgeographic.com", "https://r/ng"), role="inspired"))
    assert kept["source_name"] == "National Geographic"


def test_a_stop_with_its_own_evidence_keeps_its_claim():
    """The research calls the museum a fan place only, and the composer names the scene that was shot there."""
    assert _museum(_composed(MUSEUM, screen_claim="filmed_here", filming_scene="The bus scene."))["screen_claim"] == "filmed_here"


def test_a_museum_does_not_take_the_claim_of_a_place_with_a_shorter_name():
    stops = [_stop("Savannah History", screen_claim="filmed_here", match_type="vibe", filming_scene=None),
             _stop("Chippewa Square", screen_claim="filmed_here", match_type="vibe", filming_scene="A scene.")]
    assert all(s["screen_claim"] == "filmed_here" for s in _composed(MUSEUM, stops=stops)["cities"][0]["stops"])


def test_one_building_keeps_the_filmed_claim():
    """The museum stands first and shares its address with a filmed spot: one stop, "Filmed here"."""
    address = "303 Martin Luther King Jr. Blvd, Savannah, Georgia"
    stops = [_stop(MUSEUM["name"], address=address, screen_claim="linked", match_type="vibe"),
             _stop("Chippewa Square", address=address, screen_claim="filmed_here", match_type="vibe", filming_scene="A scene.")]
    (only,) = _composed(MUSEUM, stops=stops)["cities"][0]["stops"]
    assert only["screen_claim"] == "filmed_here"


def test_a_linked_place_does_not_make_room_for_a_mood_place():
    mood = {"name": "Canal Walk", "city": "Savannah", "connection": "Mood.", "landmark_type": "mood_only"}
    stops = [_stop(MUSEUM["name"], screen_claim="linked", match_type="vibe"), _stop("Canal Walk", screen_claim=None, match_type="vibe")]
    assert [s["name"] for s in _composed(MUSEUM, mood, stops=stops)["cities"][0]["stops"]] == [MUSEUM["name"]]


def test_a_book_an_outing_and_an_expansion_link_nothing():
    assert _museum(_composed(MUSEUM, kind="book"))["screen_claim"] is None
    assert _museum(_composed(MUSEUM, flow="local_atmosphere"))["screen_claim"] is None
    state = SessionStateAccessor({Keys.WORK_KIND: "film", Keys.LAST_EXPANSION: {
        "parent_city": "Savannah", "places": [_stop("A cafe", screen_claim="linked", match_type="vibe")], "suggestions": []}})
    (place,) = extract_expansion_from_state(state)["places"]
    assert place["screen_claim"] is None


@pytest.mark.parametrize("text, creator, life", [
    ("Wes Anderson's house stands on this street.", "Wes Anderson", True),
    ("The office of director Bong Joon-ho.", "Bong Joon-ho", True),
    ("Hayao Miyazaki grew up here.", "Hayao Miyazaki", True),
    ("The house where the showrunner once lived.", "A B", True),
    ("The street where Lee Jung-hyo worked.", "Park Ji-eun, Lee Jung-hyo", True),
    ("Hitchcock modeled the Bates house on this one.", "Alfred Hitchcock", False),
    ("Production designer Adam Stockhausen thinks this hotel had the most influence.", "Wes Anderson", False),
    ("The house where the family in the story lived.", "Robert Wise", False),
])
def test_the_creators_own_places(text, creator, life):
    assert _about_the_creators_life(creator, text) is life


# --- the source ----------------------------------------------------------------------------------

AJC = ("ajc.com", "https://r/ajc")


def _place(name, *pages, city="Savannah", role="fan_place", found_at="2026-12-20T10:00:00Z"):
    return PlaceEntity(id=name, finding_key="f", work_id="w", work_kind="film", work_title="Forrest Gump", work_creator="Robert Zemeckis",
                       name=name, kind="landmark", role=role, label=role, city=city, agent="landmark_researcher", model="m",
                       sources=[ResearchSource(title=t, uri=u) for t, u in pages], found_at=found_at)


def _linked(*names, said="The Atlanta Journal-Constitution", city="Savannah", **fields):
    return {"cities": [{"name": city, "country": "United States", "days_suggested": 1, "stops": [
        {"name": n, "screen_claim": "linked", "match_type": "vibe", "grounding_source": None, "source_name": said, "link_kind": "fan_place", **fields} for n in names]}],
        "headline": f"A journey across Beaufort and {city}", "summary_text": "s"}


def _after(journey, *places):
    return [s for c in keep_sourced_linked_stops(journey, places, 30, now=NOW)["cities"] for s in c["stops"]]


def test_the_stop_gets_its_page_and_the_publishers_name():
    (stop,) = _after(_linked("Savannah History Museum"), _place("Savannah History Museum", AJC))
    assert (stop["grounding_source"], stop["source_name"]) == ("https://r/ajc", "The Atlanta Journal-Constitution")


def test_the_page_of_the_named_source_comes_first():
    (stop,) = _after(_linked("Museum"), _place("Museum", ("exploregeorgia.org", "https://r/ga"), AJC))
    assert stop["grounding_source"] == "https://r/ajc"


@pytest.mark.parametrize("domain, place, said, printed", [
    ("nationalgeographic.com", "Grandhotel Pupp", None, "National Geographic"),
    ("en.wikipedia.org", "Museum", None, "Wikipedia"), ("nytimes.com", "Museum", "Time", "The New York Times"),
    ("friendstheexperience.com", "The FRIENDS Experience", None, "The FRIENDS Experience"),  # its own site
    ("friendstheexperience.com", "The FRIENDS Experience: The One in New York City", "The FRIENDS Experience Official Site", "The FRIENDS Experience"),
    ("visitsavannah.com", "Museum", "The Guardian", "Visit Savannah"),  # never the name of another source
    ("savannahhistorymuseum.blogspot.com", "Savannah History Museum", None, None), ("shm.blogspot.com", "Savannah History Museum", None, None),
    ("savannahhistorymuseum.co.uk", "Savannah History Museum", None, "Savannah History Museum"),
    ("shop.savannahhistorymuseum.org", "Savannah History Museum", None, "Savannah History Museum"), ("shm.org", "Savannah History Museum", None, None),
    ("mytourismblog.com", "Museum", "Tourism Board", None), ("tourism.blogspot.com", "Museum", None, None),
    ("visitmovieplaces.com", "Museum", None, None), ("evil.ac", "Museum", None, None),
    ("loc.gov", "Museum", None, "loc.gov"), ("history.ox.ac.uk", "Museum", None, "history.ox.ac.uk"),
    # What the live runs of 2026-12-27 brought back, and no proof.
    ("pelliter.com", "The FRIENDS Experience", "Pelliter", None), ("babelo.io", "Savannah History Museum", "Babelo", None),
    ("theveryplace.com", "Grandhotel Pupp", "The Very Place", None), ("ryo.co", "The FRIENDS Experience", None, None),
    ("reddit.com", "Museum", "Reddit", None), ("notnytimes.com", "Museum", None, None), ("visit.example.com", "Museum", None, None),
])
def test_only_a_reliable_site_is_proof_and_it_keeps_its_own_name(domain, place, said, printed):
    assert reliable_name(domain, place, said, _fold) == printed


@pytest.mark.parametrize("places", [
    (), (_place("Museum"),), (_place("Another museum", AJC),), (_place("Museum", AJC, city="Atlanta"),),
    (_place("Museum", ("reddit.com", "https://r/1"), ("gump.fandom.com", "https://r/2"), ("www.tripadvisor.com", "https://r/3")),),
    (_place("Museum", ("Where the film was shot", "https://vertexaisearch.cloud.google.com/r/1")),),
    (_place("Museum", ("Where the film was shot", "https://www.reddit.com/r/movies/1")),),
    (_place("Museum", AJC, role="inspired"),), (_place("Museum", AJC, role="in_work"),), (_place("Museum", AJC, found_at="2026-10-01T10:00:00Z"),),
    (_place("Museum", ("ajc.com", "javascript:alert(1)")),),
], ids=["nothing", "no page", "another place", "another town", "anyone can write it", "site not known", "a forum by its address", "the other kind of link", "not a linked place", "too old", "no web address"])
def test_a_stop_without_a_reliable_page_goes(places):
    assert _after(_linked("Museum"), *places) == []


def test_at_most_two_in_a_journey():
    names = ["One museum", "Two hotel", "Three hall"]
    assert [s["name"] for s in _after(_linked(*names), *(_place(n, AJC) for n in names))] == names[:2]


def test_a_place_outside_the_town_is_known_by_its_address():
    journey = _linked("Museum", city="Beaufort", address="1 Main St, Savannah, Georgia")
    assert len(_after(journey, _place("Museum", AJC))) == 1


def test_an_emptied_town_leaves_the_journey_and_other_stops_stay_as_they_are():
    journey = _linked("Museum")
    filmed = {"name": "Bridge", "screen_claim": "filmed_here", "match_type": "vibe", "grounding_source": None}
    journey["cities"].append({"name": "Beaufort", "country": "United States", "days_suggested": 1, "stops": [dict(filmed)]})
    after = keep_sourced_linked_stops(journey, [], 30, now=NOW)
    assert [(c["name"], c["stops"]) for c in after["cities"]] == [("Beaufort", [filmed])]
    assert "Savannah" not in after["headline"]


def test_the_labels_are_saved_with_the_place():
    marks = {"landmarks": [MUSEUM, {**MUSEUM, "name": "Hotel", "landmark_type": "inspired"}]}
    places = build_places(WorkRef(kind="film", title="Forrest Gump", creator="Robert Zemeckis", year=1994),
                          {"landmark_researcher": _finding("landmark_researcher")}, {"landmark_researcher": marks})
    assert {p.role for p in places} == {"fan_place", "inspired"}


# --- through discover() and compose() --------------------------------------------------------------


def _desk(monkeypatch, title="ajc.com", **config):
    desk = FlowDesk(monkeypatch, **{"research_store_enabled": True, **config})
    desk.prompts = for_kind("film")
    lines = ["Chippewa Square | Savannah | FILMED_AND_SET | Forrest waits for a bus here.",
             "Savannah History Museum | Savannah | FAN_PLACE | A bench from the film."]
    desk.answers["landmark_researcher"] = "\n".join(lines)
    desk.answers["landmark_formatter"] = {"landmarks": [SQUARE, MUSEUM]}
    desk.answers["book_context_formatter"] = CONTEXT
    desk.answers["city_formatter"] = {"cities": [{"name": "Savannah", "country": "United States", "relevance": "The bench scenes."}]}
    desk.answers["region_analyzer"] = {"regions": [{
        "region_id": 1, "region_name": "Savannah, Georgia", "cities": [{"name": "Savannah", "country": "United States"}],
        "estimated_days": 1, "travel_note": "On foot.", "highlights": "The bench."}], "analysis_note": ""}
    city = desk.answers["trip_composer"]["itinerary"]["cities"][0]
    city.update(name="Savannah", country="United States", stops=[
        _stop("Chippewa Square", screen_claim="filmed_here", match_type="vibe", filming_scene="Forrest waits for a bus."),
        _stop("Savannah History Museum", type="museum", screen_claim="linked", match_type="vibe", book_hook="One of Forrest's benches",
              reason="The museum displays one of the benches used in the film.", grounding_source="The Atlanta Journal-Constitution")])
    real = world._answer

    def answer(text, searched=True, **fields):
        response = real(text, searched=searched, **fields)
        if text == desk.answers["landmark_researcher"]:
            cut = len(lines[0])
            response.grounding_metadata.grounding_chunks = [
                types.GroundingChunk(web=types.GroundingChunkWeb(title=t, uri=u)) for t, u in (("imdb.com", "https://r/imdb"), (title, "https://r/ajc"))]
            response.grounding_metadata.grounding_supports = [
                types.GroundingSupport(segment=types.Segment(start_index=a, end_index=b), grounding_chunk_indices=[i])
                for a, b, i in ((0, cut, 0), (cut + 1, len(text), 1))]
        return response

    monkeypatch.setattr(world, "_answer", answer)
    return desk


async def _stops_of(desk):
    events, _ = await desk.run("discover", "Forrest Gump", "Robert Zemeckis", work=WORK)
    events, _ = await desk.run("compose", job_of(events), [1])
    assert not errors(events), errors(events)
    return {s["name"]: s for c in ready(events, ItineraryReady).itinerary["cities"] for s in c["stops"]}


async def test_a_reader_gets_the_museum_with_its_source(monkeypatch):
    desk = _desk(monkeypatch)
    for _ in ("fresh", "saved"):
        stop = (await _stops_of(desk))["Savannah History Museum"]
        assert (stop["screen_claim"], stop["link_kind"], stop["grounding_source"], stop["source_name"]) == (
            "linked", "fan_place", "https://r/ajc", "The Atlanta Journal-Constitution")


@pytest.mark.parametrize("title, config", [("reddit.com", {}), ("ajc.com", {"research_store_enabled": False}), ("ajc.com", {"source_link_max_age_days": 0})])
async def test_with_no_page_the_museum_goes_and_the_journey_stays(monkeypatch, title, config):
    assert list(await _stops_of(_desk(monkeypatch, title, **config))) == ["Chippewa Square"]


def test_a_second_validation_keeps_what_code_wrote():
    """An expansion validates the journey again before it is saved. Nothing is added to another stop."""
    journey = _composed(MUSEUM)
    square, museum = validate_trip_itinerary(journey)["cities"][0]["stops"]
    assert (museum["link_kind"], museum["link_work"], museum["source_name"]) == ("fan_place", "film", "The Atlanta Journal-Constitution")
    assert not {"link_kind", "link_work", "source_name"} & square.keys()
    square = {**journey["cities"][0]["stops"][0], "source_name": "Made up"}
    assert "source_name" not in validate_trip_itinerary({**journey, "cities": [{**journey["cities"][0], "stops": [square]}]})["cities"][0]["stops"][0]


async def test_a_removed_town_takes_its_suggestion_with_it(monkeypatch):
    """The town's only stop was the museum: a chip for it would add places to another town (Codex on ai#412)."""
    desk = _desk(monkeypatch, "reddit.com")
    towns = [{"name": n, "country": "United States"} for n in ("Savannah", "Statesboro")]
    desk.answers["landmark_formatter"] = {"landmarks": [SQUARE, {**MUSEUM, "city": "Statesboro"}]}
    desk.answers["city_formatter"] = {"cities": [{**t, "relevance": "The bench scenes."} for t in towns]}
    desk.answers["region_analyzer"]["regions"][0]["cities"] = towns
    journey = desk.answers["trip_composer"]["itinerary"]
    square, museum = journey["cities"][0]["stops"]
    journey["cities"] = [{**journey["cities"][0], **t, "stops": [s]} for t, s in zip(towns, (square, museum))]
    desk.answers["trip_composer"]["suggestions"] = [
        {"id": n, "label": f"Eat in {n}", "action_prompt": f"Find restaurants in {n}"} for n in ("Savannah", "Statesboro")]
    events, _ = await desk.run("discover", "Forrest Gump", "Robert Zemeckis", work=WORK)
    events, _ = await desk.run("compose", job_of(events), [1])
    result = ready(events, ItineraryReady)
    assert [c["name"] for c in result.itinerary["cities"]] == ["Savannah"]
    assert [s["label"] for s in result.suggestions] == ["Eat in Savannah"]


async def test_a_broken_store_costs_the_museum_and_not_the_journey(monkeypatch):
    desk = _desk(monkeypatch)

    async def broken(*_args):
        raise RuntimeError("bug")

    monkeypatch.setattr(desk.executor._research_store, "places", broken)
    assert list(await _stops_of(desk)) == ["Chippewa Square"]


# --- the paid eval can see them --------------------------------------------------------------------


@pytest.mark.parametrize("change, count, value", [
    ({}, 1, 1.0), ({}, 2, 1.0), ({}, 3, 0.0), ({}, 0, 1.0), ({"grounding_source": None}, 1, 0.0), ({"source_name": ""}, 1, 0.0),
    ({"link_kind": None}, 1, 0.0), ({"name": "Chippewa Square"}, 1, 0.0),
])
def test_the_eval_checks_every_linked_stop(change, count, value):
    stop = {"name": "Museum", "screen_claim": "linked", "link_kind": "fan_place", "source_name": "ajc.com", "grounding_source": "https://r/ajc", **change}
    bridge = {"name": "Bridge", "screen_claim": "filmed_here", "filming_scene": "A scene."}
    expected = next(c for c in load_cases("evaluation/screen_linked_v1.evalset.json") if c["eval_id"] == "linked_forrest_gump")["expected_output"]
    scored = score_case({"itinerary": {"cities": [{"name": "Savannah", "country": "USA", "stops": [bridge, *[dict(stop)] * count]}]}, "screen_context": {}}, expected)
    assert (scored[LINKED_PLACES_SOURCED], scored["n_linked"]) == (value, count)
    assert scored["pass"] is (value == 1.0)
    assert LINKED_PLACES_SOURCED in HARD_METRICS

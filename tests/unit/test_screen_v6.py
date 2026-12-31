"""Film overlay screen_v6: every sourced place, a label for both claims, neighborhoods, region names
(storyland-ai-private#113, #129, #140)."""

import json
from pathlib import Path

import pytest

from agents.prompts import load_prompts
from agents.work_prompts import SCREEN_PROMPT_VERSION, for_kind, screen_prompt_hash
from core.events import RegionsReady
from core.extraction import extract_itinerary_from_response
from core.guardrails.region_names import name_film_regions_after_towns
from core.research_places import build_places
from core.session_state import SessionStateAccessor, SessionStateKeys as Keys
from evaluation.tools.run_screen_eval import load_cases
from evaluation.tools.screen_scorers import score_case
from models.work import WorkRef
from tests.unit.test_research_store import _finding
from tests.unit.test_side_flow_cache import FlowDesk, _stop, ready

V5, V6 = (json.loads(Path(f"agents/prompts/screen_{v}.json").read_text(encoding="utf-8")) for v in ("v5", "v6"))
FILM = WorkRef(kind="film", title="Amélie", creator="Jean-Pierre Jeunet", year=2001)


# --- the prompt ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["film", "series"])
def test_the_landmark_researcher_has_no_target_number(kind):
    text = for_kind(kind).landmark_researcher
    assert SCREEN_PROMPT_VERSION in ("screen_v6", "screen_v7")
    assert "3-5" not in text and "GOAL:" not in text and "suggested for atmosphere" not in text
    assert "EVERY filming spot" in text and "EVERY real place where its story happens" in text
    # Atmosphere follows the book prompt's rule.
    assert "fewer than 3 FILMED, SET or FILMED_AND_SET places, at most 2 for that city, label it MOOD_ONLY" in text
    # What screen_v4 brought stays.
    assert "SETTING CITIES NEED THEIR OWN SPOTS" in text and "ONLY THIS FILM OR SERIES" in text
    assert "with the neighborhood or district when the place has one" in text


def test_only_four_agents_changed_and_books_read_none_of_it():
    changed = {(p, n) for p in ("replace", "append") for n in V5[p] if V5[p][n] != V6[p][n]}
    assert changed == {("replace", "landmark_researcher"), ("replace", "landmark_formatter"),
                       ("append", "trip_composer"), ("append", "region_analyzer")}
    assert {p: V5[p].keys() for p in ("replace", "append")} == {p: V6[p].keys() for p in ("replace", "append")}
    assert for_kind("book") is load_prompts()


def test_the_hash_in_the_trace_moves():
    import hashlib

    assert screen_prompt_hash() != hashlib.sha1(Path("agents/prompts/screen_v5.json").read_bytes()).hexdigest()[:12]


def test_the_label_goes_from_the_researcher_to_the_composer():
    prompts = for_kind("film")
    assert "- FILMED_AND_SET:" in prompts.landmark_researcher
    assert '"filmed_and_set", "filmed", "set", ' in prompts.landmark_formatter
    assert 'Never turn "filmed_and_set" into "filmed"' in prompts.landmark_formatter
    assert 'landmark_type "filmed_and_set", a real setting also used for filming) is ALWAYS "set_here"' in prompts.trip_composer
    assert "address: with the neighborhood or district before the city when the place has one" in prompts.trip_composer
    assert "Step 2c is for books only" in prompts.trip_composer


# --- Amélie (ai-private#129) -------------------------------------------------------------------

CONTEXT = {"story_locations": ["Montmartre, Paris, France"], "filming_locations": ["Paris, France"],
           "is_fictional_world": False, "time_period": "1997"}
CAFE = {"name": "Café des Deux Moulins", "city": "Paris", "address": "15 Rue Lepic, Montmartre",
        "connection": "Amélie works here as a waitress; the scenes were shot in the café.", "landmark_type": "filmed_and_set"}


def _composed(landmark, unverified=(), **stop):
    stop = _stop(CAFE["name"], address="15 Rue Lepic, Montmartre, Paris, France", **{
        "reason": "Amélie works here as a waitress, and the café scenes were filmed in this room.",
        "screen_claim": "set_here", "match_type": "literal", "grounding_source": "The café scenes", **stop})
    state = SessionStateAccessor({
        Keys.WORK_KIND: "film", Keys.BOOK_CONTEXT: CONTEXT, Keys.LANDMARK_DISCOVERY: {"landmarks": [landmark]},
        Keys.UNVERIFIED_DISCOVERY: list(unverified), Keys.COMPOSER_ENVELOPE: {"itinerary": {"cities": [{
            "name": "Paris", "country": "France", "days_suggested": 1, "overview": "o", "stops": [stop]}],
            "summary_text": "s"}, "suggestions": []}})
    return extract_itinerary_from_response(None, state)[0]


def test_the_cafe_where_amelie_works_keeps_both_claims():
    itinerary = _composed(CAFE)
    (stop,) = itinerary["cities"][0]["stops"]
    assert (stop["screen_claim"], stop["match_type"]) == ("set_here", "literal")
    assert stop["filming_scene"], "and the page can say that it was filmed there"
    expected = next(c for c in load_cases() if c["eval_id"] == "screen_amelie")["expected_output"]
    scored = score_case({"itinerary": itinerary, "screen_context": {}}, expected)
    assert scored["named_claims"] == 1.0 and scored["pass"], scored


@pytest.mark.parametrize("landmark, unverified", [
    ({**CAFE, "landmark_type": "filmed"}, ()),  # it stood in for another place
    ({**CAFE, "name": "Notre-Dame"}, ()),  # the label is another place's
    (CAFE, (Keys.LANDMARK_DISCOVERY,)),  # nobody searched
])
def test_any_other_stop_described_as_filming_is_still_filmed_here(landmark, unverified):
    stops = [s for c in _composed(landmark, unverified)["cities"] for s in c["stops"]]
    assert all(s["screen_claim"] == "filmed_here" for s in stops)


def test_the_new_labels_are_saved_as_places_of_the_work():
    places = build_places(FILM, {"landmark_researcher": _finding("landmark_researcher")},
                          {"landmark_researcher": {"landmarks": [CAFE, {**CAFE, "name": "Square", "landmark_type": "mood_only"}]}})
    assert {(p.role, p.label) for p in places} == {("in_work", "filmed_and_set"), ("mood_only", "mood_only")}


# --- region names (ai-private#140) ----------------------------------------------------------------


def _region(name, *towns, country="Tunisia"):
    return {"region_id": 1, "region_name": name, "cities": [{"name": t, "country": country} for t in towns]}


@pytest.mark.parametrize("region, name", [
    (_region("Tunisia Desert Sites", "Ajim", "Tozeur"), "Ajim and Tozeur, Tunisia"),
    (_region("Italian Filming Sites", "Caserta", country="Italy"), "Caserta, Italy"),
    (_region("Filming Locations in Morocco", "Ouarzazate", country="Morocco"), "Ouarzazate, Morocco"),
    (_region("Story Settings (France)", "Paris", country="France"), "Paris, France"),
])
def test_a_category_becomes_the_towns(region, name):
    analysis = {"regions": [region]}
    assert name_film_regions_after_towns(analysis)["regions"][0]["region_name"] == name
    assert analysis["regions"][0] is region and region["region_name"] != name


@pytest.mark.parametrize("region", [
    _region("Tozeur and the Chott el Djerid, Tunisia", "Tozeur"), _region("Lake Como, Italy", "Como"),
    _region("Historic Sites of Boston", "Boston"), _region("Studio City, California", "Los Angeles"),
    _region("Filming Sites"), _region(None, "Ajim"), "not a region",
])
def test_a_place_name_stays(region):
    analysis = {"regions": [region]}
    assert name_film_regions_after_towns(analysis) is analysis


@pytest.mark.parametrize("kind, name", [("film", "Dublin, Ireland"), ("book", "Irish Filming Sites")])
async def test_only_a_films_regions_are_renamed_fresh_and_saved(monkeypatch, kind, name):
    desk = FlowDesk(monkeypatch)
    desk.answers["region_analyzer"]["regions"][0].update(
        region_name="Irish Filming Sites", cities=[{"name": "Dublin", "country": "Ireland"}])
    extra = {}
    if kind == "film":
        desk.answers["book_context_formatter"] = {**CONTEXT, "story_locations": ["Dublin, Ireland"], "filming_locations": ["Dublin, Ireland"]}
        extra = {"work": WorkRef(kind="film", title="Once", creator="John Carney", year=2007)}
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Once", "John Carney", **extra) if extra else await desk.run("discover", "Ulysses", "James Joyce")
        assert ready(events, RegionsReady).regions[0]["region_name"] == name


# --- the review of 2026-12-26 ---------------------------------------------------------------------


def test_the_film_texts_do_not_contradict_each_other():
    film = for_kind("film")
    # A mood place: the researcher, the composer and the code follow card 113's one rule.
    assert "A \"mood_only\" place may be a stop only in a city with fewer than 3 stops" in film.trip_composer
    assert "place included, does not belong" not in film.trip_composer
    # A village or a park has no district, and an invented one misplaces the pin.
    for text in (film.trip_composer, film.landmark_researcher):
        assert "when the place has one" in text and "always the neighborhood" not in text and "always with the neighborhood" not in text
    # Films keep the type that v20 limits for books.
    assert '"filming_location" is an ordinary type here' in film.trip_composer


def _film_city(claimed, moods, label="mood_only", unverified=()):
    stops = [_stop(f"Place {n}", screen_claim="filmed_here", match_type="vibe", filming_scene="A scene.") for n in range(claimed)]
    names = ["Rue Cremieux", "Canal Walk", "Old Arcade"][:moods]
    stops += [_stop(n, screen_claim=None, match_type="vibe", book_hook="A quiet street.") for n in names]
    marks = [{"name": n, "city": "Paris", "connection": "Mood.", "landmark_type": label} for n in names]
    state = SessionStateAccessor({
        Keys.WORK_KIND: "film", Keys.BOOK_CONTEXT: CONTEXT, Keys.LANDMARK_DISCOVERY: {"landmarks": marks},
        Keys.UNVERIFIED_DISCOVERY: list(unverified), Keys.COMPOSER_ENVELOPE: {"itinerary": {"cities": [{
            "name": "Paris", "country": "France", "days_suggested": 1, "overview": "o", "stops": stops}],
            "summary_text": "s"}, "suggestions": []}})
    cities = extract_itinerary_from_response(None, state)[0]["cities"]
    return [s["name"] for c in cities for s in c["stops"] if not s["name"].startswith("Place")]


@pytest.mark.parametrize("claimed, moods, kept", [
    (1, 1, 1), (2, 2, 2), (2, 3, 2),  # at most two, and only while the city is thin
    (3, 1, 0), (0, 1, 0),  # enough sourced places; none at all
])
def test_a_mood_place_stays_only_in_a_thin_city(claimed, moods, kept):
    assert len(_film_city(claimed, moods)) == kept


def test_a_mood_place_needs_the_label_of_a_researcher_that_searched():
    assert _film_city(1, 1, label="set") == []
    assert _film_city(1, 1, unverified=(Keys.LANDMARK_DISCOVERY,)) == []

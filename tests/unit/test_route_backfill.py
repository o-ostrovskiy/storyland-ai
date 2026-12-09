"""The route keeps every in-book place discovery found (storyland-ai-private#108).

Measured 2026-12-08 (card #110 breakdown, 7 books): 25 of 26 in-book places
lost on the way to the route were dropped by the composer from cities it was
composing, against prompt v9's own rule. ``core/route_backfill.py`` puts them
back in code. These tests pin what it adds, what it must not add twice, the
day re-balance, and that it never touches the composer's other stops.
"""

import copy

import pytest

from core.extraction import extract_itinerary_from_response
from core.route_backfill import BACKFILL_SOURCE, backfill_book_places, names_match
from core.session_state import SessionStateAccessor, SessionStateKeys
from models.itinerary import ComposerEnvelope


def _lm(name, kind="in_book", city="Barcelona", address=None, connection=None):
    return {
        "name": name, "city": city, "address": address, "landmark_type": kind,
        "connection": connection or f"Where Daniel goes in the scene at {name}.",
    }


def _stop(name, match_type="literal", reason="Where Daniel meets Clara."):
    return {
        "name": name, "type": "landmark", "reason": reason, "address": f"{name}, Barcelona",
        "time_of_day": "morning", "source": "composed", "match_type": match_type,
    }


_DISTINCT = ["Xampanyet", "Ateneu", "Felip Neri", "Roviralta", "Tibidabo", "Montcada", "Obach",
             "Mirlo", "Llucia", "Canuda", "Hospital Sever", "Arc Teatre", "Ribera", "Born",
             "Boqueria", "Liceu", "Palau Guell", "Ciutadella", "Pedralbes", "Sarria", "Gracia",
             "Vallvidrera", "Poblenou", "Raval", "Pedrera", "Batllo", "Sagrada", "Tetuan",
             "Urquinaona", "Barceloneta"]


def _itinerary(stops, days=2, city="Barcelona"):
    return {
        "cities": [{"name": city, "country": "Spain", "days_suggested": days,
                    "overview": "o", "stops": stops}],
        "summary_text": "s",
    }


# --------------------------------------------------------------------------
# What gets added
# --------------------------------------------------------------------------

def test_a_missing_in_book_place_is_added_from_the_discovery_record():
    itinerary = _itinerary([_stop("Plaça Reial")])
    landmarks = {"landmarks": [
        _lm("Plaça Reial"),
        _lm("El Xampanyet", address="Carrer de Montcada 22",
            connection="Daniel and Fermín meet here to plan their search for Julián Carax."),
    ]}
    out, count = backfill_book_places(itinerary, landmarks)
    assert count == 1
    added = out["cities"][0]["stops"][-1]
    assert added["name"] == "El Xampanyet"
    assert added["source"] == BACKFILL_SOURCE
    assert added["match_type"] == "literal"
    assert added["reason"] == "Daniel and Fermín meet here to plan their search for Julián Carax."
    assert added["address"] == "Carrer de Montcada 22, Barcelona"
    assert added["book_hook"] == "Daniel and Fermín meet here to plan their search for Julián Carax."
    # A backfilled stop is a valid CityStop on the composer envelope.
    ComposerEnvelope.model_validate({"itinerary": out, "suggestions": []})


@pytest.mark.parametrize("connection, hook", [
    ("Victor Hugo places the street urchin Gavroche living inside the colossal, hollow plaster model of the Elephant of the Bastille.", None),
    ("Rezia tries to distract Septimus from his hallucinations in the park, while Peter Walsh also walks here and falls asleep.",
     "Rezia tries to distract Septimus from his hallucinations in the park."),
    ("Leopold Bloom eats dinner and writes a letter while listening to music in the hotel dining saloon in the eleventh episode.", None),
])
def test_the_hook_is_cut_only_at_a_clause_break(connection, hook):
    landmarks = {"landmarks": [_lm("El Xampanyet", connection=connection)]}
    out, _ = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert out["cities"][0]["stops"][-1]["book_hook"] == hook


def test_a_model_place_is_added_as_historical_with_a_short_hook():
    landmarks = {"landmarks": [_lm(
        "Casa Roviralta", kind="model",
        connection="The documented model for the Aldaya mansion, where Julián meets Penélope and the family later abandons the house.",
    )]}
    out, count = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert count == 1
    added = out["cities"][0]["stops"][-1]
    assert added["match_type"] == "historical"
    assert added["book_hook"] == "The documented model for the Aldaya mansion."
    assert added["address"] == "Casa Roviralta, Barcelona, Spain"  # no address in discovery


@pytest.mark.parametrize("kind", ["mood_only", "experience", "scenic_stop", "route_point", None])
def test_only_in_book_and_model_places_are_backfilled(kind):
    landmarks = {"landmarks": [_lm("Montjuïc Cemetery", kind=kind)]}
    _, count = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert count == 0


def test_a_place_in_a_city_not_on_the_route_is_not_added():
    landmarks = {"landmarks": [_lm("Le Caveau de la Huchette", city="Paris")]}
    _, count = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert count == 0


def test_a_landmark_that_is_the_town_itself_is_not_added():
    landmarks = {"landmarks": [_lm("Mariánské Lázně", city="Marianske Lazne")]}
    _, count = backfill_book_places(_itinerary([_stop("The Colonnade")], city="Marianske Lazne"), landmarks)
    assert count == 0


def test_a_landmark_city_with_a_country_matches_the_route_city():
    landmarks = {"landmarks": [_lm("El Xampanyet", city="Barcelona, Spain")]}
    _, count = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert count == 1


# --------------------------------------------------------------------------
# What must not be added twice
# --------------------------------------------------------------------------

@pytest.mark.parametrize("landmark, on_route", [
    ("Basílica de Santa Maria del Mar", "Santa Maria del Mar"),
    ("Els Quatre Gats", "Els 4 Gats"),
    ("Herzen House (Griboyedov House)", "Griboyedov House"),
    ("Hatchards Bookshop", "Hatchard's"),
    ("Plaça Reial", "Plaza Real"),
    ("Glasnevin Cemetery (Prospect Cemetery)", "Glasnevin Cemetery"),
    ("Raskolnikov's House, Grazhdanskaya 19", "Raskolnikov’s House"),
])
def test_a_near_duplicate_is_not_added(landmark, on_route):
    assert names_match(landmark, on_route)
    _, count = backfill_book_places(_itinerary([_stop(on_route)]), {"landmarks": [_lm(landmark)]})
    assert count == 0


@pytest.mark.parametrize("landmark, on_route", [
    # #110's false matches: "Santa" alone, and a name only in an address.
    ("Basílica de Santa Maria del Mar", "Carrer de Santa Anna & Parròquia de Santa Anna"),
    ("Tramvia Blau & Funicular del Tibidabo", "Hotel Boutique Mirlo"),
    # One shared word is not the same place.
    ("Akamon (Red Gate), The University of Tokyo", "Waseda University"),
    ("Site of Barney Kiernan’s Pub", "Site of 7 Eccles Street"),
    ("Site of Maison Gorbeau", "Maison de Victor Hugo"),
])
def test_a_different_place_is_still_added(landmark, on_route):
    assert not names_match(landmark, on_route, ignore=("victor", "hugo"))


def test_an_address_never_counts_as_the_place():
    stop = _stop("Hotel Boutique Mirlo")
    stop["address"] = "Avinguda del Tibidabo 32, Barcelona"
    landmarks = {"landmarks": [_lm("Avinguda del Tibidabo")]}
    _, count = backfill_book_places(_itinerary([stop]), landmarks)
    assert count == 1


def test_the_authors_name_alone_is_not_a_match():
    landmarks = {"landmarks": [_lm("Dostoevsky's Former Apartment", city="St. Petersburg")]}
    itinerary = _itinerary([_stop("Monument to Dostoevsky")], city="Saint Petersburg")
    _, count = backfill_book_places(itinerary, landmarks, author="Fyodor Dostoevsky")
    assert count == 1


def test_two_landmarks_for_one_place_add_one_stop():
    landmarks = {"landmarks": [_lm("El Xampanyet"), _lm("El Xampanyet (cava bar)")]}
    _, count = backfill_book_places(_itinerary([_stop("Plaça Reial")]), landmarks)
    assert count == 1


# --------------------------------------------------------------------------
# Days and the composer's own stops
# --------------------------------------------------------------------------

@pytest.mark.parametrize("pace, expected_days", [("relaxed", 4), ("moderate", 3), ("fast-paced", 2), (None, 3)])
def test_days_are_rebalanced_by_pace(pace, expected_days):
    stops = [_stop(name) for name in ("Plaça Reial", "Els Quatre Gats", "Carrer de Santa Anna", "Santa Maria del Mar")]
    landmarks = {"landmarks": [_lm(name) for name in _DISTINCT[:6]]}
    out, count = backfill_book_places(
        _itinerary(stops, days=1), landmarks, preferences={"preferred_pace": pace} if pace else None
    )
    assert count == 6  # 10 stops in all
    assert out["cities"][0]["days_suggested"] == expected_days


def test_days_never_shrink_and_never_pass_seven():
    landmarks = {"landmarks": [_lm(name) for name in _DISTINCT]}
    out, _ = backfill_book_places(_itinerary([_stop("Plaça Reial")], days=2), landmarks,
                                  preferences={"preferred_pace": "relaxed"})
    assert out["cities"][0]["days_suggested"] == 7
    out, _ = backfill_book_places(_itinerary([_stop("Plaça Reial")], days=5),
                                  {"landmarks": [_lm("El Xampanyet")]})
    assert out["cities"][0]["days_suggested"] == 5


def test_a_city_with_nothing_backfilled_keeps_its_days():
    itinerary = _itinerary([_stop(f"Stop {i}") for i in range(9)], days=1)
    _, count = backfill_book_places(itinerary, {"landmarks": []})
    assert count == 0
    assert itinerary["cities"][0]["days_suggested"] == 1


def test_mood_stops_are_untouched():
    mood = _stop("Montjuïc Cemetery", match_type="vibe", reason="Reflects the darker themes.")
    stops = [mood, _stop("Plaça Reial")]
    before = copy.deepcopy(stops)
    out, count = backfill_book_places(_itinerary(stops), {"landmarks": [_lm("El Xampanyet")]})
    assert count == 1
    assert out["cities"][0]["stops"][:2] == before  # same stops, same order, same text


# --------------------------------------------------------------------------
# Wiring: the real extraction entry point
# --------------------------------------------------------------------------

def _state(landmarks, work_kind=None, unverified=()):
    state = {
        SessionStateKeys.LANDMARK_DISCOVERY: {"landmarks": landmarks},
        "composer_envelope": {"itinerary": _itinerary([_stop("Plaça Reial")]), "suggestions": []},
        SessionStateKeys.USER_PREFERENCES: {"preferred_pace": "relaxed"},
    }
    if work_kind:
        state[SessionStateKeys.WORK_KIND] = work_kind
    if unverified:
        state[SessionStateKeys.UNVERIFIED_DISCOVERY] = list(unverified)
    return state


def test_extraction_backfills_and_keeps_the_stop_grounded():
    itinerary, _ = extract_itinerary_from_response(
        None, SessionStateAccessor(_state([_lm("Plaça Reial"), _lm("El Xampanyet")]))
    )
    stops = {s["name"]: s for s in itinerary["cities"][0]["stops"]}
    assert stops["El Xampanyet"]["source"] == BACKFILL_SOURCE
    assert stops["El Xampanyet"]["match_type"] == "literal"  # its name is in the research


def test_extraction_does_not_backfill_from_an_unsearched_landmark_payload():
    state = _state([_lm("El Xampanyet")], unverified=[SessionStateKeys.LANDMARK_DISCOVERY])
    itinerary, _ = extract_itinerary_from_response(None, SessionStateAccessor(state))
    assert [s["name"] for s in itinerary["cities"][0]["stops"]] == ["Plaça Reial"]


@pytest.mark.parametrize("kind", ["film", "series"])
def test_extraction_does_not_backfill_a_film_or_series(kind):
    state = _state([_lm("El Xampanyet")], work_kind=kind)
    # A screen stop needs its claim and scene, or ADR #46's screen drops remove
    # it (ai#336) and the city would be empty before backfill is even asked.
    composed = state["composer_envelope"]["itinerary"]["cities"][0]["stops"][0]
    composed.update(screen_claim="filmed_here", filming_scene="The opening chase")
    itinerary, _ = extract_itinerary_from_response(None, SessionStateAccessor(state))
    stops = itinerary["cities"][0]["stops"]
    assert [s["name"] for s in stops] == ["Plaça Reial"], "control: the claimed stop stays"
    assert all(s.get("source") != BACKFILL_SOURCE for s in stops)

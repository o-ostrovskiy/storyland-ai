"""Prompt v9: the trip composer keeps the book's places (storyland-ai-private#108).

The place-recall eval (ai-private#109) measured The Shadow of the Wind on v7:
discovery found 8 of 16 gold places, but the route kept only 5. The composer
capped each city at "3-7 stops" and did not prefer scene-backed places, so a
"reflects the darker themes" stop could survive while the Aldaya mansion went.
v9 changes only trip_composer. These tests pin the prompt rules and, end to
end through the real extraction entry point, that no code after the composer
cuts a scene-backed stop or caps a city's stops.
"""

import json
from pathlib import Path

from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts
from core.extraction import extract_itinerary_from_response
from core.session_state import SessionStateAccessor, SessionStateKeys


def _agents(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))["agents"]


def test_v9_rules_are_still_current():
    # v10 (ai#343) rewrote the composer's preference parts; v9's book-places rules stay.
    assert CURRENT_PROMPT_VERSION in ("v12", "v13")  # v13 = v12, rendered byte-identical
    current = load_prompts().trip_composer
    assert "Keep EVERY \"in_book\" and \"model\" place that lies in a selected city" in current
    assert "There is no maximum for the book's own places." in current
    assert "add days to that city, up to 7, instead of dropping places" in current


def test_v9_is_v8_plus_the_composer_only():
    v8, v9 = _agents("v8"), _agents("v9")
    assert v8.keys() == v9.keys()
    changed = sorted(a for a in v8 if v8[a] != v9[a])
    assert changed == ["trip_composer"]


def test_v9_ranks_book_places_first_and_mood_only_last():
    composer = load_prompts("v9").trip_composer
    order = [
        composer.index('1. "in_book" and "model" places'),
        composer.index("2. Author sites"),
        composer.index('3. "experience" places'),
        composer.index('4. "mood_only" places last'),
    ]
    assert order == sorted(order)
    assert 'Keep EVERY "in_book" and "model" place that lies in a selected city' in composer
    assert 'drop "mood_only" stops first and "experience" stops next' in composer
    assert 'Never drop an "in_book" or "model" place to keep a "mood_only"' in composer


def test_v9_drops_the_3_to_7_cap_and_adds_days_by_pace():
    composer = load_prompts("v9").trip_composer
    assert "3-7 places" not in composer
    assert "There is no maximum for the book's own places" in composer
    assert "add days to that city, up to 7, instead of dropping places" in composer
    # The pace rules themselves stay.
    for rule in ('"relaxed": 2-3 stops per day max', '"moderate": 3-4 stops per day', '"fast-paced": 5+ stops per day'):
        assert rule in composer, rule
    # The budget/pace self-check may not remove a book place either.
    assert 'never remove an "in_book" or "model" place (Step 3b) for pace or budget' in composer


def test_v9_reason_names_the_scene_and_mood_wording_is_only_for_mood_only():
    composer = load_prompts("v9").trip_composer
    assert "naming the scene, the character or the event from the book" in composer
    assert 'allowed ONLY for a "mood_only" stop' in composer
    # The v7/v8 invitation to atmospheric filler is gone.
    assert "suggest general atmospheric locations" not in composer


def test_v9_composer_keeps_every_v8_output_field():
    composer = load_prompts("v9").trip_composer
    for field in (
        "headline", "summary_highlights", "overview_highlights", "book_hook", "highlights",
        "match_type", "grounding_source", "filming_scene", "ComposerEnvelope",
    ):
        assert field in composer, field


def test_v9_composer_carries_no_format_braces():
    assert "{" not in _agents("v9")["trip_composer"]


# --------------------------------------------------------------------------
# Code after the composer: nothing caps a city or prefers a mood stop.
# --------------------------------------------------------------------------

_SCENE_PLACES = [
    ("Casa Roviralta", "Avinguda del Tibidabo 31", "The model for the Aldaya mansion, where Julián meets Penélope."),
    ("Plaça de Sant Felip Neri", "Plaça de Sant Felip Neri", "Where Daniel meets Nuria Monfort."),
    ("Santa Maria del Mar", "Plaça de Santa Maria", "Where Daniel and Fermín talk in the basilica."),
    ("Ateneu Barcelonès", "Carrer de la Canuda 6", "Where Gustavo Barceló takes Daniel to meet Clara."),
    ("Els Quatre Gats", "Carrer de Montsió 3", "Where Daniel reads Julián's letter."),
    ("Carrer de Santa Anna", "Carrer de Santa Anna", "The Sempere bookshop's street."),
    ("Hospital de la Santa Creu", "Carrer de l'Hospital 56", "Where Fermín recovers after the beating."),
    ("Plaça Reial", "Plaça Reial", "Where Fermín lives as a beggar."),
    ("Arc de Sant Felip Neri", "Carrer de Sant Sever", "The arch Daniel passes to reach Nuria's door."),
    ("Avinguda del Tibidabo", "Avinguda del Tibidabo", "The street of the Aldaya mansion."),
]
_MOOD = ("Montjuïc Cemetery", "Montjuïc", "Reflects the darker themes of the novel.")


def _state():
    landmarks = [
        {"name": n, "city": "Barcelona", "address": a, "connection": c, "landmark_type": "in_book"}
        for n, a, c in _SCENE_PLACES
    ] + [
        {"name": _MOOD[0], "city": "Barcelona", "address": _MOOD[1],
         "connection": _MOOD[2], "landmark_type": "mood_only"}
    ]

    def stop(name, address, reason, match_type):
        return {
            "name": name, "type": "landmark", "reason": reason, "address": address,
            "time_of_day": "morning", "source": "composed", "match_type": match_type,
            "grounding_source": "Part 1" if match_type == "literal" else None,
        }

    # The composer's order puts the mood stop first: code must neither reorder
    # nor cut, so a scene stop listed after it survives too.
    stops = [stop(*_MOOD, "vibe")] + [stop(n, a, c, "literal") for n, a, c in _SCENE_PLACES]
    city = {
        "name": "Barcelona", "country": "Spain", "days_suggested": 5,
        "overview": "Barcelona of the 1940s.", "stops": stops,
    }
    return {
        SessionStateKeys.LANDMARK_DISCOVERY: {"landmarks": landmarks},
        "composer_envelope": {
            "itinerary": {"cities": [city], "summary_text": "A walk through Daniel's Barcelona."},
            "suggestions": [],
        },
    }


def test_a_scene_backed_stop_survives_next_to_a_mood_only_one():
    itinerary, _ = extract_itinerary_from_response(None, SessionStateAccessor(_state()))
    stops = {s["name"]: s for s in itinerary["cities"][0]["stops"]}
    assert stops["Casa Roviralta"]["match_type"] == "literal"
    assert stops["Plaça de Sant Felip Neri"]["match_type"] == "literal"
    assert "Montjuïc Cemetery" in stops  # code drops nothing; ranking is the prompt's job


def test_no_code_caps_a_city_at_seven_stops():
    itinerary, _ = extract_itinerary_from_response(None, SessionStateAccessor(_state()))
    city = itinerary["cities"][0]
    assert len(city["stops"]) == len(_SCENE_PLACES) + 1 == 11
    # The composer said 5; core.guardrails.city_days only ever raises it to
    # what the stops need (QA 2026-12-09). This fixture times all 11 "morning".
    from core.guardrails.city_days import days_needed

    assert city["days_suggested"] == max(5, days_needed(city["stops"])) == 6
    assert [s["name"] for s in city["stops"]][1:] == [n for n, _, _ in _SCENE_PLACES]


def test_v9_ends_with_a_check_that_every_book_place_is_a_stop():
    # Measured 2026-12-08: without it, flash-lite gave St. Petersburg 5 days
    # for Crime and Punishment and still left out 3 in_book places.
    composer = load_prompts("v9").trip_composer
    assert "Final check before you return the envelope" in composer
    assert "Each one in a selected city must be a stop" in composer

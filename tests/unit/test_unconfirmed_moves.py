"""A move from or to a town that only one researcher knows is flagged (storyland-ai-private#170)."""

import copy

import pytest
from structlog.testing import capture_logs

from core.extraction import extract_itinerary_from_response
from core.guardrails.unconfirmed_moves import unconfirmed_moves
from core.session_state import SessionStateAccessor, SessionStateKeys as Keys
from tests.unit.test_side_flow_cache import _stop

# Unaccustomed Earth on prod, 2026-12-13. The landmark researcher wrote "Berlin" itself.
SENTENCE = "Usha lives in this neighborhood after moving from Berlin."
CONTEXT = {"primary_locations": ["Cambridge, Massachusetts", "Seattle"], "themes": ["family"]}
CITIES = {"cities": [{"name": "Cambridge", "country": "USA", "relevance": "Usha grows up here.", "city_role": "setting"}]}
LANDMARKS = {"landmarks": [{"name": "Central Square", "city": "Cambridge", "landmark_type": "in_book",
                            "connection": "Usha remembers living here after moving from Berlin."}]}
AUTHOR = {"author_sites": [{"name": "Boston University", "type": "university", "city": "Boston"}]}
PAYLOADS = [CONTEXT, CITIES, LANDMARKS, AUTHOR]


def _journey(text, field="reason"):
    return {"cities": [{"name": "Cambridge", "country": "USA", "days_suggested": 1, "overview": "o",
                        "stops": [_stop("Central Square", **{"reason": "r", field: text})]}], "summary_text": "s"}


def _towns(text, payloads=PAYLOADS, field="reason"):
    return [town for _stop_name, town, _sentence in unconfirmed_moves(_journey(text, field), payloads)]


def test_berlin_is_flagged_although_the_research_on_the_place_says_it():
    text = f"{SENTENCE} It is the place where her mother first meets Pranab Chakraborty."
    assert unconfirmed_moves(_journey(text), PAYLOADS) == [("Central Square", "Berlin", SENTENCE)]


@pytest.mark.parametrize("field", ["reason", "book_hook", "notes"])
def test_every_text_of_a_stop_is_read(field):
    assert _towns(SENTENCE, field=field) == ["Berlin"]


@pytest.mark.parametrize("payloads", [
    [{**CONTEXT, "primary_locations": ["Berlin, Germany"]}, CITIES, LANDMARKS],
    [CONTEXT, {"cities": [*CITIES["cities"], {"name": "Berlin", "country": "Germany"}]}, LANDMARKS],
    [CONTEXT, CITIES, {"landmarks": [*LANDMARKS["landmarks"], {"name": "Zoo", "city": "Berlin"}]}],
    [CONTEXT, CITIES, LANDMARKS, {"author_sites": [{"name": "A house", "type": "home", "city": "Berlin"}]}],
])
def test_a_town_that_another_part_of_the_research_knows_is_fine(payloads):
    assert _towns(SENTENCE, payloads) == []


@pytest.mark.parametrize("text", [
    "The family arrives here from Russia.",  # a country
    "Usha moves to Cambridge with her parents.",
    "Usha moves from room to room.",
    "The Berlin wall stood far away.",
])
def test_ordinary_sentences_are_not_flagged(text):
    assert _towns(text) == []


def test_with_no_city_list_there_is_nothing_to_compare():
    assert _towns(SENTENCE, [LANDMARKS]) == [] and unconfirmed_moves(None, PAYLOADS) == []


def _extracted(text, **more):
    state = SessionStateAccessor({
        Keys.BOOK_CONTEXT: CONTEXT, Keys.CITY_DISCOVERY: CITIES, Keys.LANDMARK_DISCOVERY: LANDMARKS,
        Keys.AUTHOR_SITES: AUTHOR, Keys.UNVERIFIED_DISCOVERY: [],
        Keys.COMPOSER_ENVELOPE: {"itinerary": copy.deepcopy(_journey(text)), "suggestions": []}, **more})
    with capture_logs() as logs:
        itinerary, _suggestions = extract_itinerary_from_response(None, state)
    return itinerary["cities"][0]["stops"][0], [e for e in logs if e["event"].startswith("move")]


def test_a_composed_journey_logs_the_town_and_keeps_its_text():
    stop, (entry,) = _extracted(SENTENCE)
    assert stop["reason"] == SENTENCE
    assert (entry["event"], entry["stops"], entry["towns"]) == ("moves_unconfirmed", ["Central Square"], ["Berlin"])


def test_a_fault_in_the_check_keeps_the_journey(monkeypatch):
    def broken(*_args):
        raise RuntimeError("x")
    monkeypatch.setattr("core.extraction.unconfirmed_moves", broken)
    stop, (entry,) = _extracted(SENTENCE)
    assert stop["reason"] == SENTENCE and entry["event"] == "move_check_failed"

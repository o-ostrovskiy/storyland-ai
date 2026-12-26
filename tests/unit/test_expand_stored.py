"""An expand that starts from a saved Library journey (storyland-ai-private#176, part 1).

Offline: the real graphs on a scripted model, so ``calls`` lists every agent that
would have been paid for.
"""

import copy
import dataclasses
import json

import httpx
import pytest
from structlog.testing import capture_logs

import api.dependencies as deps
import core.executor as ex
from api.app import create_app
from api.dependencies import AppState
from api.ratelimit import InFlightLimiter, SlidingWindowRateLimiter
from common.config import load_config
from core.events import ExpansionReady, JobStarted, WorkflowComplete, WorkflowError
from core.extraction import drop_places_in_other_countries
from core.session_state import SessionStateKeys as Keys
from core.stored_journey import MAX_CITIES, MAX_NAME, MAX_STOPS, MAX_TEXT, UnusableJourney, session_journey
from models.work import WorkRef
from tests.unit.test_side_flow_cache import FlowDesk, _stop, errors, ready

EXPANSION = ["expansion_formatter", "expansion_researcher"]
# As the gateway stores it: its own fields, a reader's order, and an old stop with only a name.
STORED = {
    "headline": "Follow Bloom.",
    "summary_text": "A day in Dublin.",
    "cities": [{
        "name": "Dublin", "country": "Ireland", "days_suggested": 2, "overview": "The river.", "photo": {"url": "x"},
        "stops": [
            {"name": "Sandymount Strand", "lat": 53.3, "lng": -6.2, "reason": "Stephen walks here.", "type": "beach",
             "time_of_day": "morning", "match_type": "literal", "grounding_source": "Proteus"},
            {"name": "Eccles Street"},
            {"name": "Sweny's Pharmacy", "reason": "Soap.", "type": "shop", "time_of_day": "evening", "added_by": "reader"},
        ],
    }],
}
CHIP = {"label": "More pubs", "action_prompt": "Find pubs in Dublin"}
BODY = {"book_title": "Ulysses", "author": "James Joyce", "itinerary": STORED, "chip": CHIP}


async def _expand(desk, stored=STORED, **more):
    return await desk.run(
        "expand_stored", "Ulysses", "James Joyce", session_journey(stored), CHIP["label"], CHIP["action_prompt"], **more
    )


async def test_with_a_saved_discovery_only_the_expansion_is_paid_for(monkeypatch):
    desk = FlowDesk(monkeypatch)
    await desk.run("discover", "Ulysses", "James Joyce")
    events, calls = await _expand(desk)
    assert sorted(calls) == EXPANSION
    expansion = ready(events, ExpansionReady)
    assert expansion.parent_city == "Dublin" and [p["name"] for p in expansion.places] == ["Davy Byrne's"]
    state = await desk.state(ready(events, WorkflowComplete).job_id)
    assert state[Keys.CITY_DISCOVERY] and state[Keys.REGION_ANALYSIS]["regions"], "its guards can use the research"


async def test_its_read_of_the_discovery_cache_is_not_counted_as_a_discovery_hit(monkeypatch):
    """``discovery_cache_hit`` is the rate of readers who got a book's discovery for free."""
    desk = FlowDesk(monkeypatch)
    await desk.run("discover", "Ulysses", "James Joyce")
    with capture_logs() as logs:
        await _expand(desk)
    names = [e["event"] for e in logs]
    assert "expand_stored_discovery_found" in names and "discovery_cache_hit" not in names
    with capture_logs() as logs:
        await desk.run("discover", "Ulysses", "James Joyce")
    assert "discovery_cache_hit" in [e["event"] for e in logs]


async def test_without_one_nothing_is_discovered_or_composed(monkeypatch):
    """An expand reads the discovery only to check its answer, so no step replaces it."""
    desk = FlowDesk(monkeypatch)
    events, calls = await _expand(desk)
    assert sorted(calls) == EXPANSION and ready(events, ExpansionReady).places


async def test_the_stored_stops_stay_as_they_were_and_in_order(monkeypatch):
    desk, before = FlowDesk(monkeypatch), copy.deepcopy(STORED)
    events, _calls = await _expand(desk)
    assert STORED == before
    (city,) = (await desk.state(ready(events, WorkflowComplete).job_id))[Keys.FINAL_ITINERARY]["cities"]
    assert [s["name"] for s in city["stops"]] == ["Sandymount Strand", "Eccles Street", "Sweny's Pharmacy", "Davy Byrne's"]
    assert (city["stops"][0]["reason"], city["stops"][0]["grounding_source"]) == ("Stephen walks here.", "Proteus")
    names = {p["name"] for p in ready(events, ExpansionReady).places}
    assert not names & {"Sandymount Strand", "Eccles Street", "Sweny's Pharmacy"}


async def test_the_events_are_those_of_an_expand_and_the_chips_go_on(monkeypatch):
    desk = FlowDesk(monkeypatch)
    job, _ = await desk.journey()
    today, _ = await desk.expand(job)
    events, _ = await _expand(desk)
    assert [type(e) for e in events] == [type(e) for e in today]
    assert not [e for e in events if isinstance(e, JobStarted)]
    job = ready(events, WorkflowComplete).job_id
    chip = ready(events, ExpansionReady).suggestions[0]
    more, _ = await desk.run("expand", job, chip["id"], chip["label"], "ignored")
    assert not errors(more) and ready(more, ExpansionReady)


async def test_the_same_question_twice_is_paid_for_once(monkeypatch):
    desk = FlowDesk(monkeypatch)
    await _expand(desk)
    events, calls = await _expand(desk)
    assert calls == [] and ready(events, ExpansionReady).places


async def test_places_come_only_from_the_journeys_own_country_and_cities(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["expansion_formatter"]["places"] = [
        _stop("Davy Byrne's", address="21 Duke Street, Dublin, Ireland"),
        _stop("The Harp", address="47 Chandos Place, London, UK"),
        _stop("A Pub", address="somewhere"),
    ]
    events, _ = await _expand(desk)
    assert [p["name"] for p in ready(events, ExpansionReady).places] == ["Davy Byrne's", "A Pub"]


async def test_a_film_uses_its_own_kind(monkeypatch):
    desk = FlowDesk(monkeypatch)
    events, _ = await _expand(desk, work=WorkRef(kind="film", title="Ulysses", creator="James Joyce"))
    assert (await desk.state(ready(events, WorkflowComplete).job_id))[Keys.WORK_KIND] == "film"


@pytest.mark.parametrize("answers", [
    {"expansion_formatter": "not json"},
    {"expansion_formatter": {"parent_city": "Dublin", "places": "broken"}},
], ids=["not json", "malformed"])
async def test_a_broken_answer_ends_in_one_error_and_done(monkeypatch, answers):
    desk = FlowDesk(monkeypatch)
    desk.answers.update(answers)
    events, _ = await _expand(desk)
    assert len(errors(events)) == 1 and isinstance(events[-1], WorkflowComplete)


async def test_an_empty_answer_is_an_expansion_with_no_places(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["expansion_formatter"]["places"] = []
    events, _ = await _expand(desk)
    assert ready(events, ExpansionReady).places == [] and not errors(events)


async def test_a_session_store_fault_ends_in_one_error_and_done(monkeypatch):
    desk = FlowDesk(monkeypatch)

    async def broken(**_kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(desk.executor.session_service, "create_session", broken)
    events, calls = await _expand(desk)
    assert calls == [] and [type(e) for e in events] == [WorkflowError, WorkflowComplete]


@pytest.mark.parametrize("stored", [
    {}, {"cities": []}, {"cities": "Dublin"}, {"cities": [{"stops": []}]},
    {"cities": [{"name": "Dublin", "stops": [{"name": f"s{i}"} for i in range(MAX_STOPS + 1)]}]},
])
def test_a_journey_with_nothing_to_add_to_is_refused(stored):
    with pytest.raises(UnusableJourney):
        session_journey(stored)


# --- the route -------------------------------------------------------------------


async def _post(monkeypatch, desk, body=BODY, headers=None):
    config = dataclasses.replace(load_config(), internal_api_secret="s3cret", allow_dev_user=False)
    monkeypatch.setattr(deps, "_app_state", AppState(
        config=config, executor=desk.executor,
        rate_limiter=SlidingWindowRateLimiter(max_requests=0, window_seconds=60),
        inflight_limiter=InFlightLimiter(max_in_flight=0),
    ))
    desk.calls.clear()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://ai") as client:
        return await client.post(
            "/api/v1/itinerary/expand-stored", json=body,
            headers={"X-Internal-Secret": "s3cret", "X-User-ID": "reader-1"} if headers is None else headers,
        )


async def test_the_route_streams_expands_events(monkeypatch):
    desk = FlowDesk(monkeypatch)
    response = await _post(monkeypatch, desk)
    sent = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    assert response.status_code == 200
    assert [e["event"] for e in sent if e["event"] != "progress"] == ["expansion", "done"]
    session = await desk.executor.session_service.get_session(
        app_name=ex.APP_NAME, user_id="reader-1", session_id=sent[-1]["job_id"]
    )
    assert session is not None, "the job belongs to the reader the gateway named"


@pytest.mark.parametrize("headers, status", [
    ({"X-User-ID": "reader-1"}, 403), ({"X-Internal-Secret": "wrong", "X-User-ID": "reader-1"}, 403),
    ({"X-Internal-Secret": "s3cret"}, 403),
])
async def test_a_caller_the_gateway_did_not_send_is_refused(monkeypatch, headers, status):
    desk = FlowDesk(monkeypatch)
    assert (await _post(monkeypatch, desk, headers=headers)).status_code == status
    assert desk.calls == []


@pytest.mark.parametrize("change", [
    {"itinerary": {"cities": []}}, {"chip": {"label": "x", "action_prompt": " "}}, {"book_title": " "},
    {"chip": {"label": "x", "action_prompt": "y" * 501}},
])
async def test_a_bad_request_is_a_422_before_anything_is_spent(monkeypatch, change):
    desk = FlowDesk(monkeypatch)
    assert (await _post(monkeypatch, desk, body={**BODY, **change})).status_code == 422
    assert desk.calls == []


# --- region codes and sizes (review of the P2 run) ---------------------------------


@pytest.mark.parametrize("country, city, address, kept", [
    ("Australia", "Adelaide", "North Terrace, Adelaide, SA", True),
    ("Australia", "Perth", "Barrack Street, Perth, WA 6000", True),
    ("Italy", "Florence", "Piazza del Duomo, Firenze, FI", True),
    ("Italy", "Rome", "Via Appia, 00179 Roma RM", True),
    ("Switzerland", "Geneva", "Rue du Rhône, Genève, GE", True),
    ("Germany", "Berlin", "Unter den Linden, Berlin, BE", True),
    ("Brazil", "Salvador", "Pelourinho, Salvador, BA", True),
    ("USA", "Boston", "24 Heath St, Brookline, MA", True),
    # A real country code of another country is still evidence.
    ("Ireland", "Dublin", "47 Chandos Place, London, GB", False),
    ("Ireland", "Dublin", "Barrack Street, Perth, WA", False),
    ("Australia", "Adelaide", "47 Chandos Place, London, UK", False),
    ("Italy", "Florence", "Rue de Rivoli, Paris, France", False),
])
def test_a_region_code_is_not_another_country(country, city, address, kept):
    place = {"name": "A place", "address": address}
    out, dropped = drop_places_in_other_countries([{"name": city, "country": country}], [place])
    assert (out, dropped) == (([place], []) if kept else ([], [place]))


@pytest.mark.parametrize("stored, says", [
    ({"cities": [{"name": "D" * (MAX_NAME + 1), "stops": []}]}, "name"),
    ({"cities": [{"name": "Dublin", "stops": [{"name": "s" * (MAX_NAME + 1)}]}]}, "name"),
    ({"cities": [{"name": f"c{i}", "stops": []} for i in range(MAX_CITIES + 1)]}, "cities"),
])
def test_names_and_counts_are_bounded_here_too(stored, says):
    with pytest.raises(UnusableJourney, match=says):
        session_journey(stored)


def test_the_longest_allowed_name_passes_and_long_texts_are_cut():
    stop = {"name": "s" * MAX_NAME, "reason": "r" * (MAX_TEXT + 1)}
    (city,) = session_journey({"cities": [{"name": "Dublin", "overview": "o" * (MAX_TEXT + 1), "stops": [stop]}]})["cities"]
    assert (len(city["stops"][0]["name"]), len(city["stops"][0]["reason"]), len(city["overview"])) == (MAX_NAME, MAX_TEXT, MAX_TEXT)

"""A region holds only cities that the discovery found (storyland-ai-private#47)."""

import copy

import pytest
from structlog.testing import capture_logs

import core.executor as ex
from core.events import RegionsReady, WorkflowError
from core.guardrails.region_cities import keep_discovered_cities
from core.session_state import SessionStateKeys as Keys
from tests.unit.test_research_store import ANSWERS
from tests.unit.test_side_flow_cache import FlowDesk, errors, job_of, ready

CITIES = {"cities": [{"name": "Dublin", "country": "Ireland", "relevance": "Bloom walks it."}]}
LANDMARKS = {"landmarks": [{"name": "Martello Tower", "city": "Sandycove", "connection": "Buck shaves here."}]}


def _region(*cities, name="Dublin, Ireland", **fields):
    return {"region_id": 1, "region_name": name, "cities": [{"name": c, "country": "Ireland"} for c in cities], **fields}


def _names(analysis):
    return [[c["name"] for c in r["cities"]] for r in analysis["regions"]]


def test_a_city_no_output_names_is_taken_out():
    analysis = {"regions": [_region("Dublin", "Galway", "Sandycove")], "analysis_note": "n"}
    before = copy.deepcopy(analysis)
    out = keep_discovered_cities(analysis, [CITIES, LANDMARKS])
    assert _names(out) == [["Dublin", "Sandycove"]] and out["analysis_note"] == "n"
    assert analysis == before, "the input is not mutated"


def test_a_region_left_with_no_city_is_not_offered():
    out = keep_discovered_cities({"regions": [_region("Dublin"), _region("Galway")]}, [CITIES])
    assert _names(out) == [["Dublin"]]


def test_nothing_changed_gives_the_same_object_back():
    """So the composer is sent exactly the text it was sent before."""
    analysis = {"regions": [_region("Dublin")]}
    assert keep_discovered_cities(analysis, [CITIES]) is analysis


@pytest.mark.parametrize("found, offered", [
    ("New York", "New York City"), ("New York City", "New York"), ("Bogotá", "Bogota"),
    ("St. Petersburg", "Saint Petersburg"), ("Cartagena de Indias", "Cartagena"), ("Łódź", "Lodz"),
    ("Marianske Lazne", "Mariánské Lázně"), ("Ciénaga", "Cienega"),
])
def test_another_form_of_a_found_name_is_the_same_city(found, offered):
    analysis = {"regions": [_region(offered), _region("Dublin")]}
    payload = {"cities": [{"name": found, "country": "X"}, CITIES["cities"][0]]}
    assert keep_discovered_cities(analysis, [payload]) is analysis


@pytest.mark.parametrize("found, offered", [("Yorkshire", "York"), ("Bath House Row", "Bathurst")])
def test_part_of_a_word_is_not_the_city(found, offered):
    analysis = {"regions": [_region(offered), _region("Dublin")]}
    out = keep_discovered_cities(analysis, [CITIES, {"landmarks": [{"name": found, "city": "Dublin"}]}])
    assert _names(out) == [["Dublin"]]


def test_it_only_takes_out_and_never_marks_a_city_as_found():
    analysis = {"regions": [_region("Dublin", "Galway")]}
    out = keep_discovered_cities(analysis, [CITIES])
    assert set(out["regions"][0]) == set(analysis["regions"][0])
    assert {c["name"] for r in out["regions"] for c in r["cities"]} < {"Dublin", "Galway"}


def test_a_gateway_town_of_a_place_outside_towns_is_kept_and_logged():
    trail = {"landmarks": [{"name": "Kennedy Meadows", "region": "Sierra Nevada, California", "connection": "x"}]}
    analysis = {"regions": [_region("Lone Pine", name="Sierra Nevada, California")]}
    with capture_logs() as logs:
        assert keep_discovered_cities(analysis, [trail, CITIES]) is analysis
    assert [e["event"] for e in logs] == ["region_gateway_city_kept"]


def test_when_every_city_would_go_the_list_is_left_alone():
    analysis = {"regions": [_region("Galway")]}
    with capture_logs() as logs:
        assert keep_discovered_cities(analysis, [CITIES]) is analysis
    assert [e["event"] for e in logs] == ["region_cities_all_unfound"]


@pytest.mark.parametrize("payloads", [[], [None, None], [{}], ["", None]])
def test_no_research_to_compare_with_changes_nothing(payloads):
    analysis = {"regions": [_region("Galway")]}
    assert keep_discovered_cities(analysis, payloads) is analysis


def test_a_json_string_payload_is_read_like_a_dict():
    analysis = {"regions": [_region("Dublin", "Galway")]}
    out = keep_discovered_cities(analysis, ['{"cities": [{"name": "Dublin", "country": "Ireland"}]}'])
    assert _names(out) == [["Dublin"]]


def test_an_anchor_that_goes_takes_the_regions_identity_with_it():
    region = _region("Galway", "Dublin", primary_locality="Galway", admin_area="Connacht", place_key="ie:galway")
    (out,) = keep_discovered_cities({"regions": [region]}, [CITIES])["regions"]
    assert (out["primary_locality"], out["admin_area"], out["place_key"]) == (None, None, None)


# --- through discover() and compose() ------------------------------------------


def _analysis(*cities):
    region = {**ANSWERS["region_analyzer"]["regions"][0], "cities": [{"name": c, "country": "Ireland"} for c in cities]}
    return {**ANSWERS["region_analyzer"], "regions": [region]}


async def _discover(desk):
    events, calls = await desk.run("discover", "Ulysses", "James Joyce")
    return events, calls


async def test_a_fresh_discovery_offers_and_composes_only_found_cities(monkeypatch):
    desk = FlowDesk(monkeypatch)
    desk.answers["region_analyzer"] = _analysis("Dublin", "Galway")
    events, _ = await _discover(desk)
    assert [[c["name"] for c in r["cities"]] for r in ready(events, RegionsReady).regions] == [["Dublin"]]
    state = await desk.state(job_of(events))
    assert _names(state[Keys.REGION_ANALYSIS]) == [["Dublin"]], "compose() reads the regions from here"


async def test_a_saved_region_is_checked_again_on_replay(monkeypatch):
    """An entry saved before the check must not stay in circulation."""
    desk = FlowDesk(monkeypatch)
    await _discover(desk)
    cache = desk.executor._discovery_cache
    (key,) = list(cache._store)
    bundle = copy.deepcopy(await cache.get(key))
    bundle["region_analysis"]["regions"][0]["cities"].append({"name": "Galway", "country": "Ireland"})
    await cache.set(key, bundle)
    events, calls = await _discover(desk)
    assert calls == [], "served from the cache"
    assert [[c["name"] for c in r["cities"]] for r in ready(events, RegionsReady).regions] == [["Dublin"]]
    assert _names((await desk.state(job_of(events)))[Keys.REGION_ANALYSIS]) == [["Dublin"]]


async def test_a_fault_in_the_check_never_costs_the_reader_the_journey(monkeypatch):
    def broken(*_args):
        raise RuntimeError("bug")

    monkeypatch.setattr(ex, "keep_discovered_cities", broken)
    desk = FlowDesk(monkeypatch)
    events, _ = await _discover(desk)
    assert not errors(events) and not [e for e in events if isinstance(e, WorkflowError)]
    assert ready(events, RegionsReady).regions

"""A region's name must be true of every town in it (storyland-ai-private#171)."""

import asyncio
import copy
import json
import threading
import time

import pytest

import core.executor as ex
from core.disk_cache import DiskTTLCache
from core.events import RegionsReady
from core.guardrails.region_names import correct_region_names, region_name_problems
from core.stored_journey import session_journey
from core.types import ExecutorConfig
from scripts.check_region_names import main as check_names
from tests.unit.test_research_store import ANSWERS
from tests.unit.test_side_flow_cache import FlowDesk, ready


def _region(name, *towns, country="Australia", **fields):
    return {"region_id": 1, "region_name": name, "cities": [{"name": t, "country": country} for t in towns], **fields}


def _renamed(region, *payloads):
    return correct_region_names({"regions": [region]}, payloads)["regions"][0]["region_name"]


# The five rows of the card (prod, 2026-12-21).
ROWS = [
    (_region("New South Wales, Australia", "Bellingen", "Bacchus Marsh", "Geelong"),
     ["Bacchus Marsh is in Victoria", "Geelong is in Victoria"], "Bellingen, Bacchus Marsh and Geelong, Australia"),
    (_region("Riverina Plains, Australia", "Hay", "Maldon"), ["Maldon is in Victoria"], "Hay and Maldon, Australia"),
    (_region("New South Wales Interior", "Condobolin", "Canberra"),
     ["Canberra is in Australian Capital Territory"], "Condobolin and Canberra, Australia"),
    (_region("New South Wales Tablelands", "Goulburn", "Canberra"),
     ["Canberra is in Australian Capital Territory"], "Goulburn and Canberra, Australia"),
    (_region("Wiradjuri Country, New South Wales", "Wollongong"),
     ["no source ties Wollongong to Wiradjuri Country"], "Wollongong, Australia"),
]


@pytest.mark.parametrize("region, problems, name", ROWS, ids=[r[0]["region_name"] for r in ROWS])
def test_the_five_rows_of_the_card(region, problems, name):
    assert region_name_problems(region) == problems
    assert _renamed(region) == name


@pytest.mark.parametrize("region", [
    _region("New South Wales, Australia", "Bellingen", "Sydney"),
    _region("Victoria and New South Wales", "Geelong", "Sydney"),
    # A town that neither the list nor the research places is no evidence.
    _region("New South Wales, Australia", "Nowhere Creek"),
    _region("High Country, Victoria", "Beechworth"),
    _region("Australian Capital Territory", "Canberra"),
    # Named after the city, not the state; and other countries' Victorias.
    _region("New York, USA", "New York", "Newark", country="USA"),
    _region("Washington, D.C. and Virginia", "Washington", country="USA"),
    _region("Kansas City Area", "Kansas City", country="USA"),
    _region("West Virginia, USA", "Harpers Ferry", country="USA"),
    _region("Southern England", "Bath", country="England"),
    _region(None, "Geelong"), {"region_name": "New South Wales"}, "not a region",
])
def test_a_name_nothing_contradicts_is_left_alone(region):
    research = [{"landmarks": [
        {"name": "Ironbound", "address": "Newark, New Jersey, USA"},
        {"name": "John Brown's Fort", "address": "Harpers Ferry, West Virginia, USA"},
        {"name": "Capitol", "address": "Washington, DC 20004, USA"},
        {"name": "Union Station", "address": "Kansas City, Missouri, USA"},
    ]}]
    assert region_name_problems(region, research) == []
    analysis = {"regions": [region]}
    assert correct_region_names(analysis, research) is analysis


@pytest.mark.parametrize("address", ["1 Main St, Reno, Nevada, USA", "1 Main St, Reno, NV 89501", "Reno NV 89501, USA"])
def test_outside_australia_the_research_says_where_a_town_is(address):
    region = _region("Northern California", "San Francisco", "Reno", country="USA")
    assert region_name_problems(region) == [], "nothing places Reno"
    assert _renamed(region, {"landmarks": [{"name": "Casino", "address": address}]}) == "San Francisco and Reno, USA"


def test_research_that_puts_a_town_in_two_states_proves_nothing():
    region = _region("Massachusetts, USA", "Springfield", country="USA")
    research = {"landmarks": [{"address": "Springfield, Illinois"}, {"address": "Springfield, Massachusetts"}]}
    assert region_name_problems(region, [research]) == []


def test_a_first_nations_country_stays_when_a_source_ties_each_town_to_it():
    region = _region("Wiradjuri Country, New South Wales", "Condobolin")
    tied = {"cities": [{"name": "Condobolin", "country": "Australia",
                        "relevance": "Condobolin is a town on Wiradjuri Country, where August comes home."}]}
    assert region_name_problems(region, [tied]) == []
    apart = {"cities": [{"name": "Condobolin", "relevance": "The town."}, {"name": "X", "relevance": "Wiradjuri words."}]}
    assert region_name_problems(region, [apart]) == ["no source ties Condobolin to Wiradjuri Country"]


def test_only_the_name_changes_and_the_anchor_town_comes_first():
    region = _region("New South Wales", "Geelong", "Ballarat", "Bendigo", "Sydney", primary_locality="Sydney",
                     estimated_days=4, place_key="au:sydney")
    before = copy.deepcopy(region)
    (out,) = correct_region_names({"regions": [region]}, [])["regions"]
    assert out == {**before, "region_name": "Sydney, Geelong and Ballarat, Australia"} and region == before
    again = {"regions": [out]}
    assert correct_region_names(again, []) is again, "a corrected name is not corrected twice"


# --- through discover() ---------------------------------------------------------

BAD = {**ANSWERS["region_analyzer"], "regions": [{
    **ANSWERS["region_analyzer"]["regions"][0], "region_name": "New South Wales, Australia",
    "cities": [{"name": "Geelong", "country": "Australia"}], "country_code": "AU", "primary_locality": "Geelong",
}]}
FOUND = {"cities": [{"name": "Geelong", "country": "Australia", "relevance": "Oscar's church stands here."}]}


@pytest.mark.parametrize("on, name", [(True, "Geelong, Australia"), (False, "New South Wales, Australia")])
async def test_the_reader_sees_the_corrected_name_fresh_and_saved(on, name, monkeypatch):
    desk = FlowDesk(monkeypatch, region_name_check=on)
    desk.answers.update(region_analyzer=BAD, city_formatter=FOUND)
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
        assert [r["region_name"] for r in ready(events, RegionsReady).regions] == [name]


def test_the_check_is_on_by_default_and_has_a_switch(monkeypatch):
    from common.config import load_config

    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.delenv("REGION_NAME_CHECK", raising=False)
    assert ExecutorConfig.from_config(load_config()).region_name_check is True
    monkeypatch.setenv("REGION_NAME_CHECK", "false")
    assert ExecutorConfig.from_config(load_config()).region_name_check is False


# --- the check over what is stored ----------------------------------------------


def test_the_stored_check_lists_each_mismatch(tmp_path, capsys):
    path = tmp_path / "saved.json"
    path.write_text(json.dumps([
        {"book_title": "Oscar and Lucinda", "region_analysis": {"regions": [ROWS[0][0]]}},
        {"book_title": "Fine", "region_analysis": {"regions": [_region("Victoria", "Geelong")]}},
    ]))
    assert check_names([str(path)]) == 1
    out = capsys.readouterr().out
    assert 'Oscar and Lucinda: "New South Wales, Australia": Geelong is in Victoria' in out
    assert "2 mismatch(es) in 2 region(s)" in out


def test_the_stored_check_reads_the_discovery_cache(tmp_path, capsys):
    cache = DiskTTLCache(directory=str(tmp_path / "discovery"), ttl_seconds=60, max_entries=10)
    asyncio.run(cache.set("discover:v3:the yield", {"region_analysis": {"regions": [ROWS[4][0]]}}))
    cache.close()
    assert check_names(["--cache-dir", str(tmp_path / "discovery")]) == 1
    assert "no source ties Wollongong to Wiradjuri Country" in capsys.readouterr().out


def test_nothing_to_read_is_not_all_fine(tmp_path):
    assert check_names(["--cache-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir()), "it creates no store"


# --- its cost, and the event loop (review of the P2 run) --------------------------


def _big_case():
    """8 towns, 40 landmarks: the review timed this at 6 s, and the server is slower."""
    towns = ["Hannibal", "St. Louis", "Memphis", "New Orleans", "Cairo", "Vicksburg", "Natchez", "Baton Rouge"]
    text = ("Twain's boyhood home stands on Hill Street, in Hannibal, Missouri, where the river, the cave, and the "
            "island shaped the novel; visitors can see the fence, the house, and the museum, opened in 1912.")
    payloads = [
        {"cities": [{"name": t, "country": "USA", "relevance": f"{text} {t}"} for t in towns]},
        {"landmarks": [{"name": f"Place {i}", "city": towns[i % 8], "connection": f"{text} {i} {text}",
                        "address": f"{i} Main Street, {towns[i % 8]}, MO 63401, USA"} for i in range(40)]},
        {"author_sites": [{"name": f"Site {i}", "city": towns[i % 8], "connection": f"{i} {text}"} for i in range(10)]},
    ]
    # Named after a state, or the check would stop before it reads the research.
    regions = [_region(f"Missouri Towns {i}, USA", *towns[i * 2:i * 2 + 4], country="USA") for i in range(3)]
    return {"regions": regions}, payloads


def test_a_large_discovery_is_checked_in_well_under_a_second():
    """A few ms on an idle Mac. The budget leaves room for a busy machine."""
    analysis, payloads = _big_case()
    started = time.process_time()
    out = correct_region_names(analysis, payloads)
    assert time.process_time() - started < 0.75
    assert out is analysis, "the research puts every town in Missouri"


async def test_the_region_checks_never_block_the_event_loop(monkeypatch):
    """Every other reader's stream and the health check run on this loop."""
    def slow(analysis, _payloads):
        threads.append(threading.current_thread())
        return analysis

    threads = []
    monkeypatch.setattr(ex, "correct_region_names", slow)
    desk = FlowDesk(monkeypatch)
    await desk.run("discover", "Ulysses", "James Joyce")
    await desk.run("discover", "Ulysses", "James Joyce")
    journey = {"cities": [{"name": "Dublin", "country": "Ireland", "stops": []}]}
    await desk.run("expand_stored", "Ulysses", "James Joyce", session_journey(journey), "Pubs", "Find pubs in Dublin")
    assert len(threads) == 3, "fresh, replayed and stored"
    assert threading.main_thread() not in threads


# --- a state's name that is not a claim (review of the P2 run) ---------------------


@pytest.mark.parametrize("name, town, state", [
    ("Mississippi River Valley, USA", "Hannibal", "Missouri"),
    ("Delaware Valley, USA", "Philadelphia", "Pennsylvania"),
    ("Ohio River Valley, USA", "Louisville", "Kentucky"),
    ("Lake Michigan Shore, USA", "Chicago", "Illinois"),
    ("Tennessee Valley, USA", "Huntsville", "Alabama"),
    ("Colorado River and Grand Canyon, USA", "Flagstaff", "Arizona"),
    ("Oregon Trail, USA", "Independence", "Missouri"),
])
def test_a_river_valley_or_lake_with_a_states_name_is_no_claim(name, town, state):
    analysis = {"regions": [_region(name, town, country="USA")]}
    assert correct_region_names(analysis, [{"summary": f"The story starts in {town}, {state}."}]) is analysis


@pytest.mark.parametrize("name, kept", [
    ("Ohio River Valley, Ohio", False),  # says the state as well
    ("Northern Ohio", False), ("Coastal Oregon, USA", False), ("Alabama", False),
])
def test_a_real_claim_beside_or_without_a_feature_still_counts(name, kept):
    analysis = {"regions": [_region(name, "Louisville", country="USA")]}
    assert (correct_region_names(analysis, [{"summary": "Louisville, Kentucky"}]) is analysis) is kept


@pytest.mark.parametrize("name", ["Kelly Country, Victoria", "Banjo Paterson Country", "Ned Kelly Country, Australia"])
def test_a_persons_country_is_not_a_first_nations_country(name):
    analysis = {"regions": [_region(name, "Glenrowan", "Beechworth")]}
    assert correct_region_names(analysis, [{"summary": "Ned Kelly made his last stand in Glenrowan."}]) is analysis

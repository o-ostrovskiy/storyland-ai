"""A region's name must be true of every town in it (storyland-ai-private#171)."""

import asyncio
import copy
import json

import pytest

from core.disk_cache import DiskTTLCache
from core.events import RegionsReady
from core.guardrails.region_names import correct_region_names, region_name_problems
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

"""A stop links the page behind the saved place it names (storyland-ai-private#9)."""

from datetime import datetime, timedelta, timezone

import pytest
from google.genai import types
from structlog.testing import capture_logs

import core.executor as ex
from core.events import ItineraryReady
from core.research_places import _backing, build_places
from core.source_links import attach_source_links
from models.research import PlaceEntity, ResearchSource, ResearchSupport, SavedFinding
from models.work import WorkRef
from tests.unit import test_research_store as world
from tests.unit.test_side_flow_cache import FlowDesk, errors, ready

NOW = datetime(2026, 12, 25, tzinfo=timezone.utc)
SWENY, TOWER = "https://redirect.example/sweny", "https://redirect.example/tower"


def _place(name, *uris, city="Dublin", kind="landmark", found_at="2026-12-20T10:00:00Z", country=None):
    return PlaceEntity(
        id=name, finding_key="f", work_id="w", work_kind="book", work_title="Ulysses", work_creator="James Joyce",
        name=name, kind=kind, city=city, country=country, sources=[ResearchSource(title="t", uri=u) for u in uris],
        agent="landmark_researcher", model="m", found_at=found_at,
    )


def _journey(name, match_type="literal", source="Chapter 5", city="Dublin", country=None):
    town = {"name": city, "stops": [{"name": name, "match_type": match_type, "grounding_source": source}]}
    if country is not None:
        town["country"] = country
    return {"cities": [town]}


def _source_after(journey, *places, days=30):
    attach_source_links(journey, places, days, now=NOW)
    return journey["cities"][0]["stops"][0]["grounding_source"]


@pytest.mark.parametrize("stop, place", [
    ("Sweny's Pharmacy", "Sweny's Pharmacy"), ("The Sweny’s pharmacy", "Sweny's Pharmacy"),
    ("Sweny's Pharmacy (Lincoln Place)", "Sweny's Pharmacy"), ("Griboyedov House", "Herzen House (Griboyedov House)"),
])
def test_a_stop_gets_the_first_page_of_the_place_it_names(stop, place):
    assert _source_after(_journey(stop), _place("Martello Tower", TOWER), _place(place, SWENY, TOWER)) == SWENY


@pytest.mark.parametrize("places", [
    [], [_place("Sweny's Pharmacy")], [_place("Martello Tower", TOWER)],
    [_place("Sweny's Pharmacy"), _place("Sweny's", TOWER)],
    [_place("Sweny's Pharmacy", SWENY, city="Cork")],
    [_place("Sweny's Pharmacy", SWENY, kind="city")],
    [_place("Sweny's Pharmacy", "javascript:alert(1)")],
], ids=["none", "no page", "another place", "a similar name", "another town", "a town", "not a web address"])
def test_a_stop_without_mapped_support_keeps_its_line(places):
    assert _source_after(_journey("Sweny's Pharmacy"), *places) == "Chapter 5"
    assert _source_after(_journey("Sweny's Pharmacy", source=None), *places) is None


def test_a_place_of_the_same_name_in_another_country_gives_no_link():
    """City Hall in London, United Kingdom is not City Hall in London, Canada (Codex on PR 400)."""
    british = _place("City Hall", SWENY, city="London", country="United Kingdom")
    assert _source_after(_journey("City Hall", city="London", country="Canada"), british) == "Chapter 5"


@pytest.mark.parametrize("stop_country, place_country", [
    ("United Kingdom", "England"), ("UK", "United Kingdom"), ("Ireland", None), (None, "Ireland"), ("Narnia", "Ireland"),
], ids=["two names of one country", "a short name", "the place has none", "the journey has none", "a country we cannot read"])
def test_the_same_or_an_unknown_country_is_no_contradiction(stop_country, place_country):
    place = _place("City Hall", SWENY, city="London", country=place_country)
    assert _source_after(_journey("City Hall", city="London", country=stop_country), place) == SWENY


def _towns(*countries, name="London"):
    """The rows of the towns that the research names, one for each country."""
    return [_place(name, TOWER, city=name, kind="city", country=c) for c in countries]


@pytest.mark.parametrize("stop_country, place_country", [
    ("Canada", None), (None, "United Kingdom"), (None, None), ("Narnia", "United Kingdom"),
], ids=["the place has none", "the journey has none", "neither has one", "a country we cannot read"])
def test_a_town_researched_in_two_countries_needs_both_countries(stop_country, place_country):
    """With two Londons in the research, a missing country leaves open which one is meant."""
    hall = _place("City Hall", SWENY, city="London", country=place_country)
    journey = _journey("City Hall", city="London", country=stop_country)
    assert _source_after(journey, *_towns("United Kingdom", "Canada"), hall) == "Chapter 5"


@pytest.mark.parametrize("towns, stop_country, place_country", [
    (_towns("United Kingdom", "Canada"), "Canada", "Canada"),
    (_towns("England", "United Kingdom"), "United Kingdom", None),
    (_towns("United Kingdom") + _towns("Canada", name="Toronto"), "United Kingdom", None),
    (_towns("United Kingdom") + _towns("South Africa", name="East London"), "United Kingdom", None),
], ids=["both countries are known", "two names of one country", "the other country has another town",
        "the other country has a longer name with this one in it"])
def test_a_town_that_is_not_in_doubt_keeps_its_links(towns, stop_country, place_country):
    hall = _place("City Hall", SWENY, city="London", country=place_country)
    assert _source_after(_journey("City Hall", city="London", country=stop_country), *towns, hall) == SWENY


@pytest.mark.parametrize("other", ["London, Ontario", "London (Ontario)"])
def test_a_town_written_with_its_province_is_the_same_town(other):
    hall = _place("City Hall", SWENY, city="London")
    towns = _towns("United Kingdom") + _towns("Canada", name=other)
    assert _source_after(_journey("City Hall", city="London", country="Canada"), *towns, hall) == "Chapter 5"


@pytest.mark.parametrize("researched, source", [
    (("York", "New York"), "Chapter 5"), (("York",), SWENY),
], ids=["the research names both towns", "it names only one, so this may be its longer name"])
def test_a_town_whose_name_is_part_of_another_researched_town_gets_no_page_of_it(researched, source):
    hall = _place("City Hall", SWENY, city="New York City")
    towns = [_place(t, TOWER, city=t, kind="city") for t in researched]
    assert _source_after(_journey("City Hall", city="York", country="England"), *towns, hall) == source


def test_the_saved_research_of_two_londons_gives_no_link():
    """Through build_places: it saves a landmark without a country when its town is in two."""
    text = "City Hall, London: a scene."
    findings = {a: SavedFinding(
        key=a, agent=a, model="m", work_id="w", text=text, found_at="2026-12-20T10:00:00Z",
        sources=[ResearchSource(uri=SWENY)], supports=[ResearchSupport(start=0, end=len(text), sources=[0])],
    ) for a in ("city_researcher", "landmark_researcher")}

    def saved(*countries):
        return build_places(WorkRef(kind="book", title="T", creator="A"), findings, {
            "city_researcher": {"cities": [{"name": "London", "country": c, "relevance": "r"} for c in countries]},
            "landmark_researcher": {"landmarks": [{"name": "City Hall", "city": "London", "connection": "a scene"}]},
        })

    def stop_in_canada():
        return _journey("City Hall", city="London", country="Canada")

    assert [p.country for p in saved("United Kingdom", "Canada") if p.kind == "city"] == ["United Kingdom", "Canada"]
    assert len([p for p in saved("England", "United Kingdom") if p.kind == "city"]) == 1
    assert _source_after(stop_in_canada(), *saved("Canada")) == SWENY
    assert _source_after(stop_in_canada(), *saved("United Kingdom", "Canada")) == "Chapter 5"


@pytest.mark.parametrize("match_type", ["thematic", "vibe", None])
def test_a_stop_that_claims_no_book_link_gets_none(match_type):
    assert _source_after(_journey("Sweny's Pharmacy", match_type, None), _place("Sweny's Pharmacy", SWENY)) is None


@pytest.mark.parametrize("found_at, linked", [
    ("2026-11-26T00:00:00Z", True), ("2026-11-24T00:00:00Z", False), ("", False),
])
def test_a_link_from_an_old_search_is_not_used(found_at, linked):
    out = _source_after(_journey("Sweny's Pharmacy"), _place("Sweny's Pharmacy", SWENY, found_at=found_at))
    assert out == (SWENY if linked else "Chapter 5")


def test_the_page_behind_most_passages_comes_first():
    text = "- Sweny's Pharmacy\n  scene one\n  scene two"
    finding = SavedFinding(
        key="k", agent="a", model="m", work_id="w", text=text, found_at="x",
        sources=[ResearchSource(uri=TOWER), ResearchSource(uri=SWENY)],
        supports=[ResearchSupport(start=0, end=18, sources=[0, 1]), ResearchSupport(start=20, end=30, sources=[1])],
    )
    assert [s.uri for s in _backing("Sweny's Pharmacy", finding)] == [SWENY, TOWER]


# --- through discover() and compose() -------------------------------------------


def _desk(monkeypatch, **config):
    """The landmark research names two places on two lines, each line backed by its own page."""
    desk = FlowDesk(monkeypatch, research_store_enabled=True, **config)
    lines = ["Sweny's Pharmacy, Lincoln Place: Bloom buys soap.", "Martello Tower, Sandycove: Buck shaves."]
    desk.answers["landmark_researcher"] = "\n".join(lines)
    desk.answers["landmark_formatter"] = {"landmarks": [
        {"name": "Sweny's Pharmacy", "city": "Dublin", "connection": "Bloom buys soap.", "landmark_type": "in_book"},
        {"name": "Martello Tower", "city": "Dublin", "connection": "Buck shaves.", "landmark_type": "in_book"},
    ]}
    for stop in desk.answers["trip_composer"]["itinerary"]["cities"][0]["stops"]:
        stop.update(match_type="literal", grounding_source="Chapter 5")
    real = world._answer

    def answer(text, searched=True, **fields):
        response = real(text, searched=searched, **fields)
        if text == desk.answers["landmark_researcher"]:
            cut = len(lines[0])
            response.grounding_metadata.grounding_chunks = [
                types.GroundingChunk(web=types.GroundingChunkWeb(title="t", uri=u)) for u in (TOWER, SWENY)
            ]
            response.grounding_metadata.grounding_supports = [
                types.GroundingSupport(segment=types.Segment(start_index=a, end_index=b), grounding_chunk_indices=[i])
                for a, b, i in ((0, cut, 1), (cut + 1, len(text), 0))
            ]
        return response

    monkeypatch.setattr(world, "_answer", answer)
    return desk


async def _composed(desk):
    events, _ = await desk.run("discover", "Ulysses", "James Joyce")
    job = next(e.job_id for e in events if hasattr(e, "job_id"))
    events, _ = await desk.run("compose", job, [1])
    assert not errors(events)
    return {s["name"]: s["grounding_source"] for c in ready(events, ItineraryReady).itinerary["cities"] for s in c["stops"]}


async def test_a_composed_stop_carries_the_exact_link_of_its_place(monkeypatch):
    desk = _desk(monkeypatch)
    for _ in ("fresh", "saved"):
        with capture_logs() as logs:
            assert await _composed(desk) == {"Sweny's Pharmacy": SWENY, "Martello Tower": TOWER}
        (line,) = [e for e in logs if e["event"] == "source_links_attached"]
        assert (line["count"], line["total"]) == (2, 2)


async def test_the_switch_turns_the_links_off(monkeypatch):
    assert (await _composed(_desk(monkeypatch, source_link_max_age_days=0)))["Sweny's Pharmacy"] == "Chapter 5"


async def test_a_fault_costs_the_links_and_not_the_journey(monkeypatch):
    def broken(*_args):
        raise RuntimeError("bug")

    monkeypatch.setattr(ex, "attach_source_links", broken)
    assert (await _composed(_desk(monkeypatch)))["Sweny's Pharmacy"] == "Chapter 5"


def test_the_age_is_counted_from_the_search():
    recent = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    journey = _journey("Sweny's Pharmacy")
    assert attach_source_links(journey, [_place("Sweny's Pharmacy", SWENY, found_at=recent)], 30) == 1

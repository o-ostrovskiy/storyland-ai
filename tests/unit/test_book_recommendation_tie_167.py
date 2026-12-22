"""storyland-ai-private#167: the book-suggestions researcher runs on the research model, and a book that is tied to
nothing goes when 3 others have a tie.

The recorded reasons are those of the evals of 2026-12-16 (v15) and 2026-12-22 (v18), with the judge's verdicts.
"""

import json
from pathlib import Path

import pytest
from google.adk.tools import google_search

import core.executor as executor_module
from agents.book_ties import drop_untied_books, names_a_tie
from agents.orchestrator import create_book_recommendation_workflow
from core.cache_version import SIDE_FLOWS
from core.events import BookRecommendationsReady
from core.executor import APP_NAME, WorkflowExecutor
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from services.session_service import create_session_service

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "book_recommendation_reasons.json").read_text(encoding="utf-8"))
TRIPS = {c["eval_id"]: c for c in json.loads(
    Path("evaluation/book_recommendation_v1.evalset.json").read_text(encoding="utf-8"))["eval_cases"]}

LISBON = ("Night Train to Lisbon", ["Bern", "Lisbon"], ["reinventing a life", "the Salazar dictatorship", "melancholy"])
TIED = [
    {"title": "A", "reason": "A journalist changes under the Salazar regime."},
    {"title": "B", "reason": "The story walks through Lisbon at night."},
    {"title": "C", "reason": "A melancholic clerk writes down his days."},
]
STYLE = {"title": "Lea", "reason": "It has the same introspective style of writing as Night Train to Lisbon."}


def _titles(recs, trip=LISBON):
    return [r["title"] for r in drop_untied_books({"recommendations": recs}, *trip)["recommendations"]]


# --- the check ------------------------------------------------------------------


def test_on_the_recorded_reasons_it_drops_the_untied_ones_and_few_good_ones():
    bad, good = set(), set()
    for case in RECORDED:
        trip = TRIPS[case["eval_id"]]
        kept = _titles(case["books"], (trip["book_title"], trip["destinations"], trip["themes"]))
        assert len(kept) >= 3
        for book in case["books"]:
            if book["title"] not in kept:
                (good if book["reason_ok"] else bad).add((case["run"], book["title"]))
    assert bad == {("v15", "The Days of Abandonment"), ("v15", "Lea"), ("v15", "Exciting Times"), ("v18", "Lea")}
    # The cost: 2 of the 91 good reasons say the theme in other words.
    assert good == {("v15", "Swimming to Elba"), ("v15", "A Farewell to Arms")}


def test_an_untied_book_goes_only_when_three_others_have_a_tie():
    assert _titles([*TIED, STYLE]) == ["A", "B", "C"]
    assert _titles([*TIED[:2], STYLE]) == ["A", "B", "Lea"]


def test_the_readers_own_title_is_not_a_tie():
    assert not names_a_tie(STYLE["reason"], *LISBON)
    assert not names_a_tie("As moving as Middlemarch.", "Middlemarch: A Study of Provincial Life", ["Coventry"], ["provincial"])


def test_a_short_title_is_not_cut_out_of_other_words():
    assert names_a_tie("Two friends in Italy.", "It", ["Italy"], ["fear"])


def test_a_title_that_is_a_journey_city_does_not_hide_the_city():
    assert names_a_tie("Set in Istanbul, it follows a street seller.", "Istanbul: Memories and the City", ["Istanbul"], ["memory"])
    assert names_a_tie("A baker's life in Paris.", "Paris: The Novel", ["Paris"], ["family"])


@pytest.mark.parametrize("reason,city", [
    ("It is set in New York during Prohibition.", "New York City"),
    ("A family in Malaga.", "Málaga, Spain"),
    ("Life in São Tomé.", "Sao Tome"),
    ("A clerk in St. Petersburg.", "Saint Petersburg"),
    ("A clerk in Saint Petersburg.", "St. Petersburg"),
    ("A weaver in Lodz.", "Łódź"),
    ("A winter in Tromso.", "Tromsø"),
    ("A poet in Xi'an.", "Xi'an"),
    ("舞台は 東京 です", "東京"),
    ("From Naples to the Amalfi Coast.", "Naples and the Amalfi Coast"),
])
def test_a_city_is_found_in_other_spellings(reason, city):
    assert names_a_tie(reason, "X", [city], [])


def test_a_common_word_of_a_theme_is_not_a_tie():
    assert not names_a_tie("This work changes the life of its readers.", "X", [], ["work and identity", "reinventing a life"])


@pytest.mark.parametrize("theme,reason", [
    ("World War II", "A nurse survives World War II."),
    ("war", "A family lives through the war."),
    ("the horrors of war", "The horror of the trenches."),
])
def test_a_theme_of_common_words_counts_when_all_of_it_is_there(theme, reason):
    assert names_a_tie(reason, "X", [], [theme])
    assert not names_a_tie("A quiet book about the world of bees.", "X", [], [theme])


def test_a_function_word_of_a_theme_is_not_a_tie():
    reason = "It has the same introspective style, perfect for readers across the world who loved the prose."
    assert not names_a_tie(reason, "X", [], ["the search for identity"])
    assert not names_a_tie("Prose for readers across generations.", "X", [], ["belonging across cultures"])


def test_a_higher_configured_minimum_keeps_the_answer_long_enough():
    books = {"recommendations": [*TIED, STYLE]}
    assert drop_untied_books(books, *LISBON, floor=4) is books


def test_without_saved_themes_nothing_is_dropped():
    assert _titles([*TIED, STYLE], ("X", ["Lisbon"], [])) == ["A", "B", "C", "Lea"]


@pytest.mark.parametrize("data", [None, {}, {"recommendations": None}, {"recommendations": []}, "text"])
def test_an_unexpected_shape_is_left_alone(data):
    assert drop_untied_books(data, *LISBON) == data


# --- the model ------------------------------------------------------------------


def _agents(**kwargs):
    workflow = create_book_recommendation_workflow("base", google_search, "X", "Y", "Lisbon", "exile", **kwargs)
    return {a.name.rsplit("_", 1)[1]: a for edge in workflow.edges for a in edge if hasattr(a, "instruction")}


def test_the_research_model_reaches_only_the_researcher():
    agents = _agents(research_model="strong", research_thinking_level="low")
    assert (agents["researcher"].model, agents["formatter"].model) == ("strong", "base")
    assert agents["researcher"].generate_content_config.thinking_config.thinking_level.value == "LOW"
    assert getattr(agents["formatter"].generate_content_config, "thinking_config", None) is None


def test_without_one_both_agents_stay_on_the_shared_model():
    assert {a.model for a in _agents().values()} == {"base"}


def _executor(**config):
    return WorkflowExecutor(
        config=ExecutorConfig(model_name="base", google_api_key="k", **config),
        session_service=create_session_service(use_database=False),
    )


def test_only_the_book_suggestions_cache_follows_the_research_model():
    plain = _executor()._side_flow_versions
    strong = _executor(discovery_research_model_name="strong")._side_flow_versions
    thinking = _executor(discovery_research_model_name="strong", discovery_research_thinking_level="low")._side_flow_versions
    assert {flow for flow in SIDE_FLOWS if plain[flow] != strong[flow]} == {"recommend_books"}
    assert strong["recommend_books"] != thinking["recommend_books"]


# --- wired into the flow ----------------------------------------------------------


async def test_recommend_books_uses_the_research_model_and_drops_the_untied_book(monkeypatch):
    built = {}

    async def no_events(*args, **kwargs):
        return
        yield  # pragma: no cover

    async def no_usage(*args, **kwargs):
        return None

    monkeypatch.setattr(executor_module, "create_book_recommendation_workflow", lambda *a, **k: built.update(k))
    monkeypatch.setattr(executor_module, "pump_events", no_events)
    monkeypatch.setattr(executor_module, "collect_token_usage", no_usage)
    executor = _executor(discovery_research_model_name="strong", discovery_research_thinking_level="low", cache_enabled=False)
    monkeypatch.setattr(executor, "_build_runner", lambda *a, **k: object())
    monkeypatch.setattr(executor, "_create_langfuse_plugin", lambda *a, **k: None)
    title, cities, themes = LISBON
    await executor._session_service.create_session(app_name=APP_NAME, user_id="default", session_id="j", state={
        SessionStateKeys.BOOK_TITLE: title,
        SessionStateKeys.AUTHOR: "Pascal Mercier",
        SessionStateKeys.BOOK_CONTEXT: {"themes": themes},
        SessionStateKeys.FINAL_ITINERARY: {"cities": [{"name": c, "stops": []} for c in cities]},
        SessionStateKeys.BOOK_RECOMMENDATION_CHIP_ID: "chip",
        SessionStateKeys.LAST_BOOK_RECOMMENDATIONS: {"recommendations": [
            {"author": "Someone", "recommendation_basis": "author", **book} for book in [*TIED, STYLE]
        ]},
    })
    events = [e async for e in executor.recommend_books(job_id="j", action_id="chip", action_label="", action_prompt="")]
    (ready,) = [e for e in events if isinstance(e, BookRecommendationsReady)]
    assert [r["title"] for r in ready.recommendations] == ["A", "B", "C"]
    assert built["research_model"].model == "strong" and built["research_thinking_level"] == "low"

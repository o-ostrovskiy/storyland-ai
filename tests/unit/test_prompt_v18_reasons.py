"""Prompt v18 (2026-12-21): a reason a reader is given must have something behind it.

storyland-ai-private#167: in the book-suggestions eval of 2026-12-16 (v15, 5 of 10 books) all four bad reasons were
on books suggested for their author. Two named only the author's style, one was too general, and one gave the
suggested book the subject of the reader's book.
"""

import json
from pathlib import Path

from google.adk.tools import google_search

from agents.book_recommendation_agent import create_book_recommendation_agents
from agents.prompts import load_prompts

BOOK_AGENTS = ["book_recommendation_formatter", "book_recommendation_researcher"]
# storyland-team-os#78: films and series for a place (test_place_stories.py).
FILM_AGENTS = {"place_to_story_formatter", "place_to_story_researcher"}


def _version(version: str) -> dict:
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))


def _book_instructions() -> tuple[str, str]:
    """What the two agents are sent, through the factory and the current version."""
    agents = create_book_recommendation_agents(
        "gemini-test", google_search, book_title="Night Train to Lisbon", author="Pascal Mercier",
        destinations="Bern, Lisbon", themes="reinventing a life, melancholy",
    )
    return tuple(agent.instruction for agent in agents)


def test_v18_changes_only_the_agents_that_give_reasons():
    old, new = _version("v17"), _version("v18")
    assert set(new["agents"]) - set(old["agents"]) == FILM_AGENTS and set(old["agents"]) <= set(new["agents"])
    assert sorted(name for name in old["agents"] if old["agents"][name] != new["agents"][name]) == BOOK_AGENTS
    assert new["blocks"] == {**old["blocks"], "place_to_story_searches": new["blocks"]["place_to_story_searches"]}
    assert new["messages"] == {**old["messages"], **{k: new["messages"][k] for k in ("place_to_story", "place_to_story_again")}}


def test_both_book_agents_ask_for_a_tie_to_a_city_or_a_theme():
    for instruction in _book_instructions():
        assert "DESTINATIONS IN ITINERARY: Bern, Lisbon" in instruction
        assert "BOOK THEMES: reinventing a life, melancholy" in instruction
        assert "The same author" in instruction and "is not a tie" in instruction


def test_the_researcher_no_longer_offers_a_book_for_its_style():
    researcher, _ = _book_instructions()
    assert "Every candidate needs a TIE, whatever its basis" in researcher
    assert "literary style" not in researcher and "stylistic" not in researcher
    # The formatter cannot search, so the evidence for the tie has to be in the notes.
    assert "what in THIS book shows it" in researcher


def test_the_reason_names_the_tie_and_adds_nothing_about_the_suggested_book():
    _, formatter = _book_instructions()
    reason = formatter[formatter.index("- reason:"): formatter.index("- recommendation_basis:")]
    assert "a city from DESTINATIONS IN ITINERARY, or a theme from BOOK THEMES" in reason
    assert '"author" included' in reason
    assert "say what in the suggested book shows the tie" in reason
    assert "state only what the researcher's notes say about the suggested book" in reason
    assert "Never give it a subject because Night Train to Lisbon has that subject" in reason


def test_too_few_tied_books_are_filled_with_real_ones_and_no_made_up_tie():
    """The schema needs 3 books and the formatter cannot search, so the researcher has to hand the untied ones over."""
    researcher, formatter = _book_instructions()
    assert 'list a real book without a tie only when fewer than 3 of your books have one, and mark it "no tie"' in researcher
    assert "add the researcher's other real books until there are 3, and never make up a tie for them" in formatter
    assert "the reason for such a book says only what the notes say it is about" in formatter
    assert 'only a book the notes mark "no tie" is an exception' in formatter


def test_the_placeholders_for_a_missing_city_or_theme_are_not_a_tie():
    source = Path("core/flows/book_recommendations.py").read_text(encoding="utf-8")
    assert 'or "unknown"' in source and 'else "literary fiction"' in source
    for instruction in _book_instructions():
        assert '"unknown" is not a city and "literary fiction" is not a theme' in instruction
        assert "use a main theme of Night Train to Lisbon" in instruction


def test_v13s_rules_for_titles_names_and_invented_books_stand():
    old, new = (load_prompts(v).book_recommendation_formatter for v in ("v17", "v18"))
    for start, end in (("- title:", "- reason:"), ("- recommendation_basis:", "Return BookRecommendationsResult.")):
        assert old[old.index(start): old.index(end)] == new[new.index(start): new.index(end)]
    assert "NEVER invent a book" in new
    assert 'Never write "source book"' in new

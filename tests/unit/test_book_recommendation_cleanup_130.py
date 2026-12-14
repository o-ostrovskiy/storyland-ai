"""storyland-ai-private#130: book recommendations a reader can trust.

The first book-recommendation eval (Langfuse experiment
``bookrec_eval_20261210_164541``, prompt v12, flash-lite: 5/10 pass, no invented
book) failed on the text around real books: bracketed second titles and names
("Perlmann's Silence (Perlmanns Schweigen)", "Pascal Mercier (Peter Bieri)"),
"your source book" in a reason, and reasons with no concrete tie.

Two halves, both offline (no Gemini):
  1. ``clean_book_recommendations`` (the code backstop), run by the executor on
     the formatter's output before the reader sees it.
  2. Prompt v13 (current): the formatter's rules for title, author and reason.
"""

import json
from pathlib import Path

import core.executor as executor_module
from agents.book_recommendation_agent import (
    clean_book_recommendations,
    replace_source_book,
    strip_trailing_bracket,
)
from agents.prompts import CURRENT_PROMPT_VERSION, load_prompts
from core.events import BookRecommendationsReady
from core.executor import APP_NAME, WorkflowExecutor
from core.session_state import SessionStateKeys
from core.types import ExecutorConfig
from services.session_service import create_session_service


def _rec(title, author, reason="A reason tied to Lisbon.", description=None):
    return {
        "title": title,
        "author": author,
        "description": description,
        "published_date": None,
        "image_url": None,
        "reason": reason,
        "recommendation_basis": "destination",
    }


# ── 1. the cleanup ───────────────────────────────────────────────────────────


class TestTrailingBrackets:
    def test_the_three_cases_from_the_eval(self):
        assert strip_trailing_bracket("Perlmann's Silence (Perlmanns Schweigen)", field="title") == "Perlmann's Silence"
        assert strip_trailing_bracket("Pascal Mercier (Peter Bieri)", field="author") == "Pascal Mercier"
        assert strip_trailing_bracket("Banine (Umm-El-Banu Assadullayeva)", field="author") == "Banine"

    def test_square_brackets_and_trailing_space(self):
        assert strip_trailing_bracket("Night Train to Lisbon [Nachtzug nach Lissabon]  ", field="title") == "Night Train to Lisbon"

    def test_a_bracket_in_the_middle_stays(self):
        assert strip_trailing_bracket("The (Un)Lost Hours", field="title") == "The (Un)Lost Hours"
        assert strip_trailing_bracket("Things (Fall) Apart Again", field="title") == "Things (Fall) Apart Again"

    def test_a_title_that_is_only_a_bracket_stays_and_is_never_emptied(self):
        assert strip_trailing_bracket("(Untitled)", field="title") == "(Untitled)"
        assert strip_trailing_bracket("[ ]", field="title") == "[ ]"

    def test_a_plain_title_and_a_non_string_are_untouched(self):
        assert strip_trailing_bracket("Dead Souls", field="title") == "Dead Souls"
        assert strip_trailing_bracket(None, field="title") is None
        assert strip_trailing_bracket(42, field="title") == 42


class TestSourceBook:
    def test_every_spelling_becomes_the_title(self):
        book = "The Museum of Innocence"
        assert replace_source_book("Like your source book, it maps Istanbul.", book) == "Like The Museum of Innocence, it maps Istanbul."
        assert replace_source_book("It shares the source book's obsession.", book) == "It shares The Museum of Innocence's obsession."
        assert replace_source_book("Fans of this Source Book will love it.", book) == "Fans of The Museum of Innocence will love it."

    def test_a_title_with_a_backslash_is_inserted_literally(self):
        # Eng Lead fix-list @236b68a: as an re.sub replacement string, "\d" raised "bad escape"
        # and "\1" raised "invalid group reference", after the agent work was paid for.
        assert replace_source_book("Like your source book, it maps Istanbul.", r"Notes \d and \1") == r"Like Notes \d and \1, it maps Istanbul."
        assert replace_source_book("After the source book.", "A\\B") == "After A\\B."

    def test_text_without_it_and_a_blank_title_are_untouched(self):
        assert replace_source_book("Set in Istanbul.", "X") == "Set in Istanbul."
        assert replace_source_book("Like your source book.", "  ") == "Like your source book."
        assert replace_source_book(None, "X") is None


class TestCleanRecommendations:
    def test_titles_authors_and_reader_text_are_cleaned_in_place(self):
        data = {
            "recommendations": [
                _rec("Perlmann's Silence (Perlmanns Schweigen)", "Pascal Mercier (Peter Bieri)", "Unlike your source book, it stays in Lisbon."),
                _rec("Nazli's Journey", "Banine (Umm-El-Banu Assadullayeva)", description="Read it after the source book."),
                _rec("The (Un)Lost Hours", "A. Writer"),
            ]
        }
        out = clean_book_recommendations(data, "Night Train to Lisbon")
        assert out is data
        recs = out["recommendations"]
        assert [r["title"] for r in recs] == ["Perlmann's Silence", "Nazli's Journey", "The (Un)Lost Hours"]
        assert [r["author"] for r in recs] == ["Pascal Mercier", "Banine", "A. Writer"]
        assert recs[0]["reason"] == "Unlike Night Train to Lisbon, it stays in Lisbon."
        assert recs[1]["description"] == "Read it after Night Train to Lisbon."

    def test_an_empty_or_malformed_answer_is_returned_as_it_was(self):
        assert clean_book_recommendations(None, "X") is None
        assert clean_book_recommendations({}, "X") == {}
        assert clean_book_recommendations({"recommendations": None}, "X") == {"recommendations": None}
        assert clean_book_recommendations({"recommendations": "oops"}, "X") == {"recommendations": "oops"}
        mixed = {"recommendations": ["not a dict", {"title": None, "author": 3}]}
        assert clean_book_recommendations(mixed, "X") == {"recommendations": ["not a dict", {"title": None, "author": 3}]}
        assert clean_book_recommendations("a string", "X") == "a string"


# ── the executor runs it before the reader sees the books ────────────────────


async def test_recommend_books_sends_the_cleaned_books(monkeypatch):
    """Drive the real ``recommend_books`` with the agent run stubbed out: the
    formatter's answer is already in session state, as after a real run."""

    async def no_agent_events(*args, **kwargs):
        return
        yield  # pragma: no cover

    async def no_usage(*args, **kwargs):
        return None

    monkeypatch.setattr(executor_module, "create_book_recommendation_workflow", lambda *a, **k: object())
    monkeypatch.setattr(executor_module, "pump_events", no_agent_events)
    monkeypatch.setattr(executor_module, "collect_token_usage", no_usage)
    executor = WorkflowExecutor(
        config=ExecutorConfig(model_name="gemini-2.0-flash", google_api_key="test-key"),
        session_service=create_session_service(use_database=False),
        model=object(),
    )
    monkeypatch.setattr(executor, "_build_runner", lambda *a, **k: object())
    monkeypatch.setattr(executor, "_create_langfuse_plugin", lambda *a, **k: None)

    job_id = "job-recs-130"
    await executor._session_service.create_session(
        app_name=APP_NAME,
        user_id="default",
        session_id=job_id,
        state={
            SessionStateKeys.BOOK_TITLE: "Night Train to Lisbon",
            SessionStateKeys.AUTHOR: "Pascal Mercier",
            SessionStateKeys.FINAL_ITINERARY: {"cities": [{"name": "Lisbon", "stops": []}]},
            SessionStateKeys.BOOK_RECOMMENDATION_CHIP_ID: "books-chip-1",
            SessionStateKeys.LAST_BOOK_RECOMMENDATIONS: {
                "recommendations": [
                    _rec("Perlmann's Silence (Perlmanns Schweigen)", "Pascal Mercier (Peter Bieri)", "Like your source book, it is about a man who leaves."),
                    _rec("The Year of the Death of Ricardo Reis", "José Saramago"),
                    _rec("Nazli's Journey", "Banine (Umm-El-Banu Assadullayeva)"),
                ]
            },
        },
    )

    events = [
        e
        async for e in executor.recommend_books(
            job_id=job_id,
            action_id="books-chip-1",
            action_label="Find books like this",
            action_prompt="",
        )
    ]
    ready = [e for e in events if isinstance(e, BookRecommendationsReady)]
    assert len(ready) == 1, [type(e).__name__ for e in events]
    recs = ready[0].recommendations
    assert [r["title"] for r in recs][0] == "Perlmann's Silence"
    assert [r["author"] for r in recs] == ["Pascal Mercier", "José Saramago", "Banine"]
    assert recs[0]["reason"] == "Like Night Train to Lisbon, it is about a man who leaves."


# ── 2. prompt v13 ────────────────────────────────────────────────────────────


def _agents(version):
    return json.loads(Path(f"agents/prompts/{version}.json").read_text(encoding="utf-8"))["agents"]


def test_v13_is_current_and_changes_only_the_recommendation_formatter():
    assert CURRENT_PROMPT_VERSION == "v13"
    v12, v13 = _agents("v12"), _agents("v13")
    assert set(v12) == set(v13)
    assert [name for name in v12 if v12[name] != v13[name]] == ["book_recommendation_formatter"]


def test_v13_formatter_asks_for_a_tie_plain_names_and_the_title():
    text = load_prompts("v13").book_recommendation_formatter
    assert "name ONE concrete tie" in text
    assert "state only facts about either book that the researcher's notes contain" in text
    assert "No brackets, no original-language title" in text
    assert "The name printed on the cover (the pen name)" in text
    assert 'Never write "source book"' in text
    assert "SOURCE BOOK:" not in text, "the label itself primed the model to say it"


def test_v13_formatter_still_formats_with_its_four_fields():
    text = load_prompts("v13").book_recommendation_formatter.format(
        book_title="Night Train to Lisbon", author="Pascal Mercier", destinations="Lisbon", themes="exile"
    )
    assert "THE READER'S BOOK: Night Train to Lisbon by Pascal Mercier" in text
    assert "call the reader's book by its title, Night Train to Lisbon" in text

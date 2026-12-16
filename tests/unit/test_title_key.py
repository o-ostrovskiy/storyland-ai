"""ADR #54: the spellings of one title share a Discovery key, and two books never do."""

import pytest

from agents.prompts import load_prompts
from agents.saved_research import work_id
from common.title_key import title_key
from core.executor import WorkflowExecutor
from models.work import WorkRef
from tests.unit.test_research_store import _keys

KEY = WorkflowExecutor._discovery_cache_key
AUTHOR = "Daphne du Maurier"


@pytest.mark.parametrize(
    "typed",
    [
        "Rebecca", " REBECCA ", "Rebecca.", "Rebecca: A Novel", "Rebecca:a novel", "Rebecca - A Novel",
        "Rebecca — a novel", "Rebecca: Novel", "Rébecca", "Rébecca",
    ],
)
def test_one_book_has_one_key(typed):
    assert title_key(typed) == "rebecca"
    assert KEY(typed, AUTHOR, None) == KEY("Rebecca", AUTHOR, None)


@pytest.mark.parametrize(
    "one, other",
    [
        ("Les Misérables", "Les Miserables"),
        ("Pride & Prejudice", "Pride and Prejudice"),
        ("Catch-22", "Catch 22"),
        ("The Handmaid’s Tale", "The Handmaid's Tale"),
        ("The Hobbit, or There and Back Again", "The Hobbit: or There and Back  Again"),
        ("Мёртвые души", "Мертвые души"),
    ],
)
def test_accents_and_punctuation_do_not_split_a_title(one, other):
    assert title_key(one) == title_key(other)


@pytest.mark.parametrize(
    "one, other",
    [
        ("Mistborn: The Final Empire", "Mistborn: The Well of Ascension"),
        ("Dune", "Dune: Messiah"),
        ("Dune", "Dune Messiah"),
        ("Maus I: A Survivor's Tale", "Maus II: A Survivor's Tale"),
        ("The Lottery", "The Lottery: Stories"),
        ("Henry IV - Part 1", "Henry IV - Part 2"),
        ("Rebecca", "Rebecca: A Novel of Suspense"),
        ("Rebecca", "Rebecca A Novel"),
        ("The Stranger", "Stranger"),
        ("A Room", "Room"),
        ("C", "C++"),
        ("C", "C#"),
        ("It", "I.T."),
        ("", "..."),
        ("...", "!!!"),
        (": A Novel", ""),
        # Marks that are letters, not accents.
        ("Мой дом", "Мои дом"),
        ("कि", "की"),
        ("がく", "かく"),
    ],
)
def test_two_titles_have_two_keys(one, other):
    assert title_key(one) != title_key(other)


def test_the_same_title_by_another_author_is_another_book():
    assert KEY("Paris: A Novel", "Edward Rutherfurd", None) != KEY("Paris", "Julian Green", None)


@pytest.mark.parametrize("title", ["Rebecca", "A Gentleman in Moscow", "1984", "Война и мир", "雪国", "파친코"])
def test_a_plain_title_keeps_the_key_it_had(title):
    assert title_key(title) == title.strip().lower()


def test_saved_research_agrees_with_the_discovery_key():
    prompts = load_prompts()
    book = WorkRef(kind="book", title="Rebecca", creator=AUTHOR)
    typed = book.model_copy(update={"title": "REBECCA: A Novel"})
    assert work_id(typed) == work_id(book)
    assert _keys(prompts, work=typed) == _keys(prompts, work=book)
    other = book.model_copy(update={"title": "Jamaica Inn"})
    assert not set(_keys(prompts, work=other).values()) & set(_keys(prompts, work=book).values())

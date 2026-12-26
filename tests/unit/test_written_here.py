"""An "the author wrote it here" claim needs dates that fit (storyland-ai-private#170, point 1)."""

import copy

import pytest
from structlog.testing import capture_logs

from core.events import ItineraryReady
from core.guardrails.written_here import (
    is_writing_claim,
    publication_years,
    split_sentences,
    weaken_unsupported_writing_claims,
)
from tests.unit.test_side_flow_cache import FlowDesk, errors, job_of, ready

AUTHOR, TITLE = "Charles Dickens", "A Tale of Two Cities"


@pytest.fixture(autouse=True)
def _no_setting(monkeypatch):
    monkeypatch.delenv("WRITTEN_HERE_CHECK", raising=False)


# The stop as it was on the site, 2026-12-20.
SENTENCE = "Charles Dickens wrote segments of the novel while working inside this structure."
CHALET = {"name": "Dickens's Swiss Chalet at Eastgate House", "reason": SENTENCE, "match_type": "historical",
          "grounding_source": "Eastgate House archive records", "book_hook": "Where Dickens wrote the novel.", "notes": None}


def _checked(stop, *about, book="", author=AUTHOR, title=TITLE, name=None):
    stop = copy.deepcopy(stop)
    landmarks = {"landmarks": [{"name": name or stop["name"], "city": "Rochester", "connection": a} for a in about]}
    context = {"primary_locations": ["London"], "themes": ["sacrifice"], "time_period": book or None}
    weaken_unsupported_writing_claims({"cities": [{"stops": [stop]}]}, [context, landmarks], author, title)
    return stop


@pytest.mark.parametrize("mode", ["research", "dates"])
@pytest.mark.parametrize("about, book", [
    # The gift of 1864 against the novel of 1859.
    ("The chalet was a gift to Dickens in 1864, and he wrote the novel in it.", "The novel was published in 1859."),
    ("Dickens had his writing desk in the chalet.", ""),  # no dates, and nothing about this novel
    # What he did write there: another novel is no support for this one.
    ("Dickens wrote his novel The Mystery of Edwin Drood in the chalet.", ""),
    ("Dickens wrote the novel “Great Expectations” here in 1860.", ""),
    ("Dickens kept the chalet from 1864 to 1870.", "Published in 1859."),
    ("Dickens rented the house from 1830 to 1835.", "Published in 1859."),
])
def test_the_chalet_claim_is_taken_out_in_both_settings(monkeypatch, mode, about, book):
    monkeypatch.setenv("WRITTEN_HERE_CHECK", mode)
    out = _checked(CHALET, about, book=book)
    assert "while working inside" not in out["reason"] and out["book_hook"] is None
    assert (out["match_type"], out["grounding_source"]) == ("vibe", None)


def test_with_no_research_line_the_sentence_loses_its_place():
    assert _checked(CHALET, "")["reason"] == "Charles Dickens wrote segments of the novel."


def test_a_claim_the_research_makes_without_a_year(monkeypatch):
    """Olga, 2026-12-25: "Yes, softer first". Kept by default, dropped under ``dates``."""
    sentence = "Jane Austen wrote Emma in this house."
    stop = {**CHALET, "name": "Jane Austen's House", "reason": sentence, "book_hook": None}
    for title in ("Emma", "Emma: A Novel"):
        assert _checked(stop, sentence, author="Jane Austen", title=title) == stop
        monkeypatch.setenv("WRITTEN_HERE_CHECK", "dates")
        out = _checked(stop, sentence, author="Jane Austen", title=title)
        assert (out["reason"], out["match_type"]) == ("Jane Austen wrote Emma.", "vibe")
        monkeypatch.delenv("WRITTEN_HERE_CHECK")


@pytest.mark.parametrize("mode", ["research", "dates"])
@pytest.mark.parametrize("about, book", [
    ("Dickens wrote the novel here in 1859.", ""),
    ("Dickens wrote A Tale of Two Cities here between 1858 and 1859.", "Published in 1859."),
    ("Dickens lived in the house from 1856 to 1870.", "The 1859 novel is about sacrifice."),
])
def test_dates_that_fit_keep_the_claim_in_both_settings(monkeypatch, mode, about, book):
    monkeypatch.setenv("WRITTEN_HERE_CHECK", mode)
    assert _checked(CHALET, about, book=book) == CHALET


def test_only_the_claim_goes_when_the_text_says_more():
    stop = {**CHALET, "reason": f"The chalet stands in the garden of Eastgate House. {SENTENCE}"}
    out = _checked(stop, "")
    assert out["reason"] == "The chalet stands in the garden of Eastgate House."
    assert out["match_type"] == "historical"


def test_another_places_dates_never_support_the_claim():
    out = _checked(CHALET, "Dickens wrote the novel here in 1859.", name="Tavistock House")
    assert out["match_type"] == "vibe"


@pytest.mark.parametrize("sentence, claim", [
    (SENTENCE, True), ("Where Dickens wrote the novel.", True), ("The author wrote it here.", True),
    ("Dickens wrote letters to his friend here.", False),
    ("Dr. Manette writes his letter in this room.", False),
    ("Dickens walked here at night.", False), ("Dickens wrote the novel in 1859.", False),
])
def test_what_counts_as_the_claim(sentence, claim):
    assert is_writing_claim(sentence, AUTHOR, TITLE) is claim


def test_the_settings(monkeypatch):
    undated = "Dickens wrote the novel in the chalet."
    late = "Dickens got the chalet in 1864 and wrote the novel in it."
    for mode, undated_kept in ((None, True), ("research", True), ("a typo", True), ("dates", False)):
        if mode:
            monkeypatch.setenv("WRITTEN_HERE_CHECK", mode)
        assert (_checked(CHALET, undated) == CHALET) is undated_kept, mode
        assert _checked(CHALET, late, book="Published in 1859.")["match_type"] == "vibe", mode
    monkeypatch.setenv("WRITTEN_HERE_CHECK", "off")
    assert _checked(CHALET, late, book="Published in 1859.") == CHALET


async def test_a_composed_journey_never_shows_it_fresh_or_saved(monkeypatch):
    desk = FlowDesk(monkeypatch)
    (stop,) = desk.answers["trip_composer"]["itinerary"]["cities"][0]["stops"]
    stop.update(reason="James Joyce wrote the novel while he sat in this room.", match_type="historical")
    for _ in ("fresh", "saved"):
        events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
        events, _calls = await desk.run("compose", job_of(events), [1])
        assert not errors(events)
        shown = next(s for s in ready(events, ItineraryReady).itinerary["cities"][0]["stops"])
        assert (shown["reason"], shown["match_type"]) == ("Bloom buys lemon soap here.", "vibe")


# --- sentences and years (review of the P2 run) -----------------------------------

FROM_1859 = "A Tale of Two Cities was published in 1859."


@pytest.mark.parametrize("text, sentences", [
    ("C.S. Lewis wrote the book here. The garden has a pond.", ["C.S. Lewis wrote the book here.", "The garden has a pond."]),
    ("He lived in St. Petersburg. Then he left!", ["He lived in St. Petersburg.", "Then he left!"]),
    ("Mr. Darcy meets J. K. Smith at No. 48 Doughty St. The house is open.",
     ["Mr. Darcy meets J. K. Smith at No. 48 Doughty St.", "The house is open."]),
    ("One sentence with no end", ["One sentence with no end"]), ("Is it? “Yes.” He nods.", ["Is it?", "“Yes.”", "He nods."]),
    ("Готово. Он ушёл.", ["Готово.", "Он ушёл."]), ("", []),
])
def test_a_period_in_a_name_ends_no_sentence(text, sentences):
    assert split_sentences(text) == sentences


@pytest.mark.parametrize("reason, about, author, title, left", [
    ("C.S. Lewis wrote the book here. The garden has a pond.", "Lewis's home in Headington.", "C.S. Lewis",
     "The Lion, the Witch and the Wardrobe", "The garden has a pond."),
    ("Dostoevsky wrote the novel here in St. Petersburg while deep in debt. The rooms are kept as they were.",
     "The writer's last apartment, now a museum.", "Fyodor Dostoevsky", "The Brothers Karamazov",
     "The rooms are kept as they were."),
])
def test_a_claim_is_cut_as_a_whole_sentence(reason, about, author, title, left):
    assert _checked({**CHALET, "reason": reason, "book_hook": None}, about, author=author, title=title)["reason"] == left


@pytest.mark.parametrize("reason", [
    "Here Charles Dickens wrote the novel.",  # nothing is left before the place
    "The guide says: “The study is small. Charles Dickens wrote the novel here.",  # a quote that never closes
])
def test_a_claim_that_cannot_be_cut_cleanly_is_left_and_logged(reason):
    stop = {**CHALET, "reason": reason, "book_hook": None}
    with capture_logs() as logs:
        assert _checked(stop, "") == stop
    assert [e["event"] for e in logs] == ["writing_claims_left_uncut"]


TRUE_CLAIMS = [
    # The year is the museum's.
    ("Dickens wrote Oliver Twist here while living at 48 Doughty Street.",
     "Dickens's home, now the Charles Dickens Museum (opened 1925), where he wrote Oliver Twist and Nicholas Nickleby.",
     AUTHOR, "Oliver Twist", "Oliver Twist was published in 1838."),
    # The earlier year is another book's.
    ("Dickens wrote A Tale of Two Cities here.",
     "Dickens lived at Tavistock House from 1851 to 1860 and wrote A Tale of Two Cities here.", AUTHOR, TITLE,
     "After his 1837 novel The Pickwick Papers, Dickens published A Tale of Two Cities in 1859."),
    # It names no book, so it is not a claim about this one.
    ("Hemingway wrote here every morning in the studio above the pool house.",
     "Ernest Hemingway's home from 1931 to 1939.", "Ernest Hemingway", "The Old Man and the Sea",
     "The Old Man and the Sea was published in 1952."),
    ("Hemingway wrote much of The Sun Also Rises at this café.",
     "Café where Hemingway worked on The Sun Also Rises in 1925.", "Ernest Hemingway", "The Sun Also Rises",
     "Published in 1926."),
    ("J.K. Rowling wrote early chapters of the book here.",
     "Cafe where J.K. Rowling wrote parts of the early Harry Potter novels.", "J.K. Rowling",
     "Harry Potter and the Philosopher's Stone", ""),
    ("Tolstoy wrote the novel here over six years.",
     "Tolstoy's estate, where he was born in 1828 and wrote War and Peace and Anna Karenina.", "Leo Tolstoy",
     "Anna Karenina", ""),
    # Bought late, restored later: the research names the book, and no year says when he came.
    ("Dickens wrote A Tale of Two Cities here.",
     "Restored in 1990 and listed in 1954. Dickens wrote A Tale of Two Cities in this house.", AUTHOR, TITLE, FROM_1859),
]


@pytest.mark.parametrize("reason, about, author, title, book", TRUE_CLAIMS)
def test_a_year_of_something_else_takes_no_true_claim(reason, about, author, title, book):
    stop = {**CHALET, "reason": reason, "book_hook": None}
    assert _checked(stop, about, book=book, author=author, title=title) == stop


@pytest.mark.parametrize("texts, years", [
    ([FROM_1859], {1859}), (["The 1859 novel is about sacrifice."], {1859}), (["A Tale of Two Cities (1859)"], {1859}),
    (["In 1859 Dickens published A Tale of Two Cities."], {1859}), (["First published in 1859."], {1859}),
    (["His 1837 novel The Pickwick Papers made him famous."], set()),
    (["His 1837 novel, The Pickwick Papers, made him famous."], set()),
    (["The 1837 novel, The Pickwick Papers, came first."], set()),
    (["The novel was published in 1859."], {1859}), (["A Tale of Two Cities (published in 1859)"], {1859}),
    (["A Tale of Two Cities, first serialized in 1859, sold well."], {1859}),
    (["The Pickwick Papers was published in 1837."], set()),
    (["Dickens published A Tale of Two Cities and moved to Kent in 1860."], set()),
    (["The story opens in 1775."], set()),
])
def test_a_year_belongs_to_the_book_only_when_the_text_ties_it(texts, years):
    assert publication_years(texts, TITLE, AUTHOR) == years


# --- the years the researchers record from prompt v20 on ---


def _recorded(stop, published="1859", **site):
    stop = copy.deepcopy(stop)
    sites = {"author_sites": [{"name": stop["name"], "type": "house", "city": "Rochester", **site}], "book_published": published}
    weaken_unsupported_writing_claims({"cities": [{"stops": [stop]}]}, [sites], AUTHOR, TITLE)
    return stop


@pytest.mark.parametrize("mode", ["research", "dates"])
@pytest.mark.parametrize("site, kept", [
    ({"author_years": "1864 to 1870"}, False),
    # The research repeats the false claim, and the years contradict it.
    ({"author_years": "from 1864 until his death in 1870", "written_here": "Dickens wrote A Tale of Two Cities here."}, False),
    ({"author_years": "1851 to 1860"}, True),
    ({"author_years": "1856 until his death in 1870", "written_here": "Dickens wrote the novel here."}, True),
    ({"written_here": "Dickens wrote The Mystery of Edwin Drood here in 1870."}, False),
    # The museum's year and the author's birth are not his years there.
    ({"author_years": "museum opened 1864, born 1812"}, False),
    ({"author_years": None}, False),
])
def test_recorded_years_decide_in_both_settings(monkeypatch, mode, site, kept):
    monkeypatch.setenv("WRITTEN_HERE_CHECK", mode)
    assert (_recorded(CHALET, **site) == CHALET) is kept


def test_a_museums_year_never_contradicts_a_true_claim():
    site = {"author_years": "museum opened 1925", "written_here": "Dickens wrote A Tale of Two Cities here."}
    assert _recorded(CHALET, **site) == CHALET
    assert _recorded(CHALET, published=None, author_years="1864 to 1870", written_here=site["written_here"]) == CHALET


async def test_the_recorded_years_reach_the_check_from_a_discovery(monkeypatch):
    desk = FlowDesk(monkeypatch)
    (stop,) = desk.answers["trip_composer"]["itinerary"]["cities"][0]["stops"]
    stop.update(name="Martello Tower", match_type="historical", reason="The tower opens the novel. James Joyce wrote the novel in this room.")
    site = {"name": "Martello Tower", "type": "museum", "city": "Dublin", "written_here": "James Joyce wrote Ulysses here."}
    for years, kept in (("1930 to 1935", False), ("1918 to 1922", True)):
        # 1922 as a number: a model may answer so, and the discovery must not fail.
        desk.answers["author_formatter"] = {"author_sites": [{**site, "author_years": years}], "book_published": 1922}
        await desk.executor._discovery_cache.clear()
        await desk.executor._compose_cache.clear()
        events, _calls = await desk.run("discover", "Ulysses", "James Joyce")
        events, _calls = await desk.run("compose", job_of(events), [1])
        out = ready(events, ItineraryReady).itinerary["cities"][0]["stops"][0]
        assert ("wrote the novel" in out["reason"]) is kept, years


def test_the_researchers_are_asked_for_the_years():
    from agents.prompts import load_prompts

    prompts, old = load_prompts("v20"), load_prompts("v19")
    for agent, words in {
        "author_researcher": ("PUBLICATION YEAR", "never estimate them", "only when a source says that it was written at this place"),
        "author_formatter": ("author_years:", "written_here:", "book_published"),
        "landmark_researcher": ("the author had it from 1864 to 1870",), "landmark_formatter": ("author_years:",),
        "trip_composer": ("author_years start after book_published",),
    }.items():
        assert all(w in getattr(prompts, agent) and w not in getattr(old, agent) for w in words), agent


# --- a title that is a series (review of 2026-12-26) ---

HOTEL = {"name": "The Balmoral", "match_type": "historical", "grounding_source": "x", "book_hook": None, "notes": None}
LAST = "J.K. Rowling finished Harry Potter and the Deathly Hallows here in 2007."


def _series(title, reason, written=LAST, published="1997", years="2007", author="J.K. Rowling"):
    stop = {**HOTEL, "reason": reason}
    site = {"name": "The Balmoral", "type": "hotel", "city": "Edinburgh", "author_years": years, "written_here": written}
    weaken_unsupported_writing_claims({"cities": [{"stops": [stop]}]}, [{"author_sites": [site], "book_published": published}], author, title)
    return stop["match_type"] == "historical"


@pytest.mark.parametrize("mode", ["research", "dates"])
@pytest.mark.parametrize("title, reason, written", [
    # One year stands for seven books, so a later place contradicts nothing.
    ("Harry Potter", "J.K. Rowling finished the last Harry Potter book in this hotel.", LAST),
    ("Harry Potter", "J.K. Rowling finished Harry Potter here.", LAST),
    ("The Harry Potter Series", "J.K. Rowling finished the story here.", LAST),
    ("Neapolitan Novels", "Elena Ferrante wrote the third volume of the novel here.", "Ferrante wrote the third volume here in 2007."),
])
def test_a_later_place_does_not_contradict_a_series(monkeypatch, mode, title, reason, written):
    monkeypatch.setenv("WRITTEN_HERE_CHECK", mode)
    assert _series(title, reason, written, author="Elena Ferrante" if "Ferrante" in reason else "J.K. Rowling")


@pytest.mark.parametrize("title, reason, written", [
    # The first volume alone came out before she came there.
    ("Harry Potter and the Philosopher's Stone", "J.K. Rowling wrote the book here.", LAST),
    ("Harry Potter and the Philosopher's Stone", "J.K. Rowling wrote the book here.", "J.K. Rowling wrote the book here."),
    # Nothing says that it is a series.
    ("Emma", "J.K. Rowling wrote Emma here.", "J.K. Rowling wrote Emma here."),
])
def test_a_single_book_is_still_contradicted(title, reason, written):
    assert not _series(title, reason, written)

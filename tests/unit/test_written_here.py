"""An "the author wrote it here" claim needs dates that fit (storyland-ai-private#170, point 1)."""

import copy

import pytest

from core.events import ItineraryReady
from core.guardrails.written_here import is_writing_claim, weaken_unsupported_writing_claims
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

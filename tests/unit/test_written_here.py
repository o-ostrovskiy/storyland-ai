"""An "the author wrote it here" claim needs dates that fit (storyland-ai-private#170, point 1)."""

import copy

import pytest

from core.events import ItineraryReady
from core.guardrails.written_here import is_writing_claim, weaken_undated_writing_claims
from tests.unit.test_side_flow_cache import FlowDesk, errors, job_of, ready

AUTHOR, TITLE = "Charles Dickens", "A Tale of Two Cities"
# The stop as it was on the site, 2026-12-20.
SENTENCE = "Charles Dickens wrote segments of the novel while working inside this structure."
CHALET = {"name": "Dickens's Swiss Chalet at Eastgate House", "reason": SENTENCE, "match_type": "historical",
          "grounding_source": "Eastgate House archive records", "book_hook": "Where Dickens wrote the novel.", "notes": None}


def _checked(stop, *about, book="", author=AUTHOR, title=TITLE, name=None):
    stop = copy.deepcopy(stop)
    landmarks = {"landmarks": [{"name": name or stop["name"], "city": "Rochester", "connection": a} for a in about]}
    context = {"primary_locations": ["London"], "themes": ["sacrifice"], "time_period": book or None}
    weaken_undated_writing_claims({"cities": [{"stops": [stop]}]}, [context, landmarks], author, title)
    return stop


@pytest.mark.parametrize("about, book", [
    # The gift of 1864 against the novel of 1859.
    ("The chalet was a gift to Dickens in 1864, and he wrote the novel in it.", "The novel was published in 1859."),
    ("Dickens had his writing desk in the chalet.", ""),  # no dates, and nothing about this novel
    ("Dickens wrote the novel in the chalet.", ""),  # says so, with no date
    ("Dickens kept the chalet from 1864 to 1870.", "Published in 1859."),
    ("Dickens rented the house from 1830 to 1835.", "Published in 1859."),
])
def test_the_chalet_claim_is_taken_out(about, book):
    out = _checked(CHALET, about, book=book)
    assert "while working inside" not in out["reason"] and out["book_hook"] is None
    assert (out["match_type"], out["grounding_source"]) == ("vibe", None)


def test_with_no_research_line_the_sentence_loses_its_place():
    assert _checked(CHALET, "")["reason"] == "Charles Dickens wrote segments of the novel."


@pytest.mark.parametrize("about, book", [
    ("Dickens wrote the novel here in 1859.", ""),
    ("Dickens wrote A Tale of Two Cities here between 1858 and 1859.", "Published in 1859."),
    ("Dickens lived in the house from 1856 to 1870.", "The 1859 novel is about sacrifice."),
])
def test_dates_that_fit_keep_the_claim(about, book):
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
    monkeypatch.setenv("WRITTEN_HERE_CHECK", "research")
    assert _checked(CHALET, undated) == CHALET
    late = "Dickens got the chalet in 1864 and wrote the novel in it."
    assert _checked(CHALET, late, book="Published in 1859.")["match_type"] == "vibe"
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

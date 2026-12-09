"""QA 2026-12-09: an author site or visitor experience is never "in the book",
and a stop's source never names our own research stage.

Rebecca's journey labeled the "Daphne du Maurier Literary Centre" ``literal``
("In the book"), and stop sources read "Discovery research notes that…".
"""

from types import SimpleNamespace

from core.extraction import extract_itinerary_from_response
from core.guardrails.author_site_labels import cap_literal_on_author_sites
from core.prompts import build_composition_prompt

LANDMARKS = {
    "landmarks": [
        {"name": "Menabilly", "city": "Fowey", "connection": "The model for Manderley", "landmark_type": "model"},
        {"name": "Fowey Town Quay", "city": "Fowey", "connection": "Mrs de Winter sails", "landmark_type": "in_book"},
        {
            "name": "Daphne du Maurier Literary Centre",
            "city": "Fowey",
            "connection": "A visitor centre about the author",
            "landmark_type": "experience",
        },
    ]
}
AUTHOR_SITES = {"author_sites": [{"name": "Ferryside", "type": "home", "city": "Bodinnick"}]}


def _stop(name, match_type="literal"):
    return {
        "name": name,
        "type": "landmark",
        "reason": "r",
        "time_of_day": "morning",
        "match_type": match_type,
        "grounding_source": "Fowey walking-tour site",
    }


def _journey(*stops, city="Fowey"):
    return {
        "cities": [{"name": city, "country": "UK", "days_suggested": 1, "overview": "o", "stops": list(stops)}],
        "summary_text": "s",
    }


def _types(it):
    return [(s["name"], s["match_type"]) for c in it["cities"] for s in c["stops"]]


class TestCapLiteralOnAuthorSites:
    def test_the_literary_centre_and_the_author_home_are_not_in_the_book(self):
        it = _journey(
            _stop("Daphne du Maurier Literary Centre"),
            _stop("Ferryside"),
            _stop("Fowey Town Quay"),
            _stop("Menabilly", "historical"),
        )
        cap_literal_on_author_sites(it, LANDMARKS, AUTHOR_SITES, author="Daphne du Maurier")
        assert _types(it) == [
            ("Daphne du Maurier Literary Centre", "historical"),
            ("Ferryside", "historical"),
            ("Fowey Town Quay", "literal"),
            ("Menabilly", "historical"),
        ]

    def test_the_authors_name_alone_does_not_make_a_match(self):
        # "Daphne du Maurier Literary Centre" vs a book place that also carries her name.
        it = _journey(_stop("Du Maurier's Readymoney Cove"))
        cap_literal_on_author_sites(it, LANDMARKS, AUTHOR_SITES, author="Daphne du Maurier")
        assert _types(it) == [("Du Maurier's Readymoney Cove", "literal")]

    def test_a_place_that_is_also_in_the_book_keeps_literal(self):
        landmarks = {
            "landmarks": [
                {"name": "Shakespeare and Company", "landmark_type": "experience"},
                {"name": "Shakespeare and Company bookshop", "landmark_type": "in_book"},
            ]
        }
        it = _journey(_stop("Shakespeare and Company"), city="Paris")
        cap_literal_on_author_sites(it, landmarks, None, author="Ernest Hemingway")
        assert _types(it) == [("Shakespeare and Company", "literal")]

    def test_labels_are_never_raised(self):
        it = _journey(_stop("Ferryside", "vibe"), _stop("Ferryside", "thematic"))
        cap_literal_on_author_sites(it, LANDMARKS, AUTHOR_SITES, author="Daphne du Maurier")
        assert _types(it) == [("Ferryside", "vibe"), ("Ferryside", "thematic")]

    def test_odd_shapes_never_raise(self):
        for holder in (None, {}, {"cities": ["x", {"stops": ["y", {"name": None, "match_type": "literal"}]}]}):
            assert cap_literal_on_author_sites(holder, LANDMARKS, AUTHOR_SITES) is holder
        it = _journey(_stop("Ferryside"))
        assert cap_literal_on_author_sites(it, "bad", 3) is it
        assert _types(it) == [("Ferryside", "literal")]


def _accessor(work_kind, itinerary, grounding_text):
    return SimpleNamespace(
        grounding_research_text=grounding_text,
        all_discovery_unverified=False,
        work_kind=work_kind,
        composer_envelope={"itinerary": itinerary, "suggestions": []},
        final_itinerary=None,
        last_expansion=None,
        book_context=None,
        landmark_discovery=LANDMARKS,
        author_sites=AUTHOR_SITES,
        author="Daphne du Maurier",
        unverified_discovery=(),
    )


class TestExtractionPath:
    def test_rebecca_literary_centre_leaves_as_historical(self):
        it = _journey(_stop("Daphne du Maurier Literary Centre"))
        itinerary, _ = extract_itinerary_from_response(
            None, _accessor("book", it, "Daphne du Maurier Literary Centre Fowey walking-tour site")
        )
        names = {s["name"]: s["match_type"] for c in itinerary["cities"] for s in c["stops"]}
        assert names["Daphne du Maurier Literary Centre"] == "historical"


class TestCompositionPromptSources:
    def test_the_prompt_never_calls_our_research_discovery_research(self):
        prompt = build_composition_prompt("Rebecca", "Daphne du Maurier", [{"region_id": 1}], landmark_discovery=LANDMARKS)
        assert "Grounded discovery research" not in prompt
        assert 'Never write "discovery research"' in prompt
        assert 'never "literal"' in prompt

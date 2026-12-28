"""A film's setting-only city keeps its evidenced stops (2026-12-09).

The case: *The Great Gatsby* (2013, Baz Luhrmann) was filmed in Sydney and is
set in New York. Discovery found both regions. On New York the composer once
returned three stops with no ``screen_claim``; ``drop_unclaimed_screen_stops``
(ADR #46) dropped all three and the reader got the book error "check the
spelling".

Two fixes are pinned here:

* ``claim_evidenced_setting_stops``: an unclaimed stop that already carries the
  full "set here" evidence (``literal``/``historical`` + a ``grounding_source``
  that survived the book-path check) in a city the context research names as a
  story location gets ``set_here``. A creator's hometown is not a story
  location and is still dropped (the Sarpsborg / Borgli case), and so is a
  ``vibe`` stop in the story's own city;
* a screen compose that still ends empty is ``ScreenJourneyEmpty`` with its
  own words, not discovery's ``NoRegions``.
"""

from types import SimpleNamespace

import pytest

from agents import work_prompts
from agents.work_prompts import SCREEN_PROMPT_VERSION, for_kind
from core.executor import SCREEN_JOURNEY_EMPTY, screen_journey_empty_message
from core.extraction import extract_itinerary_from_response
from core.guardrails.screen_claims import (
    claim_evidenced_setting_stops,
    demote_set_here_in_filming_only_cities,
    drop_unclaimed_screen_stops,
)
from core.guardrails.screen_regions import city_is_story_location, story_location_evidence

# Discovery's research for Gatsby 2013, as the live run of 2026-12-09 returned it.
GATSBY_CONTEXT = {
    "story_locations": [
        "Long Island, New York, United States",
        "New York City, New York, United States",
        "North Dakota, United States",
    ],
    "filming_locations": ["Sydney, New South Wales, Australia", "Centennial Park", "Richmond Polo Club"],
    "is_fictional_world": False,
}

# The Altruist (ai-private#106): only the director's hometown came back.
ALTRUIST_CONTEXT = {"story_locations": ["Oslo, Norway"], "filming_locations": ["Oslo"]}


def _stop(name, claim=None, match_type="literal", source="The climax in a Plaza suite", scene=None):
    return {
        "name": name,
        "type": "landmark",
        "reason": "r",
        "time_of_day": "morning",
        "screen_claim": claim,
        "match_type": match_type,
        "grounding_source": source,
        "filming_scene": scene,
    }


def _city(name, country, *stops):
    return {"name": name, "country": country, "days_suggested": 1, "overview": "o", "stops": list(stops)}


def _journey(*cities):
    return {"cities": list(cities), "summary_text": "s"}


def _names(itinerary):
    return [(c["name"], s["name"], s["screen_claim"]) for c in itinerary["cities"] for s in c["stops"]]


class TestStoryLocationEvidence:
    def test_a_bare_country_is_not_city_evidence(self):
        ctx = {"story_locations": ["Italy", "Rome", "Palermo, Sicily", "  ", 3]}
        assert story_location_evidence(ctx) == ["Rome", "Palermo, Sicily"]

    def test_filming_locations_are_not_story_evidence(self):
        assert story_location_evidence({"filming_locations": ["Sydney"]}) == []

    @pytest.mark.parametrize("context", [None, "x", {"story_locations": "New York"}])
    def test_odd_shapes_give_no_evidence(self, context):
        assert story_location_evidence(context) == []

    def test_the_story_city_matches_and_the_filming_city_does_not(self):
        evidence = story_location_evidence(GATSBY_CONTEXT)
        assert city_is_story_location({"name": "New York City", "country": "United States"}, evidence)
        assert not city_is_story_location({"name": "Sydney", "country": "Australia"}, evidence)
        assert not city_is_story_location("New York City", evidence)


class TestClaimEvidencedSettingStops:
    def test_the_gatsby_shape_keeps_new_york_as_set_here(self):
        it = _journey(
            _city(
                "New York City",
                "United States",
                _stop("The Plaza Hotel"),
                _stop("Oheka Castle", match_type="historical", source="A model for Gatsby's mansion"),
                _stop("Valley of Ashes viewpoint", match_type="vibe", source=None),
            )
        )
        drop_unclaimed_screen_stops(claim_evidenced_setting_stops(it, "film", GATSBY_CONTEXT), "film")
        assert _names(it) == [
            ("New York City", "The Plaza Hotel", "set_here"),
            ("New York City", "Oheka Castle", "set_here"),
        ]

    def test_the_creator_hometown_is_still_dropped(self):
        """Sarpsborg is Borgli's hometown, not a story location: its stop goes,
        even with a strong label and a source."""
        it = _journey(
            _city("Sarpsborg", "Norway", _stop("Woods", match_type="historical", source="The director grew up here"))
        )
        drop_unclaimed_screen_stops(claim_evidenced_setting_stops(it, "film", ALTRUIST_CONTEXT), "film")
        assert it["cities"] == []

    @pytest.mark.parametrize(
        "match_type, source",
        [("vibe", "s"), ("thematic", "s"), ("literal", None), ("literal", "   "), (None, "s")],
    )
    def test_a_stop_without_full_evidence_stays_unclaimed(self, match_type, source):
        it = _journey(_city("New York City", "US", _stop("Central Park", match_type=match_type, source=source)))
        claim_evidenced_setting_stops(it, "film", GATSBY_CONTEXT)
        assert it["cities"][0]["stops"][0]["screen_claim"] is None

    def test_a_claimed_stop_is_never_changed(self):
        it = _journey(_city("New York City", "US", _stop("Rooftop", claim="filmed_here", scene="The opening")))
        claim_evidenced_setting_stops(it, "film", GATSBY_CONTEXT)
        assert it["cities"][0]["stops"][0]["screen_claim"] == "filmed_here"

    def test_a_country_only_story_location_claims_nothing(self):
        it = _journey(_city("Rome", "Italy", _stop("Piazza Navona")))
        claim_evidenced_setting_stops(it, "film", {"story_locations": ["Italy"]})
        assert it["cities"][0]["stops"][0]["screen_claim"] is None

    def test_a_book_journey_is_untouched(self):
        it = _journey(_city("New York City", "US", _stop("The Plaza Hotel")))
        claim_evidenced_setting_stops(it, "book", GATSBY_CONTEXT)
        assert it["cities"][0]["stops"][0]["screen_claim"] is None

    @pytest.mark.parametrize("holder", [None, {}, {"cities": None}, {"cities": ["x", {"stops": ["y"]}]}])
    def test_odd_shapes_never_raise(self, holder):
        assert claim_evidenced_setting_stops(holder, "film", GATSBY_CONTEXT) is holder


# The Talented Mr. Ripley, live run of 2026-12-09: Ischia stood in for the
# invented Mongibello, and the research named only New York and "Italy" as
# story places.
RIPLEY_CONTEXT = {
    "story_locations": ["New York City, United States", "Italy"],
    "filming_locations": ["Ischia, Italy", "Procida, Italy", "Rome, Italy", "New York City, United States"],
}


class TestDemoteSetHereInFilmingOnlyCities:
    def test_a_filming_only_city_cannot_be_set_here(self):
        it = _journey(
            _city("Ischia", "Italy", _stop("Bagno Antonio", claim="set_here", scene="The opening beach scene")),
            _city("New York City", "United States", _stop("225 Central Park West", claim="set_here")),
        )
        demote_set_here_in_filming_only_cities(it, "film", RIPLEY_CONTEXT)
        ischia, nyc = (c["stops"][0] for c in it["cities"])
        assert (ischia["screen_claim"], ischia["match_type"], ischia["grounding_source"]) == ("filmed_here", "vibe", None)
        assert ischia["filming_scene"] == "The opening beach scene"
        # Both a filming and a story city: the setting claim stands.
        assert nyc["screen_claim"] == "set_here"

    def test_a_city_the_research_never_named_is_left_alone(self):
        it = _journey(_city("Venice", "Italy", _stop("Caffè Florian", claim="set_here")))
        demote_set_here_in_filming_only_cities(it, "film", RIPLEY_CONTEXT)
        assert it["cities"][0]["stops"][0]["screen_claim"] == "set_here"

    def test_no_filming_research_changes_nothing(self):
        it = _journey(_city("Ischia", "Italy", _stop("Beach", claim="set_here")))
        demote_set_here_in_filming_only_cities(it, "film", {"story_locations": ["Italy"]})
        assert it["cities"][0]["stops"][0]["screen_claim"] == "set_here"

    def test_books_and_odd_shapes(self):
        it = _journey(_city("Ischia", "Italy", _stop("Beach", claim="set_here")))
        demote_set_here_in_filming_only_cities(it, "book", RIPLEY_CONTEXT)
        assert it["cities"][0]["stops"][0]["screen_claim"] == "set_here"
        for holder in (None, {}, {"cities": ["x"]}):
            assert demote_set_here_in_filming_only_cities(holder, "film", RIPLEY_CONTEXT) is holder


def _accessor(itinerary, grounding_text, book_context):
    return SimpleNamespace(
        grounding_research_text=grounding_text,
        all_discovery_unverified=False,
        work_kind="film",
        composer_envelope={"itinerary": itinerary, "suggestions": []},
        final_itinerary=None,
        last_expansion=None,
        book_context=book_context,
    )


class TestExtractionPath:
    def test_the_gatsby_new_york_compose_is_not_emptied(self):
        it = _journey(
            _city(
                "New York City",
                "United States",
                _stop("The Plaza Hotel", source="The Plaza Hotel suite where Tom confronts Gatsby"),
                _stop("Central Park", match_type="vibe", source=None),
            )
        )
        itinerary, _ = extract_itinerary_from_response(
            None, _accessor(it, "The Plaza Hotel New York City Tom confronts Gatsby", GATSBY_CONTEXT)
        )
        assert _names(itinerary) == [("New York City", "The Plaza Hotel", "set_here")]

    def test_a_source_the_research_never_backed_does_not_earn_set_here(self):
        """The book-path downgrade runs first: a literal label whose evidence
        does not trace to research becomes weaker, so the stop stays unclaimed
        and is dropped."""
        it = _journey(_city("New York City", "United States", _stop("Made-up Speakeasy", source="Chapter 9")))
        itinerary, _ = extract_itinerary_from_response(None, _accessor(it, "The Plaza Hotel", GATSBY_CONTEXT))
        assert itinerary["cities"] == []

    def test_ischia_set_here_leaves_as_filmed_here_on_the_real_path(self):
        it = _journey(
            _city(
                "Ischia",
                "Italy",
                _stop("Bagno Antonio", claim="set_here", source="Bagno Antonio beach", scene="The opening beach scene"),
            )
        )
        itinerary, _ = extract_itinerary_from_response(None, _accessor(it, "Bagno Antonio beach Ischia", RIPLEY_CONTEXT))
        assert _names(itinerary) == [("Ischia", "Bagno Antonio", "filmed_here")]

    def test_the_biography_city_is_dropped_on_the_real_path(self):
        it = _journey(
            _city("Sarpsborg", "Norway", _stop("Woods", match_type="historical", source="Sarpsborg woods"))
        )
        itinerary, _ = extract_itinerary_from_response(None, _accessor(it, "Sarpsborg woods", ALTRUIST_CONTEXT))
        assert itinerary["cities"] == []


class TestScreenJourneyEmptyWords:
    def test_film_and_series_words(self):
        assert SCREEN_JOURNEY_EMPTY == "ScreenJourneyEmpty"
        assert "film" in screen_journey_empty_message("film")
        assert "series" in screen_journey_empty_message("series")
        for kind in ("film", "series"):
            message = screen_journey_empty_message(kind)
            assert "spelling" not in message and "book" not in message


class TestScreenPromptV2:
    def test_the_overlay_is_screen_v2_or_later(self):
        # screen_v3 (2026-12-09) keeps screen_v2's Step 6 rules and stops
        # replacing the composer (test_screen_prompts.py).
        assert SCREEN_PROMPT_VERSION in ("screen_v2", "screen_v3", "screen_v4", "screen_v5", "screen_v6", "screen_v7")
        assert work_prompts._SCREEN_OVERLAY.name == f"{SCREEN_PROMPT_VERSION}.json"

    def test_the_composer_is_told_never_to_leave_the_claim_empty(self):
        text = for_kind("film").trip_composer
        assert "Never leave screen_claim empty" in text
        assert "setting-only city" in text
        # ADR #46's rules stay: no biography stops, and filmed_here names its scene.
        assert "Never build a stop, a city or a day from the creator's life" in text
        assert 'A "filmed_here" stop MUST name its scene in filming_scene' in text


class TestUnconfirmedStoryStopsStay:
    """Olga, 2026-12-15 (ai-private#150): an unconfirmed place is shown with less
    certainty, as on a book journey, not removed."""

    def test_the_prod_gatsby_answer_keeps_its_four_stops(self):
        it = _journey(
            _city(
                "New York City",
                "USA",
                _stop("The Plaza Hotel", claim="set_here", source="The hotel suite confrontation"),
                _stop("Queensboro Bridge", claim="set_here", source="The drive to Manhattan"),
            ),
            _city(
                "Long Island",
                "USA",
                _stop("Great Neck", claim="set_here", match_type="thematic", source=None),
                _stop("Port Washington", claim="set_here", match_type="thematic", source=None),
            ),
        )
        # The research that may be used as evidence names none of the places.
        itinerary, _ = extract_itinerary_from_response(
            None,
            _accessor(
                it,
                "New York City Long Island Sydney",
                {
                    "story_locations": ["Long Island, New York, USA", "New York City, New York, USA"],
                    "filming_locations": ["Centennial Park, Sydney, Australia"],
                    "is_fictional_world": False,
                },
            ),
        )
        assert _names(itinerary) == [
            ("New York City", "The Plaza Hotel", None),
            ("New York City", "Queensboro Bridge", None),
            ("Long Island", "Great Neck", None),
            ("Long Island", "Port Washington", None),
        ]
        for city in itinerary["cities"]:
            for stop in city["stops"]:
                assert stop["match_type"] == "vibe"
                assert stop["grounding_source"] is None

    def _leaves(self, city, context):
        itinerary, _ = extract_itinerary_from_response(None, _accessor(_journey(city), "nothing here", context))
        return _names(itinerary)

    def test_outside_the_story_cities_it_is_still_dropped(self):
        woods = _stop("Woods", claim="set_here", source="Early life")
        assert self._leaves(_city("Sarpsborg", "Norway", woods), ALTRUIST_CONTEXT) == []
        beach = _stop("Bagno Antonio", claim="set_here", source="The beach")
        assert self._leaves(_city("Ischia", "Italy", beach), RIPLEY_CONTEXT) == []

    def test_an_invented_world_keeps_none(self):
        stop = _stop("The Plaza Hotel", claim="set_here", source="x")
        context = {**GATSBY_CONTEXT, "is_fictional_world": True}
        assert self._leaves(_city("New York City", "United States", stop), context) == []

    def test_a_filmed_here_stop_without_its_scene_is_still_dropped(self):
        stop = _stop("The Plaza Hotel", claim="filmed_here", match_type="vibe", source=None)
        assert self._leaves(_city("New York City", "United States", stop), GATSBY_CONTEXT) == []


# Prod's research and stops, 2026-12-15 (ai-private#155).
GATSBY_FILMED_IN_SYDNEY = {
    "story_locations": ["Long Island, New York, USA", "New York City, New York, USA"],
    "filming_locations": ["Centennial Park, Sydney, Australia", "Breenhold Gardens, Mount Wilson, Australia"],
    "is_fictional_world": False,
}
PLAZA_SCENE = "The confrontation between Jay Gatsby and Tom Buchanan was filmed in one of the hotel suites."


class TestNoSceneWhereNothingWasFilmed:
    def _stops(self, context, *cities, research="The Plaza Hotel Queensboro Bridge Shibuya Crossing Cafe"):
        itinerary, _ = extract_itinerary_from_response(None, _accessor(_journey(*cities), research, context))
        return [(s["name"], s["screen_claim"], s["filming_scene"]) for c in itinerary["cities"] for s in c["stops"]]

    def test_the_prod_gatsby_lines_go_and_the_stops_stay(self):
        new_york = _city(
            "New York City",
            "USA",
            _stop("The Plaza Hotel", claim="set_here", scene=PLAZA_SCENE),
            _stop("Queensboro Bridge", claim="set_here", scene="The drive into the city was filmed on this bridge."),
        )
        assert self._stops(GATSBY_FILMED_IN_SYDNEY, new_york) == [
            ("The Plaza Hotel", "set_here", None),
            ("Queensboro Bridge", "set_here", None),
        ]

    def test_a_false_line_never_turns_the_stop_into_filmed_here(self):
        """Neither through a lost source nor through the stop's own reason."""
        unconfirmed = _stop("The Plaza Hotel", claim="set_here", scene=PLAZA_SCENE)
        city = _city("New York City", "USA", unconfirmed)
        assert self._stops(GATSBY_FILMED_IN_SYDNEY, city, research="nothing") == [("The Plaza Hotel", None, None)]
        described = {**_stop("The Plaza Hotel", claim="set_here"), "reason": "The suite scene was filmed here."}
        city = _city("New York City", "USA", described)
        assert self._stops(GATSBY_FILMED_IN_SYDNEY, city) == [("The Plaza Hotel", "set_here", None)]

    def test_a_place_both_set_and_shot_keeps_its_scene(self):
        amelie = {"story_locations": ["Paris, France"], "filming_locations": ["Café des Deux Moulins, Paris, France"]}
        cafe = _stop("Cafe", claim="set_here", scene="Amélie works here")
        assert self._stops(amelie, _city("Paris", "France", cafe)) == [("Cafe", "set_here", "Amélie works here")]

    def test_a_district_is_matched_through_the_address(self):
        tokyo = {"story_locations": ["Tokyo, Japan"], "filming_locations": ["Park Hyatt, Tokyo, Japan"]}
        crossing = {**_stop("Shibuya Crossing", claim="set_here", scene="The walk"), "address": "Shibuya, Tokyo, Japan"}
        assert self._stops(tokyo, _city("Shibuya", "Japan", crossing)) == [("Shibuya Crossing", "set_here", "The walk")]

    @pytest.mark.parametrize("filming", [[], ["Centennial Park"], ["United States"], None])
    def test_research_that_places_no_filming_location_changes_nothing(self, filming):
        context = {**GATSBY_FILMED_IN_SYDNEY, "filming_locations": filming}
        plaza = _stop("The Plaza Hotel", claim="set_here", scene="The suite")
        assert self._stops(context, _city("New York City", "USA", plaza)) == [("The Plaza Hotel", "set_here", "The suite")]

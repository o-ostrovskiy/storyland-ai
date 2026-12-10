"""QA 2026-12-09, Notting Hill (1999).

(49) Five of six stops were "Story happens here" while their own reasons said
they were filming sites ("used as the site for the failing restaurant").
(52) "London · 2 days" held five stops timed Morning, Afternoon, Morning,
Afternoon and Full day.
"""

from types import SimpleNamespace

import pytest

from core.extraction import extract_itinerary_from_response
from core.guardrails.city_days import days_most, days_needed, fit_days_to_stops
from core.guardrails.screen_claims import demote_set_here_described_as_filming


def _stop(name, claim="set_here", reason="r", scene=None, time="morning", match_type="literal", source="s"):
    return {
        "name": name,
        "type": "landmark",
        "reason": reason,
        "time_of_day": time,
        "screen_claim": claim,
        "match_type": match_type,
        "grounding_source": source,
        "filming_scene": scene,
    }


def _journey(*stops, days=2, city="London"):
    return {
        "cities": [{"name": city, "country": "UK", "days_suggested": days, "overview": "o", "stops": list(stops)}],
        "summary_text": "s",
    }


def _claims(it):
    return [(s["name"], s["screen_claim"], s["filming_scene"]) for c in it["cities"] for s in c["stops"]]


GOLBORNE = "This location was used as the site for the failing restaurant owned by William's friend Max."
KENWOOD = "Kenwood House provided the location for the period film Anna Scott is shooting."


class TestSetHereDescribedAsFilming:
    def test_the_notting_hill_shape(self):
        it = _journey(
            _stop("106 Golborne Road", reason=GOLBORNE),
            _stop("Kenwood House", reason=KENWOOD, scene="Anna's period-film shoot"),
            _stop("Portobello Road", reason="William walks the market through the seasons."),
        )
        demote_set_here_described_as_filming(it, "film")
        assert _claims(it) == [
            ("106 Golborne Road", "filmed_here", GOLBORNE),  # the line that said so becomes the scene
            ("Kenwood House", "filmed_here", "Anna's period-film shoot"),  # its own scene is kept
            ("Portobello Road", "set_here", None),
        ]
        assert it["cities"][0]["stops"][0]["grounding_source"] is None

    @pytest.mark.parametrize(
        "reason",
        [
            "The Old Royal Naval College stood in for the palace.",
            "The bridge doubled as the Paris riverbank.",
            "The house was filmed for the opening.",
            "A key filming location for the ball.",
            "It was the location for the scene at the party.",
        ],
    )
    def test_filming_wordings_are_caught(self, reason):
        it = _journey(_stop("X", reason=reason))
        demote_set_here_described_as_filming(it, "series")
        assert it["cities"][0]["stops"][0]["screen_claim"] == "filmed_here"

    @pytest.mark.parametrize(
        "reason",
        [
            "William's travel bookshop, where Anna walks in.",
            "The story's press conference happens in this hotel.",
            "Locals still use the market every Saturday.",
        ],
    )
    def test_story_wordings_stay_set_here(self, reason):
        it = _journey(_stop("X", reason=reason))
        demote_set_here_described_as_filming(it, "film")
        assert it["cities"][0]["stops"][0]["screen_claim"] == "set_here"

    def test_books_filmed_stops_and_odd_shapes(self):
        it = _journey(_stop("X", reason=GOLBORNE), _stop("Y", claim="filmed_here", reason=GOLBORNE, scene="z"))
        demote_set_here_described_as_filming(it, "book")
        assert [s["screen_claim"] for s in it["cities"][0]["stops"]] == ["set_here", "filmed_here"]
        for holder in (None, {}, {"cities": ["x", {"stops": ["y"]}]}):
            assert demote_set_here_described_as_filming(holder, "film") is holder


class TestDaysNeeded:
    def test_the_notting_hill_shape_needs_three_days(self):
        times = ["morning", "afternoon", "morning", "afternoon", "full_day"]
        assert days_needed([_stop(str(i), time=t) for i, t in enumerate(times)]) == 3

    @pytest.mark.parametrize(
        "times, expected",
        [
            ([], 0),
            (["morning", "afternoon", "evening"], 1),
            (["morning", "afternoon", "evening", "morning"], 2),
            (["full_day", "full_day"], 2),
            (["morning"] * 6, 3),  # never more than one day per two stops
            (["afternoon", "evening", "morning", "afternoon", "evening", "morning", "afternoon", "evening", "morning"], 3),
        ],
    )
    def test_rules(self, times, expected):
        assert days_needed([_stop(str(i), time=t) for i, t in enumerate(times)]) == expected

    def test_days_fit_between_needed_and_most_and_stop_at_seven(self):
        # QA retest 2026-12-10: more days than the stops fill come down
        # (one day per two stops, one per full-day stop).
        it = _journey(_stop("a", time="morning"), days=4)
        fit_days_to_stops(it)
        assert it["cities"][0]["days_suggested"] == 1
        # The Master and Margarita: six stops over five days in Moscow -> 3.
        times = ["morning", "afternoon", "evening", "morning", "afternoon", "evening"]
        it = _journey(*[_stop(str(i), time=t) for i, t in enumerate(times)], days=5)
        fit_days_to_stops(it)
        assert it["cities"][0]["days_suggested"] == 3
        # A full-day stop is a day of its own: 2 full + 2 others -> at most 3.
        it = _journey(*[_stop(str(i), time=t) for i, t in enumerate(["full_day", "full_day", "morning", "afternoon"])], days=6)
        fit_days_to_stops(it)
        assert it["cities"][0]["days_suggested"] == 3
        # Inside the range, the composer's days stand.
        it = _journey(*[_stop(str(i), time=t) for i, t in enumerate(times)], days=3)
        fit_days_to_stops(it)
        assert it["cities"][0]["days_suggested"] == 3
        it = _journey(*[_stop(str(i), time="full_day") for i in range(9)], days=1)
        fit_days_to_stops(it)
        assert it["cities"][0]["days_suggested"] == 7

    def test_odd_shapes_never_raise(self):
        for holder in (None, {}, {"cities": ["x", {"stops": None}, {"days_suggested": "x", "stops": []}]}):
            assert fit_days_to_stops(holder) is holder


def _accessor(work_kind, itinerary, grounding_text):
    return SimpleNamespace(
        grounding_research_text=grounding_text,
        all_discovery_unverified=False,
        work_kind=work_kind,
        composer_envelope={"itinerary": itinerary, "suggestions": []},
        final_itinerary=None,
        last_expansion=None,
        book_context={"story_locations": ["London, England"], "filming_locations": ["London"]},
    )


class TestExtractionPath:
    def test_notting_hill_leaves_with_filmed_here_and_three_days(self):
        it = _journey(
            _stop("106 Golborne Road", reason=GOLBORNE, source="Golborne Road", time="morning"),
            _stop("Kenwood House", reason=KENWOOD, source="Kenwood House", time="afternoon", scene="The period film"),
            _stop("Portobello Road", reason="William walks the market.", source="Portobello Road", time="morning"),
            _stop("The Savoy", reason="The press conference.", source="The Savoy", time="afternoon"),
            _stop("Shepperton Studios", claim="filmed_here", reason="Interiors", time="full_day", scene="Interiors"),
        )
        itinerary, _ = extract_itinerary_from_response(
            None, _accessor("film", it, "Golborne Road Kenwood House Portobello Road The Savoy London")
        )
        claims = {s["name"]: s["screen_claim"] for c in itinerary["cities"] for s in c["stops"]}
        assert claims["106 Golborne Road"] == "filmed_here"
        assert claims["Kenwood House"] == "filmed_here"
        assert claims["Portobello Road"] == "set_here"
        assert itinerary["cities"][0]["days_suggested"] == 3


class TestTownOnlyStops:
    def test_goulburn_the_town_is_no_stop(self):
        from core.guardrails.screen_claims import drop_town_only_screen_stops

        it = {
            "cities": [
                {"name": "Goulburn", "country": "Australia", "days_suggested": 1, "stops": [
                    _stop("Goulburn", claim="filmed_here", reason="Used for various exterior location shots in the film.", time="full_day"),
                ]},
                {"name": "Sydney", "country": "Australia", "days_suggested": 1, "stops": [
                    _stop("Sydney, Australia", claim="filmed_here", scene="x"),
                    _stop("Centennial Park", claim="filmed_here", scene="Nick's bungalow"),
                ]},
            ]
        }
        drop_town_only_screen_stops(it, "film")
        assert [(c["name"], [s["name"] for s in c["stops"]]) for c in it["cities"]] == [("Sydney", ["Centennial Park"])]
        assert days_most(it["cities"][0]["stops"]) == 1

    def test_books_and_odd_shapes(self):
        from core.guardrails.screen_claims import drop_town_only_screen_stops

        it = {"cities": [{"name": "Aracataca", "stops": [_stop("Aracataca")]}]}
        drop_town_only_screen_stops(it, "book")
        assert it["cities"][0]["stops"]
        for holder in (None, {}, {"cities": ["x", {"name": None, "stops": ["y"]}]}):
            assert drop_town_only_screen_stops(holder, "film") is holder

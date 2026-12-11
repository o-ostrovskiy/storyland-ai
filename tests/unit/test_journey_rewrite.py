"""services#378: rewrite a saved journey's text, keep its stops."""

import json

import pytest

from core.journey_rewrite import RewriteError, build_prompt, rewrite_journey_text

OLD = {
    "headline": "Explore the wizarding world",
    "summary_text": "This itinerary, tailored for a moderate budget, explores Scotland.",
    "cities": [
        {"name": "Scottish Highlands", "country": "UK", "days_suggested": 2, "overview": "Tailored to your preferences.",
         "stops": [
             {"name": "Glenfinnan Viaduct", "reason": "Vibrant views.", "book_hook": None, "match_type": "literal"},
             {"name": "Loch Shiel", "reason": "Stunning loch.", "match_type": "vibe"},
         ]},
    ],
}


def _answer(**over):
    base = {
        "travel_note": "Two days in the Highlands.",
        "headline": "Follow Harry north to the Hogwarts Express bridge",
        "summary_text": "Ride beside the Hogwarts Express at Glenfinnan, then look across Loch Shiel.",
        "cities": [{"name": "Scottish Highlands", "days": 2, "overview": "Glenfinnan and its loch.",
                    "stops": [{"name": "Glenfinnan Viaduct", "reason": "The Hogwarts Express crosses here in the films.", "book_hook": "Hogwarts Express bridge"},
                              {"name": "Loch Shiel", "reason": "The Black Lake was filmed on this loch.", "book_hook": ""}]}],
    }
    base.update(over)
    return base


def _gen(*answers):
    calls = []

    async def generate(prompt):
        calls.append(prompt)
        a = answers[min(len(calls) - 1, len(answers) - 1)]
        return a if isinstance(a, str) else json.dumps(a)

    return generate, calls


@pytest.mark.asyncio
async def test_the_text_is_new_and_the_stops_are_the_same():
    generate, calls = _gen(_answer())
    out = await rewrite_journey_text(OLD, title="Harry Potter and the Deathly Hallows", creator="J.K. Rowling", kind="book", generate=generate, travel_note="Old note on a budget")
    it = out["itinerary"]
    assert it["summary_text"].startswith("Ride beside the Hogwarts Express")
    assert [s["name"] for s in it["cities"][0]["stops"]] == ["Glenfinnan Viaduct", "Loch Shiel"]
    assert it["cities"][0]["stops"][0]["match_type"] == "literal" and it["cities"][0]["days_suggested"] == 2
    assert it["cities"][0]["stops"][0]["book_hook"] == "Hogwarts Express bridge"
    assert out["travel_note"] == "Two days in the Highlands."
    assert len(calls) == 1 and "Never write" in calls[0]


@pytest.mark.asyncio
async def test_an_answer_that_keeps_the_old_language_is_tried_again_then_refused():
    stale = _answer(summary_text="This itinerary explores Scotland on a budget.")
    generate, calls = _gen(stale, _answer())
    out = await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert len(calls) == 2 and "This itinerary" not in out["itinerary"]["summary_text"]
    generate, _ = _gen(stale, stale)
    with pytest.raises(RewriteError, match="old language"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"cities": []},  # a town dropped
    {"cities": [{"stops": [{"reason": "only one"}]}]},  # a stop dropped
    "not json",
])
async def test_an_answer_that_changes_the_shape_is_refused(bad):
    answer = _answer(**bad) if isinstance(bad, dict) else bad
    generate, _ = _gen(answer, answer)
    with pytest.raises(RewriteError):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)


@pytest.mark.asyncio
async def test_broken_characters_are_refused():
    broken = _answer(summary_text="Cross the Kirchenfeldbr%fccke.")
    generate, _ = _gen(broken, broken)
    with pytest.raises(RewriteError, match="broken"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)


def test_the_prompt_names_the_work_and_carries_the_clarity_block():
    prompt = build_prompt(OLD, "The Great Gatsby", "Baz Luhrmann", "film")
    assert 'the film "The Great Gatsby" directed by Baz Luhrmann' in prompt
    assert "WRITE FOR HUMAN UNDERSTANDING" in prompt
    assert '"Glenfinnan Viaduct"' in prompt


def test_the_route_is_behind_the_gateway_secret():
    from api import routes

    route = next(r for r in routes.router.routes if getattr(r, "path", "").endswith("/itinerary/rewrite-text"))
    assert route.methods == {"POST"}
    names = {getattr(d.dependency, "__name__", "") for d in routes.router.dependencies}
    assert "verify_gateway_secret" in names

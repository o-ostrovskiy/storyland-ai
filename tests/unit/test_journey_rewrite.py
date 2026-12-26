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
             {"name": "Glenfinnan Viaduct", "reason": "Vibrant views.", "book_hook": None, "match_type": "literal",
              "notes": "Free to view; fits a moderate budget."},
             {"name": "Loch Shiel", "reason": "Stunning loch.", "match_type": "vibe"},
         ]},
    ],
}


def _answer(**over):
    base = {
        "travel_note": "Two days in the Highlands.",
        "headline": "Follow Harry north to the Hogwarts Express bridge",
        "summary_text": "Harry rides the Hogwarts Express over Glenfinnan, past Loch Shiel.",
        "cities": [{"name": "Scottish Highlands", "days": 2, "overview": "Glenfinnan and its loch.",
                    "stops": [{"name": "Glenfinnan Viaduct", "reason": "The Hogwarts Express crosses here in the films.", "book_hook": "Hogwarts Express bridge",
                               "notes": "Watch from the viewpoint path above the visitor centre."},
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
    assert it["summary_text"].startswith("Harry rides the Hogwarts Express")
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


@pytest.mark.asyncio
async def test_the_tips_are_rewritten_and_a_budget_tip_is_refused():
    """QA 155: The Keeper kept "moderate budget" five times in its stop tips."""
    generate, _ = _gen(_answer())
    out = await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert out["itinerary"]["cities"][0]["stops"][0]["notes"].startswith("Watch from the viewpoint")
    stale = _answer()
    stale["cities"][0]["stops"][0]["notes"] = "Mid-range prices; fits the moderate budget well."
    generate, _ = _gen(stale, stale)
    with pytest.raises(RewriteError, match="old language"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)


@pytest.mark.asyncio
async def test_an_empty_tip_drops_the_old_one():
    answer = _answer()
    answer["cities"][0]["stops"][0]["notes"] = ""
    generate, _ = _gen(answer)
    out = await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert out["itinerary"]["cities"][0]["stops"][0]["notes"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("opening", [
    "This journey takes you through the Highlands. You will see the viaduct.",
    "The route connects Glenfinnan and Loch Shiel.",
    "Ride north with Harry. You will see the viaduct.",
])
async def test_a_stock_opening_is_refused(opening):
    """QA 156: open with the story's first move, not "This journey…"."""
    stale = _answer(summary_text=opening)
    generate, calls = _gen(stale, stale)
    with pytest.raises(RewriteError, match="stock opening"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert "first move" in calls[0]


def test_names_and_addresses_are_not_checked_as_prose():
    from core.journey_rewrite import check
    itinerary = {"summary_text": "Harry leaves.", "cities": [{"name": "Pace", "stops": [
        {"name": "Budget Inn", "address": "1 Preference Rd", "reason": "Harry sleeps here."}]}]}
    check(itinerary, "")


@pytest.mark.asyncio
async def test_a_retry_says_why_the_last_answer_was_refused():
    stale = _answer(summary_text="This journey visits Scotland. You will see the viaduct.")
    generate, calls = _gen(stale, _answer())
    out = await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert out["itinerary"]["summary_text"].startswith("Harry rides")
    assert "refused" not in calls[0] and "Your previous answer was refused: stock opening" in calls[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("over", [
    {"summary_text": "Harry rides north. This journey follows Harry north."},
    {"travel_note": "A compact regional trip."},
    {"cities": [{"name": "Scottish Highlands", "days": 2, "overview": "Glenfinnan. The journey ends at the loch.",
                 "stops": _answer()["cities"][0]["stops"]}]},
])
async def test_no_sentence_frames_the_journey_and_trip_is_refused(over):
    """QA 161: "This journey…" moved to the second sentence. QA 162: "trip" is not a site word."""
    stale = _answer(**over)
    generate, _ = _gen(stale, stale, stale)
    with pytest.raises(RewriteError):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)


@pytest.mark.asyncio
async def test_the_opening_does_not_name_the_journey_at_all():
    stale = _answer(summary_text="Harry rides north. Harry's journey north ends at Loch Shiel.")
    generate, calls = _gen(stale, stale, stale)
    with pytest.raises(RewriteError, match="'journey' in summary_text"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert "never uses the words journey" in calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [
    "The towering peaks echo the isolation of the strikers' refuge.",   # QA 167
    "The rugged beauty of the region reflects the independence of the strikers.",
    "The real bridge from the films.",
    "A lush, bustling harbor.",
    "The mountains here represent the isolation found in the book.",  # the same move, another verb
])
async def test_stock_travel_wording_is_refused(reason):
    stale = _answer()
    stale["cities"][0]["stops"][0]["reason"] = reason
    generate, calls = _gen(stale, stale, stale)
    with pytest.raises(RewriteError, match="stock wording"):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert "Your previous answer was refused: stock wording" in calls[1]


@pytest.mark.asyncio
async def test_a_title_is_not_a_cliche():
    generate, _ = _gen(_answer(summary_text="Lotty rents the castle named in The Charming Story."))
    out = await rewrite_journey_text(OLD, title="The Charming Story", creator="c", kind="book", generate=generate)
    assert "Charming Story" in out["itinerary"]["summary_text"]


@pytest.mark.asyncio
async def test_a_proof_claim_needs_a_linked_source_and_a_vague_source_is_cleared():
    """QA 168: Ouray "serves as the documented geographic model", sourced to
    "Documented local history regarding Ayn Rand's research trips"."""
    old = json.loads(json.dumps(OLD))
    old["cities"][0]["stops"][0]["grounding_source"] = "Documented local history regarding the author's trips."
    old["cities"][0]["stops"][1]["grounding_source"] = "Chapter 12"
    stale = _answer()
    stale["cities"][0]["stops"][0]["reason"] = "It is the documented model for the Hogwarts bridge."
    generate, _ = _gen(stale, stale, stale)
    with pytest.raises(RewriteError, match="unsourced claim"):
        await rewrite_journey_text(old, title="t", creator="c", kind="book", generate=generate)
    generate, _ = _gen(_answer())
    out = await rewrite_journey_text(old, title="t", creator="c", kind="book", generate=generate)
    stops = out["itinerary"]["cities"][0]["stops"]
    assert stops[0]["grounding_source"] is None and stops[1]["grounding_source"] == "Chapter 12"
    linked = json.loads(json.dumps(old))
    linked["cities"][0]["stops"][0]["grounding_source"] = "https://example.org/rand-ouray"
    generate, _ = _gen(stale)
    out = await rewrite_journey_text(linked, title="t", creator="c", kind="book", generate=generate)
    assert "documented" in out["itinerary"]["cities"][0]["stops"][0]["reason"]


def test_the_prompt_names_the_banned_phrases_the_old_text_uses():
    """7 of 24 journeys copied "the real places…" and "You will see…" from the old text."""
    old = json.loads(json.dumps(OLD))
    old["cities"][0]["overview"] = "You will see the real viaduct. The lochs reflect the mood."
    prompt = build_prompt(old, "t", "c", "book")
    line = next(l for l in prompt.splitlines() if l.startswith("- The old text below uses"))
    for phrase in ("'you will see'", "'real'", "'reflect'", "'this itinerary'", "'stunning'"):
        assert phrase in line
    clean = build_prompt({"cities": [{"name": "A", "overview": "A real estate office.", "stops": []}]}, "t", "c", "book")
    assert "- The old text below uses" not in clean


def test_a_film_stand_in_is_not_a_mirror():
    """A Walk in the Woods: the 2015 film used this area to represent the trail's start (literal)."""
    from core.journey_rewrite import check
    check({"summary_text": "Bryson sets off.", "cities": [{"name": "A", "stops": [
        {"name": "S", "reason": "The 2015 film used this area to represent the start of the trail."}]}]}, "")
    with pytest.raises(RewriteError):
        check({"summary_text": "Bryson sets off.", "cities": [{"name": "A", "stops": [
            {"name": "S", "reason": "The ridge represents his doubts."}]}]}, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("over, why", [
    ({"summary_text": "Harry rides north. Rowling wrote this in 1997 at a cafe."}, "new fact"),
    ({"summary_text": "Follow the film crew to Glenfinnan. See the bridge."}, "stock opening"),
])
async def test_no_new_year_and_no_commands_in_the_opening(over, why):
    """QA 169: 1951 came from the prompt example; 148's opening was two commands."""
    stale = _answer(**over)
    generate, calls = _gen(stale, stale, stale)
    with pytest.raises(RewriteError, match=why):
        await rewrite_journey_text(OLD, title="t", creator="c", kind="book", generate=generate)
    assert "1951" not in calls[0]


def test_heart_of_is_stock_wording():
    from core.journey_rewrite import check
    with pytest.raises(RewriteError, match="heart of"):
        check({"summary_text": "Tom arrives.", "cities": [{"name": "A", "stops": [
            {"name": "S", "reason": "The church sits at the heart of the town."}]}]}, "")


def test_a_model_claim_in_the_opening_needs_an_attribution():
    """QA 169 point 5: 'served as the physical model for Galt's Gulch'."""
    from core.journey_rewrite import check
    hedged = {"cities": [{"name": "A", "stops": [{"name": "S", "reason": "Readers often name this town as the model for Galt's Gulch."}]}]}
    with pytest.raises(RewriteError, match="states a model as fact"):
        check({**hedged, "summary_text": "Galt hides. These peaks served as the physical model for Galt's Gulch."}, "")
    check({**hedged, "summary_text": "Galt hides. Readers often name these peaks as the model for Galt's Gulch."}, "")
    plain = {"cities": [{"name": "A", "stops": [{"name": "S", "reason": "Brontë went to school here."}]}]}
    check({**plain, "summary_text": "Jane suffers. Cowan Bridge is the school that served as the model for Lowood."}, "")


# ai-private#146: v1 wrote "This journey…" into Rebecca's empty travel note on all
# 3 tries (live eval, 2026-12-13). v2 tells the model what the note is, and that an
# empty note stays empty; the code check above still refuses the stock opening.
TRAVEL_NOTE_RULE = "- travel_note: if the old travel_note is empty, leave it empty."


def test_the_rewrite_uses_v3_and_its_prompt_has_the_travel_note_rule():
    from core.journey_rewrite import JOURNEY_REWRITE_PROMPT_VERSION

    assert JOURNEY_REWRITE_PROMPT_VERSION == "journey_rewrite_v3"
    prompt = build_prompt(OLD, "Rebecca", "Daphne du Maurier", "book", "")
    assert TRAVEL_NOTE_RULE in prompt
    assert 'none starts with "This"' in prompt
    # Control: v1 (published, never edited) has no such rule.
    assert TRAVEL_NOTE_RULE not in build_prompt(OLD, "Rebecca", "Daphne du Maurier", "book", "", version="journey_rewrite_v1")


def test_v2_changes_only_the_travel_note_rule():
    from core.journey_rewrite import rewrite_prompt_text

    v1, v2 = rewrite_prompt_text("journey_rewrite_v1"), rewrite_prompt_text("journey_rewrite_v2")
    assert sorted(k for k in v1 if v1[k] != v2[k]) == ["description", "rules", "version"]
    added = [line for line in v2["rules"].split("\n") if line not in v1["rules"].split("\n")]
    assert len(added) == 1 and added[0].startswith(TRAVEL_NOTE_RULE)


@pytest.mark.asyncio
async def test_an_empty_note_kept_empty_is_accepted():
    generate, calls = _gen(_answer(travel_note=""))
    out = await rewrite_journey_text(OLD, title="Rebecca", creator="Daphne du Maurier", kind="book", generate=generate, travel_note="")
    assert out["travel_note"] == "" and len(calls) == 1


# --- a near-me outing (ai-private#172) ----------------------------------------------------------


def test_v3_adds_a_rule_for_outings_only():
    from core.journey_rewrite import rewrite_prompt_text

    v2, v3 = rewrite_prompt_text("journey_rewrite_v2"), rewrite_prompt_text("journey_rewrite_v3")
    assert sorted(k for k in v3 if v3[k] != v2.get(k)) == ["description", "near_me", "version"]
    args = (OLD, "Rebecca", "Daphne du Maurier", "book")
    for note in ("", "Kyoto, then Nara.", None):
        assert build_prompt(*args, note) == build_prompt(*args, note, version="journey_rewrite_v2")
    outing = build_prompt(*args, None, near_me=True)
    assert "Never say that a character was at a place" in outing and "{work}" not in outing


OUTING = {
    "headline": "See the harbor and the old houses of Fowey",
    # Staging, 2026-12-21.
    "summary_text": "This journey through the Cornish landscape pulls together the haunting mood of Manderley.",
    "cities": [{"name": "Fowey", "country": "UK", "days_suggested": 1, "overview": "Old houses stand above the river.",
                "stops": [{"name": "Readymoney Cove", "type": "beach", "reason": "Fog comes in from the sea in the evening.",
                           "time_of_day": "evening"}]}],
}


async def test_an_outing_goes_through_the_check_once_and_a_repeat_pays_nothing(monkeypatch):
    from core.events import ItineraryReady
    from core.session_state import SessionStateKeys as Keys
    from tests.unit.test_side_flow_cache import FlowDesk, job_of, ready

    good = "Fog and old houses stand on the Cornish coast, as they do around Manderley."
    fixed = json.loads(json.dumps({**OUTING, "summary_text": good}))
    generate, calls = _gen(fixed)
    desk = FlowDesk(monkeypatch, journey_text_check=True)
    desk.executor._journey_text_generate = generate
    desk.answers["local_atmosphere_formatter"] = {"itinerary": OUTING, "suggestions": []}
    for _ in ("fresh", "saved"):
        events, _calls = await desk.outing("Rebecca", "Daphne du Maurier", "Fowey")
        assert ready(events, ItineraryReady).itinerary["summary_text"] == good
        state = await desk.state(job_of(events))
        assert state[Keys.COMPOSER_ENVELOPE]["itinerary"]["summary_text"] == good
    assert len(calls) == 1 and "an outing near the reader's home" in calls[0]


def test_the_near_me_formatter_is_told_the_same_rules():
    from agents.prompts import load_prompts

    text = load_prompts("v20").local_atmosphere_formatter
    for rule in ('No sentence in any text starts with "This journey"', "No sentence is a command to the reader",
                 "Never say that a character was at this place", '"haunting"'):
        assert rule in text and rule not in load_prompts("v19").local_atmosphere_formatter

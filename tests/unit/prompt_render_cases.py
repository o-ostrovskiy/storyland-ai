"""Every fixed prompt text the service and its judges send to a model, rendered
for a fixed set of inputs (feat/versioned-prompts-evals, 2026-12-13).

``render_all()`` returns ``{name: rendered text}``. The fixture
``fixtures/prompt_renders_origin_main.json`` holds the SHA-256 of each text as
origin/main rendered it (532041e, and e66a48f and 747794e for what v13 and v14 changed), before the fixed text moved out of the code
into versioned prompt files. ``test_prompt_renders_unchanged.py`` renders the
same inputs on this tree and asserts every hash is unchanged: the move did not
change one byte that a model sees.

Not a test module itself (no ``test_`` prefix), so pytest does not collect it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
from typing import Callable, Dict, Iterator

MODEL = "gemini-render-check"

#: The prompt version these renders were captured at. It never moves: a later
#: version (v16, ...) is a new prompt and may change text, but it must not change
#: what v15 renders. Every case below renders at this version, never at
#: ``CURRENT_PROMPT_VERSION``, so a version bump leaves the pin green.
RENDER_VERSION = "v15"
#: The film overlay that origin/main had then; a later overlay does not touch these cases.
RENDER_OVERLAY = "screen_v5"

# Inputs. Titles with braces, quotes and non-ASCII on purpose: a template
# change from f-strings to str.format must not trip on them.
TITLE = "Norwegian Wood"
AUTHOR = "Haruki Murakami"
ODD_TITLE = 'The {Strange} "Case" of Müller'
ODD_AUTHOR = "J. {R.} Ørsted"
TASTE = {"titles": ["Kafka on the Shore", "Pachinko"], "moods": ["melancholy", "quiet"]}
REGIONS = [{"region_id": "r1", "region_name": "Tokyo", "cities": ["Tokyo"]}]
BOOK_CONTEXT = {"setting": "Tokyo, 1960s", "themes": ["loss", "memory"]}
CITIES = {"cities": [{"name": "Tokyo", "connection": "Toru studies here."}]}
LANDMARKS = {"landmarks": [{"name": "Waseda University", "city": "Tokyo"}]}
AUTHOR_SITES = {"sites": [{"name": "Murakami Library", "city": "Tokyo"}]}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _agent_prompts(out: Dict[str, str]) -> None:
    from agents.prompts import load_prompts
    from agents.work_prompts import for_kind

    def instructions(prompts) -> Dict[str, str]:
        """Every agent of ``prompts``, without the film agents: they exist from v18, after this capture."""
        fields = dataclasses.asdict(prompts)
        assert [fields.pop(f"place_to_story_{part}") for part in ("researcher", "formatter")] == ["", ""]
        return fields

    for n in range(2, 15):  # v1.json predates half the agents and does not load
        version = f"v{n}"
        for name, text in instructions(load_prompts(version)).items():
            out[f"load_prompts/{version}/{name}"] = text
    for version in ("v10", "v11", "v12", "v13", "v14"):
        for kind in ("film", "series"):
            for name, text in instructions(for_kind(kind, version)).items():
                out[f"for_kind/{kind}/{version}/{name}"] = text


@contextlib.contextmanager
def pinned_version(version: str = RENDER_VERSION) -> Iterator[None]:
    """Resolve every current-version default to ``version`` while rendering.

    The block helpers (``book_identity_block``, ``book_facts_block``) and the
    agent factories that call them read ``prompt_text()`` at its default, the
    current version; they take no version of their own. Inside this block a
    lookup of the current version reads ``version`` instead, and an explicit
    other version is left alone. The real code still renders the text.
    """
    from unittest import mock

    import agents.prompts as prompts_module

    real = prompts_module.prompt_text
    current = prompts_module.CURRENT_PROMPT_VERSION

    def prompt_text(v: str = current) -> dict:
        return real(version if v == current else v)

    with mock.patch.object(prompts_module, "prompt_text", prompt_text):
        yield


def _blocks(out: Dict[str, str]) -> None:
    from agents.prompts import book_facts_block, book_identity_block, preferences_block

    for title, author in ((TITLE, AUTHOR), (ODD_TITLE, ODD_AUTHOR)):
        out[f"book_identity_block/{title}"] = book_identity_block(title, author)
        out[f"book_facts_block/{title}/plain"] = book_facts_block(title, author)
        out[f"book_facts_block/{title}/vibe"] = book_facts_block(title, author, vibe="eerie")
        out[f"book_facts_block/{title}/taste"] = book_facts_block(title, author, taste_context=TASTE)
        out[f"book_facts_block/{title}/both"] = book_facts_block(title, author, "cozy", TASTE)
        out[f"book_facts_block/{title}/titles_only"] = book_facts_block(
            title, author, taste_context={"titles": ["Pachinko"], "moods": []}
        )
    out["preferences_block"] = preferences_block({"budget": "luxury"})


def _factory_instructions(out: Dict[str, str]) -> None:
    from google.adk.tools import google_search

    from agents.book_context_agent import create_book_context_agents
    from agents.book_recommendation_agent import create_book_recommendation_agents
    from agents.discovery_agents import create_author_agents, create_city_agents, create_landmark_agents
    from agents.expansion_agent import create_expansion_agents
    from agents.local_atmosphere_agent import create_local_atmosphere_agents
    from agents.place_to_book_agent import create_place_to_book_agents, create_story_researchers
    from agents.region_analyzer_agent import create_region_analyzer_agent
    from agents.trip_composer_agent import create_trip_composer_agent
    from agents.work_prompts import for_kind

    def put(prefix: str, agents) -> None:
        for agent in agents if isinstance(agents, (tuple, list)) else [agents]:
            out[f"{prefix}/{agent.name}"] = agent.instruction

    for kind in ("book", "film", "series"):
        prompts = for_kind(kind, RENDER_VERSION)
        for title, author in ((TITLE, AUTHOR), (TITLE, ""), ("", ""), (ODD_TITLE, ODD_AUTHOR)):
            put(f"factory/{kind}/book_context/{title}|{author}", create_book_context_agents(
                MODEL, google_search, book_title=title, author=author, prompts=prompts, work_kind=kind))
        for create in (create_city_agents, create_landmark_agents, create_author_agents):
            put(f"factory/{kind}/discovery/plain", create(MODEL, google_search, TITLE, AUTHOR, prompts=prompts))
            put(f"factory/{kind}/discovery/vibe_taste",
                create(MODEL, google_search, ODD_TITLE, ODD_AUTHOR, vibe="eerie", taste_context=TASTE, prompts=prompts))
        put(f"factory/{kind}/region/titled", create_region_analyzer_agent(MODEL, TITLE, AUTHOR, prompts=prompts))
        put(f"factory/{kind}/region/untitled", create_region_analyzer_agent(MODEL, prompts=prompts))
        put(f"factory/{kind}/composer", create_trip_composer_agent(MODEL, prompts=prompts))
        put(f"factory/{kind}/expansion", create_expansion_agents(
            MODEL, google_search, TITLE, AUTHOR, "Tokyo", "Find jazz cafés Toru visits", "Waseda (Tokyo)\nShinjuku (Tokyo)",
            prompts=prompts))
        put(f"factory/{kind}/book_recommendation", create_book_recommendation_agents(
            MODEL, google_search, TITLE, AUTHOR, "Tokyo, Kyoto", "loss, memory", prompts=prompts))
        put(f"factory/{kind}/local_atmosphere", create_local_atmosphere_agents(
            MODEL, google_search, "New York, NY 10013", 60, preferences={"budget": "low"}, prompts=prompts))
        put(f"factory/{kind}/place_to_book", create_place_to_book_agents(MODEL, google_search, "Lisbon", prompts=prompts))
        put(f"factory/{kind}/place_to_book", create_story_researchers(MODEL, google_search, "Lisbon", prompts=prompts))


def _user_messages(out: Dict[str, str]) -> None:
    from core import prompts as core_prompts

    for title, author in ((TITLE, AUTHOR), (ODD_TITLE, ODD_AUTHOR)):
        key = f"user/{title}"
        out[f"{key}/discovery/plain"] = core_prompts.build_discovery_prompt(title, author)
        out[f"{key}/discovery/vibe"] = core_prompts.build_discovery_prompt(title, author, vibe="eerie")
        out[f"{key}/discovery/taste"] = core_prompts.build_discovery_prompt(title, author, taste_context=TASTE)
        out[f"{key}/discovery/both"] = core_prompts.build_discovery_prompt(title, author, "cozy", TASTE)
        out[f"{key}/discovery/empty_taste"] = core_prompts.build_discovery_prompt(
            title, author, taste_context={"titles": [], "moods": [""]})
        out[f"{key}/composition/bare"] = core_prompts.build_composition_prompt(title, author, REGIONS)
        out[f"{key}/composition/full"] = core_prompts.build_composition_prompt(
            title, author, REGIONS, book_context=BOOK_CONTEXT, city_discovery=CITIES,
            landmark_discovery=LANDMARKS, author_sites=AUTHOR_SITES, preferences={"budget": "low"})
        out[f"{key}/composition/context_only"] = core_prompts.build_composition_prompt(
            title, author, REGIONS, book_context=BOOK_CONTEXT)
        out[f"{key}/local_atmosphere"] = core_prompts.build_local_atmosphere_prompt(
            title, author, "New York, NY 10013", 60, preferences={"pace": "slow"})
        out[f"{key}/expansion"] = core_prompts.build_expansion_prompt(title, author, "Tokyo", "Find jazz cafés")
        out[f"{key}/book_recommendation"] = core_prompts.build_book_recommendation_prompt(
            title, author, "Tokyo, Kyoto")
    out["user/place_to_book"] = core_prompts.build_place_to_book_prompt("Lisbon")
    out["user/expansion_no_existing_places"] = core_prompts.NO_EXISTING_PLACES


def _no_research(out: Dict[str, str]) -> None:
    from agents.wikidata_nodes import create_research_node, create_wikidata_evidence_node

    out["place_to_book/no_research"] = create_research_node("Lisbon")._func({})
    out["place_to_book/no_evidence"] = create_wikidata_evidence_node("Lisbon")._func(None)


def _wikidata(out: Dict[str, str]) -> None:
    from agents.wikidata_nodes import evidence_text, records_block
    from core.wikidata import WikidataLookup, WikidataWork

    works = [
        WikidataWork(work_qid=f"Q{i}", title=f"Book {i}", authors=["A", "B", "C", "D"], location_qid="Q597")
        for i in range(25)
    ]
    lookup = WikidataLookup(status="found", place_qid="Q597", works=works)
    out["wikidata/records_block"] = records_block(lookup, "Lisbon")
    out["wikidata/evidence_text"] = evidence_text("Research says Pessoa.", lookup, "Lisbon")


def rewrite_journeys() -> Dict[str, dict]:
    """Saved journeys for the rewrite prompt: a book, a film, a story-only stop, old language."""
    book = {
        "headline": "Explore the wizarding world",
        "summary_text": "This itinerary, tailored for a moderate budget, explores stunning Scotland in 1997.",
        "cities": [
            {"name": "Scottish Highlands", "days_suggested": 2, "overview": "Tailored to your preferences.",
             "stops": [
                 {"name": "Glenfinnan Viaduct", "address": "Glenfinnan PH37 4LT", "reason": "Vibrant views.",
                  "book_hook": None, "match_type": "literal", "notes": "Free to view; fits a moderate budget."},
                 {"name": "Loch Shiel", "reason": "Stunning loch that echoes the themes.", "match_type": "vibe"},
             ]},
        ],
    }
    film = {
        "headline": "See the Gatsby mansions",
        "summary_text": "Nick crosses the bay to Gatsby's parties.",
        "cities": [
            {"name": "Sands Point", "days_suggested": 1, "overview": "The film used these spaces.",
             "stops": [
                 {"name": "Sands Point Preserve", "reason": "The film used these spaces for the parties.",
                  "screen_claim": "set_here", "filming_scene": None, "book_hook": "East Egg"},
                 {"name": "Fox Studios", "reason": "Shot here.", "screen_claim": "filmed_here",
                  "filming_scene": "The party scenes", "notes": "Tours on weekdays."},
             ]},
        ],
    }
    return {"book": book, "film": film}


#: ai-private#146: the rewrite cases pin v1 explicitly (as the agent cases pin v15),
#: so a rewrite version bump does not touch them.
REWRITE_RENDER_VERSION = "journey_rewrite_v1"


def _journey_rewrite(out: Dict[str, str]) -> None:
    from core.journey_rewrite import build_prompt

    journeys = rewrite_journeys()
    out["rewrite/book/note"] = build_prompt(journeys["book"], "Harry Potter", "J.K. Rowling", "book", "Old note on a budget", version=REWRITE_RENDER_VERSION)
    out["rewrite/book/empty_note"] = build_prompt(journeys["book"], "Harry Potter", "J.K. Rowling", "book", "", version=REWRITE_RENDER_VERSION)
    out["rewrite/book/no_note"] = build_prompt(journeys["book"], "Harry Potter", "J.K. Rowling", "book", None, version=REWRITE_RENDER_VERSION)
    out["rewrite/film"] = build_prompt(journeys["film"], "The Great Gatsby", "Baz Luhrmann", "film", None, version=REWRITE_RENDER_VERSION)
    out["rewrite/series"] = build_prompt(journeys["film"], ODD_TITLE, ODD_AUTHOR, "series", "A note", version=REWRITE_RENDER_VERSION)
    clean = {"headline": "", "summary_text": "", "cities": [{"name": "Bern", "stops": [{"name": "Bridge"}]}]}
    out["rewrite/clean_no_avoid"] = build_prompt(clean, "Night Train to Lisbon", "Pascal Mercier", "book", "", version=REWRITE_RENDER_VERSION)


def _retry(out: Dict[str, str]) -> None:
    from core.journey_rewrite import retry_prompt

    out["rewrite/retry"] = retry_prompt("PROMPT", "stock wording: 'vibrant' in 'Vibrant views.'" * 10, REWRITE_RENDER_VERSION)


def _judges(out: Dict[str, str]) -> None:
    from evaluation.tools import llm_scorer
    from evaluation.tools.place_recall_scorers import build_alias_prompt, build_filler_prompt
    from evaluation.tools.run_book_recommendation_eval import build_judge_prompt

    itinerary = {"cities": [{"name": "Tokyo", "stops": [{"name": "Waseda", "reason": "Toru studies here."}]}]}
    criteria = {"book_relevance": "Must include Waseda.", "engagement": "Mention Naoko."}
    out["judge/itinerary/plain"] = llm_scorer._build_scoring_prompt(TITLE, AUTHOR, "input", itinerary)
    out["judge/itinerary/prefs"] = llm_scorer._build_scoring_prompt(
        TITLE, AUTHOR, "input", itinerary, preferences={"budget": "low"})
    out["judge/itinerary/criteria_reference"] = llm_scorer._build_scoring_prompt(
        ODD_TITLE, ODD_AUTHOR, "input", itinerary, quality_criteria=criteria, expected_output={"cities": ["Tokyo"]})
    out["judge/itinerary/json_with_preferences"] = llm_scorer.json_instruction(True)
    out["judge/itinerary/json_without_preferences"] = llm_scorer.json_instruction(False)
    out["judge/coverage"] = llm_scorer._build_coverage_prompt(TITLE, AUTHOR, criteria, itinerary)
    case = {"book_title": TITLE, "author": AUTHOR, "destinations": ["Tokyo", "Kyoto"], "themes": ["loss", "memory"]}
    recs = [{"title": "Pachinko", "author": "Min Jin Lee", "recommendation_basis": "themes", "reason": "Loss."}]
    out["judge/book_recommendation"] = build_judge_prompt(case, recs)
    gold = [{"name": "Herzen House", "aliases": ["Griboyedov House"], "city": "Moscow"}, {"name": "Patriarch's Ponds"}]
    stops = [{"name": "Griboyedov House", "city": "Moscow", "address": "Tverskoy Blvd 25"}, {"name": "Arbat"}]
    out["judge/place_recall_alias"] = build_alias_prompt("The Master and Margarita", gold, stops)
    labelled = [{"name": "Arbat", "city": "Moscow", "why": "x" * 400}, {"name": "Bulgakov House"}]
    out["judge/place_recall_filler"] = build_filler_prompt("The Master and Margarita", "Mikhail Bulgakov", labelled)


RENDERERS: Dict[str, Callable[[Dict[str, str]], None]] = {
    "agent_prompts": _agent_prompts,
    "blocks": _blocks,
    "factory_instructions": _factory_instructions,
    "user_messages": _user_messages,
    "no_research": _no_research,
    "wikidata": _wikidata,
    "journey_rewrite": _journey_rewrite,
    "retry": _retry,
    "judges": _judges,
}


def render_all() -> Dict[str, str]:
    """Every case, rendered at ``RENDER_VERSION`` whatever version is current."""
    out: Dict[str, str] = {}
    from agents import work_prompts

    current = work_prompts._SCREEN_OVERLAY
    work_prompts._cache.clear()
    work_prompts._SCREEN_OVERLAY = current.with_name(f"{RENDER_OVERLAY}.json")
    try:
        with pinned_version(RENDER_VERSION):
            for render in RENDERERS.values():
                render(out)
    finally:
        work_prompts._SCREEN_OVERLAY = current
        work_prompts._cache.clear()
    return out

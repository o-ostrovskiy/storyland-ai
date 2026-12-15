"""
Agent prompt versioning.

Loads agent instruction strings from versioned JSON files in agents/prompts/.
Use load_prompts(version) to get a full prompt set, then pass it to workflow
factory functions to control which prompts are used at runtime.

Usage:
    from agents.prompts import load_prompts

    prompts = load_prompts("v3")          # explicit version
    prompts = load_prompts()              # default (CURRENT_PROMPT_VERSION)
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

# v3 (MYS-460): region_analyzer additionally emits country_code + primary_locality,
# the grounded fields the canonical place_key is minted from. Bumped here rather
# than edited into v2.json in place: a published version is immutable. (The
# discovery cache fingerprint hashes both this constant's source text and the
# active JSON's content — see prompt_content_hash() and MYS-462 — so either a
# bump or an in-place edit invalidates stale entries.)
# v4 (ai-private#71): v3 + the place_to_book researcher/formatter revised (literal
# only inside the place typed, invented places come back empty, each book once,
# the real author, queries for regions and countries). Also moves the
# place2book:v1:<version> cache key, so no v3 answer is served under v4.
# v5 (Luga, 2026-11-21): v4 + the place_to_book researcher/formatter revised so
# a small real town is never an early exit: an empty answer only after book
# searches (plus a region/country/history search for small towns), and "5" is a
# target for famous places, not a pass mark. Moves place2book:v1:<version>, so
# the cached Luga not-found (and its kind) are not served under v5.
# v6: v5 + a book-identity step in book_context_researcher/formatter
# (matches_requested_book / identified_title / identified_author), read by
# core/book_identity.py so a title the search resolves to a different work
# stops with BookNotFound instead of a trip for that other book. Also moves the
# place2book cache key to place2book:v1:v6:…, so no v5 answer is served under v6.
# v7 (2026-11-25): v6 + trip_composer emits reading highlights for the
# itinerary page (headline, summary_highlights, overview_highlights, book_hook,
# highlights; all optional on the models). Only trip_composer changed. The bump
# also moves the place2book cache key to place2book:v1:v7:…, a flush of that
# cache that this change does not itself need.
# v8 (2026-12-07, storyland-ai-private#107): v7 + scene-level place discovery.
# landmark_researcher asks for every real, visitable place named in the book or
# documented as a model for one (address + scene or character), after several
# searches including the original language and walking-tour pages, and drops
# the "3-5 landmarks across the cities" goal. Mood-only places only for a city
# with fewer than 3 scene-backed ones, labeled mood_only. landmark_formatter
# keeps every sourced place and fills the new LandmarkInfo.address. Only those
# two agents changed. The discovery cache flips on its own (this source and the
# v8.json content are both in the fingerprint); the bump also moves the
# place2book key to place2book:v1:v8:…, a flush this change does not need.
# v9 (2026-12-08, storyland-ai-private#108): v8 + the trip composer keeps the
# book's places. Stops rank in_book/model first, author sites next, experience
# after, mood_only last; a city keeps every in_book and model place and gets
# more days at the reader's pace (up to CityPlan's 7) instead of the "3-7 stops"
# cap; each reason names its scene or character, and a "reflects the themes"
# reason is allowed only for a mood_only stop. Only trip_composer changed.
# Films and series keep v8's composer text (screen_v1.json pins it). The
# discovery cache flips on its own (fingerprint); the place2book key moves to
# place2book:v1:v9:…, a flush this change does not need.
# v10 (Olga, 2026-12-08; written as v8 in ai PR #343): v9 + trip_composer and
# local_atmosphere_formatter no longer read or mention budget, pace, mood or
# travel style (preferences are parked; see preferences_block), and both ban
# stock brochure phrases. Days come from the stop count (about 3-4 a day), and a
# city still keeps every in_book and model place (more days, up to 7). Moves
# place2book:v1:v10:…, another flush that this change does not itself need.
# v11 (2026-12-09, storyland-ai-private#103): v10 + expansions stay in the parent
# city. expansion_researcher and expansion_formatter ask only for places in the
# parent city or within about 30 km, and leave out a place in another city even
# when it fits the request (prod 2026-12-03: Bogotá and Ciénaga places filed
# under Aracataca). Only those two agents changed; films and series use them too
# (screen_v1.json does not replace them). core/extraction.py's
# drop_off_trip_expansion_places is the code backstop. The bump moves the
# place2book key to place2book:v1:v11:…, a flush this change does not need.
# v12 (Olga, 2026-12-09; written as v11, renumbered after #346 took v11): v11 + JOURNEY_CLARITY_BLOCK below, her "write for
# human understanding" rules as ONE block for every agent that writes
# reader-facing text (plain short words, main point first, no noun stacks, no
# stock travel phrases, no markdown), replacing READER_CLARITY_RULES from v12
# on. A headline came back as "Trace the lavish world of Jay Gatsby…", and a
# summary showed literal **bold** stars on the page. v12.json itself changes
# only trip_composer (a no-markdown line under "Reading highlights" and a
# plain-verb rule on the headline and summary_text). The
# discovery cache flips on its own (this source and v12.json are fingerprinted);
# the place2book key moves to place2book:v2:v12:….
# v13 (2026-12-13, storyland-ai-private#130): v12 + book_recommendation_formatter
# only. The first book-recommendation eval (bookrec_eval_20261210_164541, v12,
# flash-lite: 5/10 pass, no invented book) failed on the reasons: false plot
# facts, generic praise with no tie, bracketed second titles and names, and
# "source book" in reader text. Each reason now names one concrete tie (a
# destination city, or a named theme or character of the reader's book) and
# states only what the researcher found; title and author are the plain English
# title and the cover name; the book is called by its title. The code backstop
# is agents/book_recommendation_agent.py's clean_book_recommendations. The
# discovery cache flips on its own (fingerprint); the place2book key moves to
# place2book:v2:v13:…, a flush this change does not need.
# v14 (2026-12-15, storyland-ai-private#142): v13 + place_to_book only. The new
# place_to_book_story_researcher runs beside the general researcher, once per
# group of story kinds; the formatter labels each book (kind, classic) and fills
# pick, moments and kind_lines, which the place page turns into its sections.
# The story prompt is short on purpose. The first draft put every kind into the
# general prompt, and flash-lite then answered from memory: it searched in 1 of
# 12 runs (v13: 9 of 12; the short prompts: 30 of 36). The place2book key moves
# to place2book:v2:v14:…, which this change needs: a v13 answer has no labels.
CURRENT_PROMPT_VERSION = "v14"

_PROMPTS_DIR = Path(__file__).parent / "prompts"
_cache: dict[str, "AgentPrompts"] = {}


@dataclass(frozen=True)
class AgentPrompts:
    trip_composer: str
    city_researcher: str
    city_formatter: str
    landmark_researcher: str
    landmark_formatter: str
    author_researcher: str
    author_formatter: str
    book_context_researcher: str  # template with {book_ref} and {search_hint} placeholders
    book_context_formatter: str
    reader_profile: str
    region_analyzer: str
    local_atmosphere_researcher: str  # template with {location_label} and {radius_km} placeholders
    local_atmosphere_formatter: str  # template with {location_label} and {radius_km} placeholders
    expansion_researcher: str  # template with {book_title}, {author}, {parent_city}, {action_prompt}, {existing_places}
    expansion_formatter: str  # template with {parent_city}, {action_prompt}
    book_recommendation_researcher: str  # template with {book_title}, {author}, {destinations}, {themes}
    book_recommendation_formatter: str   # template with {book_title}, {author}, {destinations}, {themes}
    place_to_book_researcher: str  # template with {place}
    place_to_book_formatter: str  # template with {place}
    # From v14: template with {place} and {searches}; "" in older versions, which
    # run the general researcher alone.
    place_to_book_story_researcher: str = ""


#: storyland-ai-private#12: two works can share a title (Jerri Holan's
#: "Norwegian Wood", on Norwegian wooden architecture, and Murakami's novel).
#: The title AND the author name the work; this line says so in every
#: discovery agent that can name or keep a place.
SAME_TITLE_RULE = (
    "The title and the author together name this work. Another work may share "
    "this title: use only places tied to this title by this author, and leave "
    "out any place that belongs to a different work with the same title."
)


def book_identity_block(book_title: str, author: str) -> str:
    """Title + author header for the discovery agents that had neither.

    storyland-ai-private#12: under the graph runtime (ADR #24) a node sees only
    its trigger chain. The researchers get ``book_facts_block``; the
    formatters and ``region_analyzer`` got no title or author at all. A
    region analyzer that sees only city names has nothing to separate
    Holan's "Norwegian Wood" from Murakami's, and the secondary region came
    back as Tokyo. ``tests/unit/test_book_identity_reaches_every_agent.py``
    fails if any agent in the discovery graph lacks the title or the author.

    In THIS module for the same reason as ``book_facts_block``: the cache
    version fingerprints ``agents.prompts``, so editing this text flips the
    discovery namespace and old region sets are never replayed.
    """
    return "\n".join(
        [
            "BOOK IDENTITY (explicit — the conversation may not contain it):",
            f'Title: "{book_title}"',
            f"Author: {author}",
            SAME_TITLE_RULE,
        ]
    ) + "\n\n"


def book_facts_block(
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
) -> str:
    """Explicit book-facts header prepended to graph-scoped researcher instructions.

    Under the ADK 2 graph runtime (ADR #24) a node's conversation is scoped to
    its trigger chain: the city/landmark/author researchers receive only the
    BookContext emitted by their direct predecessor — which carries locations,
    period, and themes but NOT the exact title, author, or the reader's
    vibe/taste biasing that ride the discovery user prompt. On 1.x templates
    they saw all of it implicitly. This block restores those facts explicitly.

    Lives in THIS module deliberately: core/cache_version.py fingerprints
    ``agents.prompts`` source, so any edit here flips the discovery cache
    namespace. Baking the block in the factory modules instead would change
    effective instructions WITHOUT invalidating cached discovery results —
    the MYS-222/MYS-462 class of error.
    """
    lines = [
        "BOOK FACTS (explicit — the conversation may not contain them):",
        f'Title: "{book_title}"',
        f"Author: {author}",
        SAME_TITLE_RULE,
    ]
    if vibe:
        lines.append(f"Reader's requested vibe: {vibe}")
    if taste_context:
        titles = ", ".join(taste_context.get("titles") or [])
        moods = ", ".join(taste_context.get("moods") or [])
        if titles:
            lines.append(f"Reader also loved: {titles}")
        if moods:
            lines.append(f"Reader's preferred moods: {moods}")
    return "\n".join(lines) + "\n\n"


def preferences_block(preferences: dict | None) -> str:
    """Explicit reader-preferences block for graph-scoped agent instructions.

    Appending preferences to a flow's initial user prompt only reaches the
    FIRST node of the graph (trigger-chain scoping, ADR #24); any agent
    deeper in the chain needs them baked into its instruction. Empty when no
    preferences were supplied — the instruction is byte-identical to the
    no-preferences build. Lives in this cache-fingerprinted module for the
    same reason as book_facts_block.

    Parked (Olga, 2026-12-08): reader preferences (budget, pace, mood, travel
    style) are NOT sent to the model for now. The model echoed them back as
    stock lines ("moderate pace", "moderate budget"), and the site does not
    let readers set them. The API still accepts the field, so no client
    breaks; this block is always empty until preferences come back.
    """
    del preferences  # parked: accepted by the API, never put in a prompt
    return ""


def prompt_content_hash(version: str = CURRENT_PROMPT_VERSION) -> str:
    """Short hash of a prompt version's JSON *content* (MYS-462).

    The version label alone can't distinguish an in-place edit of vN.json from
    the published vN, so this is what both the discovery cache fingerprint
    (core/cache_version.py) and the Langfuse trace metadata carry. Best-effort:
    returns '' if the file can't be read, never raises.
    """
    try:
        data = (_PROMPTS_DIR / f"{version}.json").read_bytes()
    except OSError:
        return ""
    return hashlib.sha1(data).hexdigest()[:12]


def load_prompts(version: str = CURRENT_PROMPT_VERSION) -> AgentPrompts:
    """
    Load agent prompts for a given version from agents/prompts/{version}.json.

    Results are cached in-process so repeated calls are free.

    Args:
        version: Prompt version identifier, e.g. "v1", "v2", "v3". Defaults to
                 CURRENT_PROMPT_VERSION ("v3").

    Returns:
        AgentPrompts dataclass with all agent instruction strings.

    Raises:
        FileNotFoundError: If agents/prompts/{version}.json does not exist.
    """
    if version not in _cache:
        path = _PROMPTS_DIR / f"{version}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Prompt version '{version}' not found. "
                f"Expected file: {path}. "
                f"Available versions: {[p.stem for p in _PROMPTS_DIR.glob('*.json')]}"
            )
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        agents_data = _inject_clarity_rules(
            _inject_tone_guardrail(data["agents"]), version=version
        )
        _cache[version] = AgentPrompts(**agents_data)
    return _cache[version]


# Agents that emit reader-facing explanation text ("why it fits" / reason /
# overview / summary). The rec-explanation tone guardrail clause is appended to
# each so the model never writes reader-directed judgement. Researcher agents
# (which only gather candidates) and pure formatters that don't author the
# explanation copy are intentionally excluded.
_EXPLANATION_AGENTS = (
    "trip_composer",
    "local_atmosphere_formatter",
    "expansion_formatter",
    "book_recommendation_formatter",
    "place_to_book_formatter",
)


# Agents that write the one-line "connection" / "relevance" text on a city or
# landmark ("why this place is linked to the book"). They get the clarity rules
# below but not the tone guardrail, which was scoped to the explanation agents.
_CONNECTION_AGENTS = (
    "city_formatter",
    "landmark_formatter",
)

# Clarity rules for every reader-facing explanation (2026-11-22). Readers found
# some "why this place is connected" lines hard to follow: packed noun strings,
# unclear "it"/"this", the link to the book implied rather than stated. Adapted
# from ksoomro's "write for human understanding" rules (TLDR community thread,
# distilled from arXiv 2610.29162) for a literary-travel reader.
#
# Lives in THIS module, not core/guardrails, on purpose: core/cache_version.py
# fingerprints agents.prompts source, so editing this text flushes cached
# discovery results instead of serving old wording (the MYS-462 class of error).
# No braces in the text: several instructions are str.format templates.
READER_CLARITY_RULES = (
    "\n\n## WRITE FOR THE READER'S UNDERSTANDING (explanation text)\n"
    "Every reader-facing sentence you write (connection, relevance, reason, "
    "why it fits, overview, summary, description) must be understood on one "
    "read by a curious traveler who may not know the book well. A few extra "
    "words are worth it when they make the link clearer.\n"
    "- Say the link first and say it plainly: what happens in the book at this "
    "place, who is there, or why the author wrote about it. Then, if there is "
    "room, why it is worth seeing today.\n"
    "- Name the actors. Use the character's, author's or book's name instead of "
    "an unclear \"it\", \"this\" or \"they\".\n"
    "- Keep the subject next to its verb. Split a sentence that carries more "
    "than one idea instead of nesting clauses inside it.\n"
    "- Unpack noun stacks (\"Victorian dockside smuggling-scene backdrop\") "
    "into a phrase that shows the relationship (\"the docks where the smugglers "
    "meet in chapter 3\"). Keep small connecting words such as \"that\", "
    "\"where\" and \"because\".\n"
    "- Prefer familiar, precise words over unusual word pairs, invented verbs "
    "or places that \"whisper\" and \"breathe\". A metaphor is fine only when it "
    "makes the point clearer.\n"
    "- Explain a needed literary or historical term in a few words the first "
    "time it appears.\n"
    "- Keep every fact, qualification and hedge from the research (\"inspired "
    "by\", \"likely\", \"the author never named it\"). Add nothing the research "
    "does not support. If the link is loose, say so honestly rather than "
    "dressing it up.\n"
    "- Respect every length limit in these instructions (for example \"one "
    "sentence\"), but never compress so far that the link becomes ambiguous.\n"
    "- Plain prose inside text fields: no markdown, bullets or headings there. "
    "American spelling.\n"
    "Before returning, reread each explanation as that traveler: could they "
    "tell, without rereading or guessing, how this place is tied to the book?"
)


# Olga's "write for human understanding" rules (2026-11-22; her file
# storyland_marketing/_common/voice/WRITE-FOR-UNDERSTANDING.md, "Codex block"),
# adapted for a model that writes journey text, as the ONE block every
# reader-facing writer gets from prompt v12 on (Olga, 2026-12-09). It supersedes
# READER_CLARITY_RULES for v12+: older versions keep their old block, so a
# pinned v11 eval run is byte-identical to before. Defined once here and
# appended at load time, never copied into a JSON prompt by hand. Same module
# and same no-braces rule as READER_CLARITY_RULES (cache fingerprint; several
# instructions are str.format templates).
JOURNEY_CLARITY_BLOCK = (
    "\n\n## WRITE FOR HUMAN UNDERSTANDING (every text a reader sees)\n"
    "These rules cover every reader-facing text you write: headline, title, "
    "summary, overview, reason, book hook, tip, note, connection, relevance, "
    "why it fits, highlights and travel notes. The reader is a curious traveler "
    "who may not know the book well. They must follow each sentence on one "
    "read, and a few extra words are worth it when they make the meaning "
    "clearer.\n"
    "- Plain text only. No markdown anywhere: no asterisks (* or **), no "
    "underscores for emphasis, no # headings, no bullet characters inside a "
    "text field. The app bolds names and highlight phrases itself, and any "
    "star you write is printed on the page as a star.\n"
    "- Put the main point first: what happens in the book at this place, who "
    "is there, or why the author wrote about it. Then, if there is room, why it "
    "is worth seeing today.\n"
    "- Use short, familiar words that a reader could say aloud without "
    "stumbling. Write \"follow\" or \"see\", not \"trace\"; \"rich\" or "
    "\"grand\", not \"lavish\" or \"opulent\"; \"use\", not \"leverage\"; "
    "\"start\", not \"embark\"; \"look at\", not \"delve into\"; \"famous\", "
    "not \"iconic\"; \"neat\", not \"manicured\". At most one adjective "
    "before a noun, and no alliteration or tongue-twisters in a headline.\n"
    "- No stock travel phrases: never \"breathtaking\", \"stunning\", "
    "\"nestled\", \"vibrant\", \"hidden gem\", \"iconic\", \"quintessential\", "
    "\"tapestry\", \"storied\", \"evocative\", \"opulent\", \"lavish\", "
    "\"rugged\", \"sun-drenched\", \"transformative\", \"pivotal\", \"a "
    "must-see\", \"step back in time\", \"the world of\", \"immerse yourself\", "
    "\"embark on\". Never use \"trace\", \"explore\", \"uncover\" or \"navigate\" "
    "for what a traveler or a character does, and do not open a sentence with "
    "\"Experience\", \"Discover\", \"Explore\" or \"Trace\". Say the specific "
    "thing instead.\n"
    "- Name the actors. Use the character's, author's or book's name instead of "
    "an unclear \"it\", \"this\" or \"they\", and say who does what.\n"
    "- Keep the subject next to its verb. Split a sentence that carries more "
    "than one idea instead of nesting clauses inside it.\n"
    "- Unpack noun stacks (\"Victorian dockside smuggling-scene backdrop\") "
    "into a phrase that shows the relationship (\"the docks where the smugglers "
    "meet in chapter 3\"). Keep small connecting words such as \"that\", "
    "\"where\" and \"because\".\n"
    "- No invented verbs and no strained personification: a place does not "
    "\"whisper\", \"breathe\" or \"beckon\". A metaphor is fine only when it "
    "makes the point clearer.\n"
    "- Explain a needed literary or historical term in a few words the first "
    "time it appears.\n"
    "- Keep every fact, name, qualification and hedge from the research "
    "(\"inspired by\", \"likely\", \"the author never named it\"). Add nothing "
    "the research does not support. If the link is loose, say so honestly "
    "rather than dressing it up.\n"
    "- Respect every length limit in these instructions, but never compress so "
    "far that the meaning becomes unclear.\n"
    "- Normal English punctuation: a possessive keeps its apostrophe "
    "(\"William Thacker's house\", \"Tony's restaurant\", \"the residents' "
    "gardens\"), never \"Thackers house\".\n"
    "- Call the trip a \"journey\", never an \"itinerary\".\n"
    "- American spelling (neighborhood, traveler, color).\n"
    "Before returning, read each text as that traveler: could they follow it "
    "without rereading or guessing, is every word one they would use "
    "themselves, and is there no star or other markdown in it?"
)

# Agents that get the v12 block but had no clarity rules before: the region
# analyzer writes the region picker's "highlights" and "travel_note" lines.
_V12_EXTRA_WRITERS = ("region_analyzer",)

_JOURNEY_CLARITY_FROM = 12


def _version_number(version: str) -> int:
    """``"v11"`` -> 11; anything unparseable (a test label) counts as current."""
    try:
        return int(version.lstrip("v"))
    except ValueError:
        return _version_number(CURRENT_PROMPT_VERSION)


def clarity_block(version: str = CURRENT_PROMPT_VERSION) -> str:
    """The reader-clarity block a prompt version appends to its writers."""
    if _version_number(version) >= _JOURNEY_CLARITY_FROM:
        return JOURNEY_CLARITY_BLOCK
    return READER_CLARITY_RULES


def clarity_writers(version: str = CURRENT_PROMPT_VERSION) -> tuple[str, ...]:
    """Every agent that gets the clarity block under ``version``."""
    writers = _EXPLANATION_AGENTS + _CONNECTION_AGENTS
    if _version_number(version) >= _JOURNEY_CLARITY_FROM:
        writers += _V12_EXTRA_WRITERS
    return writers


def _inject_clarity_rules(
    agents_data: dict, version: str = CURRENT_PROMPT_VERSION
) -> dict:
    """Append the version's clarity block to every agent that writes reader-facing text.

    Covers the explanation agents (which also get the tone guardrail), the
    city/landmark formatters that write the "connection" line and, from v12,
    the region analyzer. Idempotent, and returns a shallow copy like
    _inject_tone_guardrail.
    """
    block = clarity_block(version)
    out = dict(agents_data)
    for name in clarity_writers(version):
        instruction = out.get(name)
        if isinstance(instruction, str) and block not in instruction:
            out[name] = instruction + block
    return out


def _inject_tone_guardrail(agents_data: dict) -> dict:
    """Append the reader-safety tone guardrail to explanation-producing prompts.

    Returns a shallow copy with the guardrail appended to each explanation
    agent's instruction. Idempotent: skips an instruction that already carries
    the clause (the cache also makes load_prompts a no-op after the first call).

    The guardrail constant is imported lazily here (not at module load) so the
    ``agents`` package never imports the heavy ``core`` package at import time,
    avoiding an agents<->core import cycle. By the time load_prompts() first
    runs, all modules are fully initialized.
    """
    from core.guardrails import READER_TONE_GUARDRAIL

    out = dict(agents_data)
    for name in _EXPLANATION_AGENTS:
        instruction = out.get(name)
        if isinstance(instruction, str) and READER_TONE_GUARDRAIL not in instruction:
            out[name] = instruction + READER_TONE_GUARDRAIL
    return out

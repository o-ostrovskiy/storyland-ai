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
# v15 (2026-12-15, "every prompt we use must be versioned"): v14 with no change
# to any text a model sees. The fixed text that lived in code (book identity and
# book facts headers, SAME_TITLE_RULE, the book-context reference and search
# hints, JOURNEY_CLARITY_BLOCK, the tone guardrail, every flow's user message
# the place-to-book search phrases and the Wikidata records note) moved into v15.json's "blocks" and "messages"
# (see prompt_text()). Every rendered prompt is byte-identical to v14
# (tests/unit/test_prompt_renders_unchanged.py), but the content hash and this
# source changed, so the discovery and compose caches refill once, and the
# place2book key moves to place2book:v2:v15:….
# v16 (2026-12-17, Olga: "the search became very long"): v15 + landmark_researcher
# writes one line per place (name | address | city | label | scene | source) and
# no introduction or summary, instead of free text. The step is the longest in a
# book's discovery and its time is the time the research model needs to write
# its answer (about 87 tokens a second on gemini-3.8-flash). On the 17-book
# place recall eval the answer fell from about 2,700 to 1,000 tokens and the
# step from 24.6 s to 13.5 s (median), with route recall 78% vs 76% and filler
# 9% vs 7%, one run each. Only landmark_researcher changed; films and series
# replace that agent (screen overlay). The landmark research key moves, so each
# book's landmark research runs once more; the discovery and compose caches
# refill once, and the place2book key moves to place2book:v2:v16:….
# v17 (2026-12-21, storyland-ai-private#8): v16 + place_to_book only. The place a
# reader typed used to be pasted into the instructions some 40 times, so text
# after a place name read as part of the rules. It now appears once per agent,
# inside a <destination> block declared as data, and the rest of the text says
# DESTINATION; the user message and the search phrases carry no reader text at
# all. The place2book key moves to place2book:v3:v17:…, which this change needs;
# the discovery and compose caches refill once, which it does not.
# v18 (2026-12-21, storyland-ai-private#167): v17 + the two book_recommendation
# agents. In the eval of 2026-12-16 (v15: 5 of 10 books) all four bad reasons
# were on "author" picks: tied to the author or the style only, too general, or
# carrying the reader's book's subject over to another book. Every suggestion
# now needs a tie to a journey city or a theme of the reader's book, and its
# reason names that tie and says only what the research says about the
# suggested book. The saved book suggestions refill, which this change needs;
# the discovery and compose caches refill once, which it does not.
# The place2book key moves to place2book:v3:v18:…, a flush that this change does not need.
# Same version, storyland-team-os#78: two new agents, place_to_story_researcher
# and place_to_story_formatter, find films and series for a place. They run in a
# workflow of their own (core/place_stories.py), so every place_to_book
# text is v17's.
# v19 (2026-12-25, storyland-ai-private#174): v18 + the near-me flow's location is
# data, as v17 made the typed place. The two local_atmosphere agents quote the
# reader's location label once, inside a <location> block declared as data, and
# the rest of their text says LOCATION; the local_atmosphere user message no
# longer carries the label (the executor keys the saved outing on it directly).
# The label is cleaned like a typed place (common.place_text). Only those two
# agents and that message changed. The saved outings refill, which this change
# needs; the discovery and compose caches refill once, and the place2book key
# moves to place2book:v3:v19:…, a flush that this change does not need.
# v20 (2026-12-26, the P2 run): v19 + eight cards at once, so that one paid eval run
# covers them. What changed per agent, and why, is in evaluation/PROMPT_CHANGELOG.md
# (this note is history, not a second list). Each cache refills only when its own
# flow's texts changed (core/cache_version.py, ai-private#187).
# v21 (2026-12-26, ai-private#190): the two agents that write a whole journey get the word
# check's own list (core.journey_rewrite.refused_words), and the composer's examples no
# longer use refused words. Only trip_composer and local_atmosphere_formatter changed.
CURRENT_PROMPT_VERSION = "v21"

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
    # From v18: films and series for a place; "" in older versions, which find none.
    place_to_story_researcher: str = ""  # template with {place} and {searches}
    place_to_story_formatter: str = ""  # template with {place}

    @property
    def version(self) -> str:
        """The prompt version these instructions were loaded from.

        storyland-ai-private#153: every agent factory reads the fixed blocks
        (book identity and facts, the book-context reference and search hints,
        the story searches) of THIS version, so an eval of a candidate
        (``--prompt-version vN``) tests vN's blocks, not the current ones. Not
        a dataclass field, so ``dataclasses.asdict`` (the Langfuse prompt sync,
        the render pins) still lists only agent instructions. A set built by
        hand, without ``load_prompts`` or ``for_kind``, is the current version.
        """
        return getattr(self, "_version", CURRENT_PROMPT_VERSION)


def with_version(prompts: "AgentPrompts", version: str) -> "AgentPrompts":
    """Mark ``prompts`` as loaded from ``version`` (see ``AgentPrompts.version``).

    Set after ``dataclasses.replace`` too: a replaced copy starts unmarked.
    """
    object.__setattr__(prompts, "_version", version)
    return prompts


_LEGACY_SHARED = "legacy_shared"
_shared_cache: dict[str, dict] = {}


def prompt_text(version: str = CURRENT_PROMPT_VERSION) -> dict:
    """The fixed text a prompt version sends besides its agent instructions.

    ``{"blocks": {...}, "messages": {...}}``: ``blocks`` are the pieces added to
    agent instructions (book identity and book facts headers, the same-title
    rule, the book-context reference and search hints, the clarity block, the
    tone guardrail); ``messages`` are the user messages each flow sends and the
    Wikidata records note. From v15 the version file carries them itself, so a
    change to any of them is a new prompt version and moves the content hash
    (and so the cache) like any other prompt edit. v2-v14 have none of their
    own and read ``legacy_shared.json``, the text frozen as the code held it
    when it moved out (2026-12-13), so a pinned old version renders as before.
    """
    if version not in _shared_cache:
        path = _PROMPTS_DIR / f"{version}.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if "blocks" not in data:
            data = json.loads((_PROMPTS_DIR / f"{_LEGACY_SHARED}.json").read_text(encoding="utf-8"))
        _shared_cache[version] = {"blocks": data["blocks"], "messages": data["messages"]}
    return _shared_cache[version]


def prompt_block(name: str, version: str = CURRENT_PROMPT_VERSION) -> str:
    """One fixed instruction piece of ``version`` (see ``prompt_text``)."""
    return prompt_text(version)["blocks"][name]


def prompt_message(name: str, version: str = CURRENT_PROMPT_VERSION) -> str:
    """One fixed user-message template of ``version`` (see ``prompt_text``)."""
    return prompt_text(version)["messages"][name]


#: storyland-ai-private#12: two works can share a title (Jerri Holan's
#: "Norwegian Wood", on Norwegian wooden architecture, and Murakami's novel).
#: The title AND the author name the work; this line says so in every
#: discovery agent that can name or keep a place. Text: the version file's
#: ``blocks.same_title_rule``.
SAME_TITLE_RULE = prompt_block("same_title_rule")


def book_identity_block(book_title: str, author: str, version: str = CURRENT_PROMPT_VERSION) -> str:
    """Title + author header for the discovery agents that had neither.

    storyland-ai-private#12: under the graph runtime (ADR #24) a node sees only
    its trigger chain. The researchers get ``book_facts_block``; the
    formatters and ``region_analyzer`` got no title or author at all. A
    region analyzer that sees only city names has nothing to separate
    Holan's "Norwegian Wood" from Murakami's, and the secondary region came
    back as Tokyo. ``tests/unit/test_book_identity_reaches_every_agent.py``
    fails if any agent in the discovery graph lacks the title or the author.

    The text is ``blocks.book_identity`` of ``version`` (the factories pass
    their prompts' version, ai-private#153), so editing it is a prompt-version
    change and flips the discovery namespace; old region sets are never replayed.
    """
    return prompt_block("book_identity", version).format(
        book_title=book_title, author=author, same_title_rule=prompt_block("same_title_rule", version)
    )


def book_facts_block(
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """Explicit book-facts header prepended to graph-scoped researcher instructions.

    Under the ADK 2 graph runtime (ADR #24) a node's conversation is scoped to
    its trigger chain: the city/landmark/author researchers receive only the
    BookContext emitted by their direct predecessor — which carries locations,
    period, and themes but NOT the exact title, author, or the reader's
    vibe/taste biasing that ride the discovery user prompt. On 1.x templates
    they saw all of it implicitly. This block restores those facts explicitly.

    The text is ``blocks.book_facts*`` of ``version`` (content hashed into the
    cache version, MYS-222/MYS-462; the factories pass their prompts' version,
    ai-private#153); only the choice of lines lives here.
    """
    lines = [
        prompt_block("book_facts", version).format(
            book_title=book_title, author=author, same_title_rule=prompt_block("same_title_rule", version)
        )
    ]
    if vibe:
        lines.append(prompt_block("book_facts_vibe", version).format(vibe=vibe))
    if taste_context:
        titles = ", ".join(taste_context.get("titles") or [])
        moods = ", ".join(taste_context.get("moods") or [])
        if titles:
            lines.append(prompt_block("book_facts_loved", version).format(titles=titles))
        if moods:
            lines.append(prompt_block("book_facts_moods", version).format(moods=moods))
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
            _inject_tone_guardrail(data["agents"], version=version), version=version
        )
        _cache[version] = with_version(AgentPrompts(**agents_data), version)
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
    "place_to_story_formatter",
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
# distilled from arXiv 2610.29162) for a literary-travel reader. v2-v11 append
# it; its text is ``blocks.clarity_block_before_v12`` in legacy_shared.json.
READER_CLARITY_RULES = prompt_text(_LEGACY_SHARED)["blocks"]["clarity_block_before_v12"]


# Olga's "write for human understanding" rules (2026-11-22; her file
# storyland_marketing/_common/voice/WRITE-FOR-UNDERSTANDING.md, "Codex block"),
# adapted for a model that writes journey text, as the ONE block every
# reader-facing writer gets from prompt v12 on (Olga, 2026-12-09). It supersedes
# READER_CLARITY_RULES for v12+. Its text is the current version's
# ``blocks.clarity_block``, appended at load time, never copied into an agent's
# instruction by hand. No braces in it: several instructions are str.format
# templates.
JOURNEY_CLARITY_BLOCK = prompt_block("clarity_block")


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
    blocks = prompt_text(version)["blocks"]
    if _version_number(version) >= _JOURNEY_CLARITY_FROM:
        return blocks["clarity_block"]
    return blocks["clarity_block_before_v12"]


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


def _inject_tone_guardrail(
    agents_data: dict, version: str = CURRENT_PROMPT_VERSION
) -> dict:
    """Append the reader-safety tone guardrail to explanation-producing prompts.

    Returns a shallow copy with the guardrail appended to each explanation
    agent's instruction. Idempotent: skips an instruction that already carries
    the clause (the cache also makes load_prompts a no-op after the first call).

    The clause is the version's ``blocks.tone_guardrail``;
    ``core.guardrails.READER_TONE_GUARDRAIL`` is the same text, read from here.
    """
    guardrail = prompt_block("tone_guardrail", version)
    out = dict(agents_data)
    for name in _EXPLANATION_AGENTS:
        instruction = out.get(name)
        if isinstance(instruction, str) and guardrail not in instruction:
            out[name] = instruction + guardrail
    return out

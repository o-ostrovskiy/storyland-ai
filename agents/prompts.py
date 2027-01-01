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

# A published version is immutable: a prompt change is a new vN.json and a bump
# here, never an edit in place. What each version changed, and why, is in
# evaluation/PROMPT_CHANGELOG.md. Each cache refills only when its own flow's
# texts changed (core/cache_version.py).
CURRENT_PROMPT_VERSION = "v20"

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

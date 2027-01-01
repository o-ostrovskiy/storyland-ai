"""Content fingerprint used to auto-invalidate the Discovery result cache.

The Discovery cache (``core.cache`` / ``core.disk_cache``) persists across
restarts and redeploys. Without a version in the key, entries computed before a
model or prompt change would keep being served.

So every cache key carries a version hash of the inputs that determine the
output:

* the active model name,
* the source text of the code that builds the flow's requests and instructions, and
* the prompt texts that THIS flow sends (its agents, blocks and messages in
  ``agents/prompts/vN.json``), not the version number and not the other flows' texts
  (ai-private#187): a prompt version that leaves a flow's texts alone leaves its
  saved answers alone.

Any change to the model or those prompts changes the hash, so earlier entries
stop matching and expire by TTL. A deploy that changes nothing recomputes
nothing, so no cache warmup is needed after a deploy.

The fingerprint never raises: a module or prompt that can't be read (e.g. a
frozen/stripped build) contributes ``_UNREADABLE``, a value that is new in
every process, so each boot misses the cache instead of serving entries built
by code it could not see.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import uuid
from dataclasses import dataclass, replace

from common.logging import get_logger

logger = get_logger(__name__)

#: What an unreadable module or prompt contributes to the cache version
#: (storyland-ai-private#34). The value is new in every process, so every boot
#: gets a new version: the cache misses rather than serving answers that old
#: code may have built.
_UNREADABLE = f"<unreadable:{uuid.uuid4().hex}>"

# Modules whose text determines the discovered region set. A change to any of
# these must invalidate cached discovery results.
#
# ``models.discovery`` (MYS-460): the cached value is a discovery payload, so
# the payload's shape is an input to it. A schema change must not leave entries
# of the old shape in a persistent cache.
#
# The prompt texts are data, not source, so inspect.getsource() can't see them.
# compute_cache_version() hashes the ones the flow sends (FLOW_TEXTS), so an
# in-place JSON edit flushes the cache too (MYS-462). ``module:function`` names
# one function: the rest of ``core.prompts`` and ``agents.prompts`` serves other
# flows (ai-private#187).
#
# ``models.place_key`` and ``core.regions``: every ``place_key`` in a cached
# payload was minted by ``mint_checked_place_key()`` and applied in
# ``enrich_region_analysis``. A fix to how a key is minted must reach cached
# entries too. (An edit to ``validate_region_selection`` in ``core.regions``
# flushes the cache without need; that is the safe side to be wrong on.)
#
# ``core.book_identity`` decides which fresh runs may reach the cache at all. A
# stricter guard must not be bypassed by entries the looser one let in.
_PROMPT_MODULES = (
    "core.prompts:build_discovery_prompt",
    "agents.prompts:book_facts_block",
    "agents.prompts:book_identity_block",
    "models.discovery",
    "models.place_key",
    "core.regions",
    "core.book_identity",
    # ai-private#102: the screen formatter's schema. Cached research written
    # before ``is_fictional_world`` could be null carries the old default
    # False, which the site would read as a decided "real world".
    "models.screen",
    # storyland-ai-private#12: the discovery factories wire the book identity
    # into each agent's instruction, so a wiring change there changes what the
    # model is told. The orchestrator is left out: it also builds the
    # place→book, expansion and recommendation flows.
    "agents.book_context_agent",
    "agents.discovery_agents",
    "agents.region_analyzer_agent",
)

# The inputs to a COMPOSED envelope (ADR #40): the function that builds its message,
# the composer agent (instruction wiring, output_key, output ceiling), the
# response schema the model is constrained to, and the truncation detector that
# decides which outputs are complete enough to store. A composer-only change
# re-pays composes but never the costlier discovers. The Discovery inputs are not
# here (ai-private#187): the compose key holds a digest of the whole composer
# message, so a discovery that found something else is another key anyway. The
# guards that run after the model (core.extraction, core.guardrails) are absent:
# the cache stores the raw envelope and re-runs them on every hit, so a guard
# fix applies to hits at once.
_COMPOSE_MODULES = (
    "core.prompts:build_composition_prompt",
    "agents.trip_composer_agent",
    "models.itinerary",
    "agents.composer_truncation",
)


def _module_source(module_name: str) -> str:
    """The source of a module, or of one function in it (``module:function``);
    ``_UNREADABLE`` (logged) if it can't be read."""
    try:
        name, _, function = module_name.partition(":")
        module = importlib.import_module(name)
        return inspect.getsource(getattr(module, function) if function else module)
    except Exception as exc:  # noqa: BLE001 - versioning must not break boot; logged below
        logger.warning("cache_version_source_unreadable", module=module_name, error_type=type(exc).__name__)
        return _UNREADABLE


@dataclass(frozen=True)
class FlowTexts:
    """The prompt texts one flow sends, by their names in the version file."""

    agents: tuple[str, ...]
    messages: tuple[str, ...] = ()
    blocks: tuple[str, ...] = ()


# The two main flows and the two place flows (ai-private#187). The clarity block and
# the tone guardrail are not listed: load_prompts() writes them into the agents that
# get them, so they are in those agents' texts. A film's own texts are in its
# discovery key (screen_prompt_hash). ``tests/unit/test_flow_cache_keys.py`` edits every
# text of the version file and fails when a flow sends one that is not listed here.
FLOW_TEXTS = {
    "discovery": FlowTexts(
        agents=(
            "book_context_researcher", "book_context_formatter", "city_researcher", "city_formatter",
            "landmark_researcher", "landmark_formatter", "author_researcher", "author_formatter", "region_analyzer",
        ),
        messages=(
            "discovery", "discovery_vibe", "discovery_taste", "discovery_taste_books", "discovery_taste_moods",
        ),
        blocks=(
            "same_title_rule", "book_identity", "book_facts", "book_facts_vibe", "book_facts_loved",
            "book_facts_moods", "book_context_ref", "book_context_ref_with_author", "book_context_search_hint", "no_tools",
        ),
    ),
    "compose": FlowTexts(
        agents=("trip_composer",),
        messages=(
            "composition_header", "composition_regions", "composition_book_context", "composition_grounded",
            "composition_footer",
        ),
    ),
    "place_to_book": FlowTexts(
        agents=("place_to_book_researcher", "place_to_book_story_researcher", "place_to_book_formatter"),
        messages=("place_to_book", "place_to_book_no_research"),
        blocks=(
            "place_to_book_crime_history_searches", "place_to_book_nonfiction_searches",
            "place_to_book_love_family_searches",
        ),
    ),
    "place_to_story": FlowTexts(
        agents=("place_to_story_researcher", "place_to_story_formatter"),
        messages=("place_to_story", "place_to_story_again"),
        blocks=("place_to_story_searches",),
    ),
}
# A Wikidata run also sends the records note; production runs without it.
FLOW_TEXTS["place_to_book_wikidata"] = replace(
    FLOW_TEXTS["place_to_book"],
    messages=(*FLOW_TEXTS["place_to_book"].messages, "wikidata_records_note", "place_to_book_no_evidence"),
)


# Place answers saved before ai-private#187 sit under the version number. While the
# texts are the ones that number stood for, the key keeps it, so the change of keys
# itself refills nothing. Any edit of those texts gives another digest and a new key.
_SAVED_UNDER_VERSION = {
    "296adc0d7e4d": "v18",  # place_to_book
    "501624e3f50e": "v18",  # place_to_story
}


def _prompt_data(texts: FlowTexts, flow: str) -> str:
    """The prompt texts, or ``_UNREADABLE`` (logged)."""
    try:
        from agents.prompts import load_prompts, prompt_block, prompt_message

        prompts = load_prompts()
        found = [getattr(prompts, name) for name in texts.agents]
        found += [prompt_message(name) for name in texts.messages]
        found += [prompt_block(name) for name in texts.blocks]
        return "\x00".join(found)
    except Exception as exc:  # noqa: BLE001 - versioning must not break boot; logged below
        logger.warning("cache_version_prompt_unreadable", flow=flow, error_type=type(exc).__name__)
        return _UNREADABLE


def flow_prompt_label(flow: str) -> str:
    """The part of a place key that moves when the flow's own prompt texts change."""
    digest = hashlib.sha1(_prompt_data(FLOW_TEXTS[flow], flow).encode("utf-8")).hexdigest()[:12]
    return _SAVED_UNDER_VERSION.get(digest, digest)


def compute_cache_version(
    model_name: str, prompt_modules=_PROMPT_MODULES, prompt_data: str | None = None
) -> str:
    """A short, stable hash over the model name + the code that builds the prompts +
    the prompt texts; by default the Discovery flow's.

    Deterministic for a given (model, prompt-source, prompt-data) triple and 12
    hex chars long so it stays readable in logs and keys. ``prompt_data`` is
    another flow's texts.
    """
    parts = [model_name or ""]
    parts.extend(_module_source(name) for name in prompt_modules)
    parts.append(_prompt_data(FLOW_TEXTS["discovery"], "discovery") if prompt_data is None else prompt_data)
    digest = hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()
    return digest[:12]


def compute_compose_cache_version(model_name: str, max_output_tokens: int) -> str:
    """The compose cache namespace: the composer's own code, texts and output ceiling.

    ``max_output_tokens`` lives in ``common.config``; hashing that whole module
    would flush the cache on any unrelated config edit, so only the value goes in.
    """
    return compute_cache_version(
        f"{model_name or ''}|compose|max_output_tokens={max_output_tokens}",
        prompt_modules=_COMPOSE_MODULES,
        prompt_data=_prompt_data(FLOW_TEXTS["compose"], "compose"),
    )


@dataclass(frozen=True)
class _SideFlow:
    """What shapes one side flow's answer: its code and its own prompt text."""

    modules: tuple[str, ...]
    agents: tuple[str, ...]
    messages: tuple[str, ...]
    blocks: tuple[str, ...] = ()


# The flows that start after or beside a journey (ADR #54). Guards that run after the model are absent for the same reason
# as in _COMPOSE_MODULES: they run again on every hit. A schema module can serve
# two flows, so an edit to ``models.itinerary`` or ``models.book`` empties both.
SIDE_FLOWS = {
    "expand": _SideFlow(
        modules=("agents.expansion_agent", "models.itinerary"),
        agents=("expansion_researcher", "expansion_formatter"),
        messages=("expansion", "expansion_no_existing_places"),
        blocks=("no_tools",),
    ),
    "local_atmosphere": _SideFlow(
        modules=(
            "agents.local_atmosphere_agent",
            "agents.book_context_agent",
            "models.itinerary",
            "models.book",
        ),
        agents=(
            "book_context_researcher",
            "book_context_formatter",
            "local_atmosphere_researcher",
            "local_atmosphere_formatter",
        ),
        messages=("local_atmosphere",),
        blocks=(
            "book_context_ref_with_author",
            "book_context_ref",
            "book_context_search_hint",
            "book_identity",
            "same_title_rule",
            "no_tools",
        ),
    ),
    "recommend_books": _SideFlow(
        modules=("agents.book_recommendation_agent", "models.book"),
        agents=("book_recommendation_researcher", "book_recommendation_formatter"),
        messages=("book_recommendation",),
    ),
}


def _side_flow_prompt_data(flow: str) -> str:
    """The prompt texts ``flow`` sends, or ``_UNREADABLE`` (logged)."""
    spec = SIDE_FLOWS[flow]
    return _prompt_data(FlowTexts(spec.agents, spec.messages, spec.blocks), flow)


def compute_side_flow_cache_version(flow: str, model_name: str) -> str:
    """The cache namespace of one of :data:`SIDE_FLOWS`."""
    return compute_cache_version(
        f"{model_name or ''}|{flow}",
        prompt_modules=SIDE_FLOWS[flow].modules,
        prompt_data=_side_flow_prompt_data(flow),
    )

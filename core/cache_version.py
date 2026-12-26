"""Content fingerprint used to auto-invalidate the Discovery result cache.

The Discovery cache (``core.cache`` / ``core.disk_cache``) now persists across
process restarts and redeploys (SQLite on a docker volume). A persistent store
introduces a new hazard the old process-local dict never had: after a model or
prompt change, stale-but-still-live entries computed by the *previous* logic
would keep being served.

To make that impossible, every cache key is namespaced by a **version hash**
derived from the inputs that determine the recommendation output:

* the active model name,
* the source text of the code that builds the flow's requests and instructions, and
* the prompt texts that THIS flow sends (its agents, blocks and messages in
  ``agents/prompts/vN.json``), not the version number and not the other flows' texts
  (ai-private#187): a prompt version that leaves a flow's texts alone leaves its
  saved answers alone.

Any change to the model or those prompts changes the hash, so all prior entries
simply stop matching (they are ignored and eventually TTL-evicted) and fresh
results are computed under the new key. This is what lets us drop post-deploy
cache warmup entirely: a deploy that changes nothing recomputes nothing, and a
deploy that changes the model/prompts self-invalidates.

The fingerprint is best-effort: if a prompt module's source can't be read
(e.g. a frozen/stripped build), that input contributes an empty string rather
than raising, so cache versioning degrades to "keyed by model name only" and
never breaks discovery.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import uuid
from dataclasses import dataclass, replace

from common.logging import get_logger

logger = get_logger(__name__)

#: storyland-ai-private#34: what an unreadable module or prompt contributes to
#: the cache version. It used to be '', which left a code change in that module
#: out of the version, so a redeploy could keep serving entries built by the
#: old code. A per-process value makes every boot's version new instead: the
#: cache misses (costs a fresh run) rather than serving stale answers.
_UNREADABLE = f"<unreadable:{uuid.uuid4().hex}>"

# Modules whose text determines the discovered region set. A change to any of
# these must invalidate cached discovery results.
#
# ``models.discovery`` is in this list on purpose (MYS-460). The cached value IS
# a discovery payload, so the payload's SHAPE is an input to it: when we added
# ``place_key`` to RegionOption, every pre-existing entry became a region with no
# identity — and a persistent, cross-user cache would have gone on serving those
# keyless regions forever, hardest on the popular repeated titles the combined
# readaway is for. Hashing the schema module makes that self-invalidating instead
# of a thing someone has to remember. The prompt *texts* are data, not source, so
# inspect.getsource() can't see them: compute_cache_version() hashes the ones the
# flow sends (FLOW_TEXTS), so an in-place JSON edit flushes the cache like any
# other prompt change (MYS-462). ``module:function`` names one function: the rest of
# ``core.prompts`` and ``agents.prompts`` serves other flows, and the second holds
# CURRENT_PROMPT_VERSION and its long history (ai-private#187).
#
# ``models.place_key`` and ``core.regions`` are in this list for the same reason,
# one seam deeper (MYS-460 review round 7). The cached payload doesn't just have
# the *shape* ``place_key`` — every ``place_key`` value in it was MINTED by
# ``mint_checked_place_key()`` (``models/place_key.py``) and applied at the
# ``enrich_region_analysis`` seam (``core/regions.py``). That mint logic is an
# INPUT to the cached value, not just its schema, and it has been corrected six
# times in this PR alone (hostile incoming key, ISO membership, locality-vs-cities,
# the country pair, the full ISO name table, admin_area). Without these two
# modules in the fingerprint, the next correction to how a key is minted would be
# invisible on every cache hit — hardest on the popular, repeated titles the
# combined readaway exists for, which is the MYS-222 trap: a cache that turns a
# real fix into a permanent false green. (``core.regions`` also carries
# ``validate_region_selection``, which does not shape the cached payload — an
# edit to it flushes the cache spuriously. That is an unnecessary re-warm, not a
# wrong combine, so it is the safe side to be wrong on.)
#
# ``core.book_identity`` decides which fresh runs are allowed to reach the
# cache at all (a run that researched a different book than the one typed is
# stopped before the write). A stricter guard must not be bypassed by entries
# the looser one let in, so its source is an input too.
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
    # into each agent's instruction. A wiring change there (an agent that gains
    # or loses the block) changes what the model is told, so it flips the
    # namespace too. The orchestrator is left out: it also builds the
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
# message, so a discovery that found something else is another key anyway. The guards that run AFTER the model (core.extraction,
# core.guardrails) are deliberately absent: a cache hit stores the raw envelope
# and re-runs them on every replay, so a guard fix applies to hits at once.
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
# What PLACE_MENTIONS_ENABLED adds to the place flow (ai-private#86). It is a part of the
# key of its own, so the answers saved without it stay as they are.
FLOW_TEXTS["place_to_book_mentions"] = FlowTexts(
    agents=(), blocks=("place_to_book_mentions", "place_to_book_mentions_format")
)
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

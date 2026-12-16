"""Content fingerprint used to auto-invalidate the Discovery result cache.

The Discovery cache (``core.cache`` / ``core.disk_cache``) now persists across
process restarts and redeploys (SQLite on a docker volume). A persistent store
introduces a new hazard the old process-local dict never had: after a model or
prompt change, stale-but-still-live entries computed by the *previous* logic
would keep being served.

To make that impossible, every cache key is namespaced by a **version hash**
derived from the inputs that determine the recommendation output:

* the active model name,
* the source text of the prompt modules that build the discovery request and
  the agent instructions, and
* the content of the active agent-prompt JSON (``agents/prompts/vN.json``).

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
from dataclasses import dataclass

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
# of a thing someone has to remember. ``agents.prompts`` also carries
# CURRENT_PROMPT_VERSION, so a prompt-version bump changes this hash too. The
# vN.json *content* is data, not source, so inspect.getsource() can't see it —
# compute_cache_version() hashes it separately via prompt_content_hash() (MYS-462),
# so an in-place JSON edit flushes the cache like any other prompt change.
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
    "core.prompts",
    "agents.prompts",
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

# Extra inputs to a COMPOSED envelope (ADR #40), on top of _PROMPT_MODULES:
# the composer agent (instruction wiring, output_key, output ceiling), the
# response schema the model is constrained to, and the truncation detector that
# decides which outputs are complete enough to store. They are hashed only into
# the compose namespace, so a composer-only change re-pays composes but never
# the costlier discovers. The guards that run AFTER the model (core.extraction,
# core.guardrails) are deliberately absent: a cache hit stores the raw envelope
# and re-runs them on every replay, so a guard fix applies to hits at once.
_COMPOSE_MODULES = (
    "agents.trip_composer_agent",
    "models.itinerary",
    "agents.composer_truncation",
)


def _module_source(module_name: str) -> str:
    """Return a module's source text, or ``_UNREADABLE`` (logged) if it can't be read."""
    try:
        module = importlib.import_module(module_name)
        return inspect.getsource(module)
    except Exception as exc:  # noqa: BLE001 - versioning must not break boot; logged below
        logger.warning("cache_version_source_unreadable", module=module_name, error_type=type(exc).__name__)
        return _UNREADABLE


def _prompt_data_hash() -> str:
    """Hash of the active prompt JSON's content, or ``_UNREADABLE`` (logged) if it can't be read."""
    try:
        from agents.prompts import prompt_content_hash

        return prompt_content_hash()
    except Exception as exc:  # noqa: BLE001 - versioning must not break boot; logged below
        logger.warning("cache_version_prompt_unreadable", error_type=type(exc).__name__)
        return _UNREADABLE


def compute_cache_version(
    model_name: str, prompt_modules=_PROMPT_MODULES, prompt_data: str | None = None
) -> str:
    """A short, stable hash over the model name + prompt module sources + the
    active prompt JSON content.

    Deterministic for a given (model, prompt-source, prompt-data) triple and 12
    hex chars long so it stays readable in logs and keys. Changing the model
    name, editing any prompt module, or editing the active vN.json changes the
    result. ``prompt_data`` overrides the JSON content hash (tests).
    """
    parts = [model_name or ""]
    parts.extend(_module_source(name) for name in prompt_modules)
    parts.append(_prompt_data_hash() if prompt_data is None else prompt_data)
    digest = hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()
    return digest[:12]


def compute_compose_cache_version(model_name: str, max_output_tokens: int) -> str:
    """The compose cache namespace: everything that flips the Discovery
    namespace, plus the composer's own modules and its output ceiling.

    ``max_output_tokens`` lives in ``common.config``; hashing that whole module
    would flush the cache on any unrelated config edit, so only the value goes in.
    """
    return compute_cache_version(
        f"{model_name or ''}|compose|max_output_tokens={max_output_tokens}",
        prompt_modules=_PROMPT_MODULES + _COMPOSE_MODULES,
    )


@dataclass(frozen=True)
class _SideFlow:
    """What shapes one side flow's answer: its code and its own prompt text."""

    modules: tuple[str, ...]
    agents: tuple[str, ...]
    messages: tuple[str, ...]
    blocks: tuple[str, ...] = ()


# The flows that start after or beside a journey (ADR #54). Unlike the two
# namespaces above, these hash only their OWN prompt texts, not the whole
# version file: a prompt version that does not touch a flow leaves its saved
# answers alone. Guards that run after the model are absent for the same reason
# as in _COMPOSE_MODULES: they run again on every hit. A schema module can serve
# two flows, so an edit to ``models.itinerary`` or ``models.book`` empties both.
SIDE_FLOWS = {
    "expand": _SideFlow(
        modules=("agents.expansion_agent", "models.itinerary"),
        agents=("expansion_researcher", "expansion_formatter"),
        messages=("expansion", "expansion_no_existing_places"),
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
    try:
        from agents.prompts import load_prompts, prompt_block, prompt_message

        prompts = load_prompts()
        texts = [getattr(prompts, name) for name in spec.agents]
        texts += [prompt_message(name) for name in spec.messages]
        texts += [prompt_block(name) for name in spec.blocks]
        return "\x00".join(texts)
    except Exception as exc:  # noqa: BLE001 - versioning must not break boot; logged below
        logger.warning("cache_version_prompt_unreadable", flow=flow, error_type=type(exc).__name__)
        return _UNREADABLE


def compute_side_flow_cache_version(flow: str, model_name: str) -> str:
    """The cache namespace of one of :data:`SIDE_FLOWS`."""
    return compute_cache_version(
        f"{model_name or ''}|{flow}",
        prompt_modules=SIDE_FLOWS[flow].modules,
        prompt_data=_side_flow_prompt_data(flow),
    )

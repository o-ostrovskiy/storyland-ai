"""
WorkflowExecutor: transport-agnostic workflow orchestration.

This is the primary interface for the StoryLand AI agentic layer.
It encapsulates all business logic for running the three-phase workflow
and yields domain events that any consumer can process.

Usage (Python SDK — direct import from backend):
    from core import WorkflowExecutor, ExecutorConfig
    from core.events import MetadataReady, RegionsReady, ItineraryReady

    config = ExecutorConfig(model_name="gemini-3.1-flash-lite", google_api_key="...")
    executor = WorkflowExecutor(config)

    async for event in executor.discover(book_title="1984"):
        match event:
            case MetadataReady(metadata=m): handle_metadata(m)
            case RegionsReady(regions=r):   show_regions(r)
            case WorkflowError(message=m):  handle_error(m)

Usage (HTTP adapter):
    The API layer wraps the same executor and maps DomainEvent -> SSE events.

Structure note: the ADK-facing scaffolding (event pump, timeout/exception
boundary, token-usage close-out) lives in core/run_harness.py; each flow
keeps only its business logic (guards, caching, merging, grounding filters)
plus a GuardSpec describing its error-cleanup policy.

Each flow is a class in its own module under core/flows/ (discovery,
composition, local_atmosphere, expansion, book_recommendations), and
WorkflowExecutor inherits all five. This module keeps what they share: the
constructor, the model and runner builders, the journey-text check, the side-flow
cache helpers, the suggestion helpers and the session locks.
"""

import asyncio
import copy
import hashlib
import json
import uuid
from collections import OrderedDict
from typing import Optional

from core.retry import build_retry_options
from google.adk.events import Event
from google.adk.events.event_actions import EventActions
from google.adk.models.google_llm import Gemini
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.plugins.logging_plugin import LoggingPlugin

from common.config import COMPOSER_MAX_OUTPUT_TOKENS
from models.work import DEFAULT_WORK_KIND
from plugins.langfuse_plugin import LangfusePlugin
from services.research_store import build_research_store
from services.session_service import create_session_service

from .cache import (
    build_compose_cache,
    build_discovery_cache,
    build_side_flow_cache,
)
from .cache_version import (
    SIDE_FLOWS,
    compute_cache_version,
    compute_compose_cache_version,
    compute_side_flow_cache_version,
)
from .run_harness import RunCapture
from .session_state import SessionStateKeys
from .shared_runs import SharedRuns
from .types import ExecutorConfig

from .flows.shared import (
    APP_NAME,
    NO_REGIONS_MESSAGE,
    _map_phase_exception,
    _metadata_payload,
    _work_kind,
    logger,
)
from .flows.discovery import (
    DISCOVERY_AGENT_STEPS,
    DISCOVERY_RESEARCHER_AUTHORS,
    PLACE_RESEARCHERS,
    RESEARCHER_PAYLOAD_KEYS,
    DiscoveryFlow,
    _key_part,
    _screen_places_unverified,
)
from .flows.composition import (
    SCREEN_JOURNEY_EMPTY,
    CompositionFlow,
    _ComposerOutcome,
    screen_journey_empty_message,
)
from .flows.local_atmosphere import (
    LOCAL_ATMOSPHERE_AGENT_STEPS,
    LocalAtmosphereFlow,
)
from .flows.expansion import (
    EXPANSION_AGENT_STEPS,
    HARD_EXPANSION_CAP,
    SOFT_CHIP_CAP,
    ExpansionFlow,
    _ExpansionMerge,
)
from .flows.book_recommendations import (
    BOOK_RECOMMENDATION_AGENT_STEPS,
    BOOK_RECOMMENDATION_HARD_CAP,
    BookRecommendationFlow,
)
# Re-exported for the tests and tools that import it from here.
from .extraction import _matches_city_as_standalone_word

# Names that moved to core/flows/ stay importable from here.
__all__ = [
    "APP_NAME",
    "BOOK_RECOMMENDATION_AGENT_STEPS",
    "BOOK_RECOMMENDATION_HARD_CAP",
    "DISCOVERY_AGENT_STEPS",
    "DISCOVERY_RESEARCHER_AUTHORS",
    "EXPANSION_AGENT_STEPS",
    "HARD_EXPANSION_CAP",
    "LOCAL_ATMOSPHERE_AGENT_STEPS",
    "NO_REGIONS_MESSAGE",
    "PLACE_RESEARCHERS",
    "RESEARCHER_PAYLOAD_KEYS",
    "SCREEN_JOURNEY_EMPTY",
    "SOFT_CHIP_CAP",
    "WorkflowExecutor",
    "_ComposerOutcome",
    "_ExpansionMerge",
    "_SESSION_LOCK_REGISTRY_CAP",
    "_discovery_model_key",
    "_key_part",
    "_map_phase_exception",
    "_matches_city_as_standalone_word",
    "_metadata_payload",
    "_screen_places_unverified",
    "_work_kind",
    "logger",
    "screen_journey_empty_message",
]


def _discovery_model_key(
    model_name: str,
    research_override: Optional[str],
    research_thinking_level: Optional[str] = None,
) -> str:
    """The model part of the Discovery/compose cache namespace.

    Exactly ``model_name`` when neither research setting is set, so the default
    cache keys (and the entries already on the prod disk) stay valid.
    """
    key = model_name
    if research_override:
        key += f"|research={research_override}"
    if research_thinking_level:
        key += f"|research_thinking={research_thinking_level}"
    return key


# Cap on WorkflowExecutor._session_locks (MYS-401). It only bounds a leak and
# is far above real concurrent-job volume. Eviction policy:
# _evict_stale_session_locks.
_SESSION_LOCK_REGISTRY_CAP = 10_000


class WorkflowExecutor(
    DiscoveryFlow,
    CompositionFlow,
    LocalAtmosphereFlow,
    ExpansionFlow,
    BookRecommendationFlow,
):
    """Orchestrates the 3-phase literary itinerary workflow.

    Yields DomainEvent instances. Has no knowledge of HTTP, SSE, or any
    transport layer. Designed to be consumed by:
    - A Python backend (direct import)
    - An HTTP adapter (maps events to SSE)
    - CLI or Streamlit (maps events to console/UI)
    """

    def __init__(
        self,
        config: ExecutorConfig,
        session_service=None,
        model: Optional[Gemini] = None,
    ):
        self._config = config
        # QA 186: the model call for the journey-text rewrite; tests inject one.
        self._journey_text_generate = None
        self._session_service = session_service or create_session_service(
            connection_string=config.database_url,
            use_database=config.use_database,
        )
        self._model = model or self._create_model()
        # The place-search researchers may run on a stronger model
        # (ai-private#110). No override means the same shared instance.
        research_override = config.research_model_override
        self._research_model = (
            self._create_model(research_override)
            if research_override
            else self._model
        )
        # The Discovery cache replays validated results verbatim. When
        # cache_enabled is False, both the lookup and the store are skipped.
        self._cache_enabled = config.cache_enabled
        # Backend chosen by config.cache_backend: disk in prod (survives a
        # redeploy), memory for tests and library use.
        self._discovery_cache = build_discovery_cache(config)
        # The version namespace goes into every cache key, so a model or prompt
        # change invalidates all earlier entries. The research model shapes the
        # discovered places, so it is part of the key: a run with an override
        # is never served an answer built without it, or the reverse.
        self._research_thinking_level = config.discovery_research_thinking_level
        research_key = _discovery_model_key(
            config.model_name, research_override, self._research_thinking_level
        )
        self._cache_version = compute_cache_version(research_key)
        # Compose cache (ADR #54): a journey through one region of a discovered
        # book. Same backend, TTL and budget as the Discovery cache, with its
        # own store and namespace (the Discovery inputs plus the composer's
        # modules), so a prompt change flips both.
        self._compose_cache = build_compose_cache(config)
        self._compose_cache_version = compute_compose_cache_version(
            research_key, COMPOSER_MAX_OUTPUT_TOKENS
        )
        # Expand, local atmosphere and book recommendations (ADR #54): one
        # store, and a namespace per flow, so a prompt change empties one flow.
        self._side_flow_cache = build_side_flow_cache(config)
        self._side_flow_versions = {
            flow: compute_side_flow_cache_version(flow, config.model_name)
            for flow in SIDE_FLOWS
        }
        # Researchers' saved findings and places (ADR #52); None when off. Its
        # keys follow the research, not the namespaces above.
        self._research_store = build_research_store(config)
        # Discoveries in progress, so requests for one book share one run
        # (ADR #53). In-process for the same reason as the locks below.
        self._shared_runs = SharedRuns()
        # Per-session locks that serialize the check-then-set guards in
        # expand() and recommend_books() (MYS-401). Without them, two
        # overlapping requests for one job_id can both read "in progress" as
        # False, then both call Gemini and race to persist the merge. An
        # in-process asyncio.Lock is enough because the service runs a single
        # uvicorn worker; more than one process would need a durable
        # compare-and-set. An OrderedDict, so _get_session_lock can bound the
        # registry (eviction policy in its docstring).
        self._session_locks: "OrderedDict[str, asyncio.Lock]" = OrderedDict()

    @property
    def session_service(self):
        """Expose session service for status queries."""
        return self._session_service

    @property
    def config(self):
        """Expose config for health checks."""
        return self._config

    @property
    def model(self):
        """Expose the shared LLM model (e.g. for the place→book resolver)."""
        return self._model

    @property
    def research_store(self):
        """Saved research findings and places (ADR #52); None when off."""
        return self._research_store

    @property
    def research_model(self):
        """The model the city and landmark researchers run on (ai-private#110)."""
        return self._research_model

    def _create_model(self, model_name: Optional[str] = None) -> Gemini:
        retry_config = build_retry_options(
            attempts=self._config.retry_attempts,
            exp_base=self._config.retry_exp_base,
            initial_delay=1,
            max_delay=self._config.retry_max_delay,
        )
        # The key must go through client_kwargs, which Gemini passes to
        # genai.Client. ADK 2.x has no api_key field: pydantic silently drops
        # an api_key= kwarg and auth falls back to the environment.
        return Gemini(
            model=model_name or self._config.model_name,
            client_kwargs={"api_key": self._config.google_api_key},
            retry_options=retry_config,
        )

    def _create_langfuse_plugin(
        self, work_kind: str = DEFAULT_WORK_KIND
    ) -> LangfusePlugin:
        """Fresh plugin per workflow run to isolate token tracking.

        ``work_kind`` tags the trace (ai-private#67); runs that aren't a
        journey's discovery or composition keep the book default.
        """
        return LangfusePlugin(
            secret_key=self._config.langfuse_secret_key,
            public_key=self._config.langfuse_public_key,
            host=self._config.langfuse_host,
            work_kind=work_kind,
        )

    def _build_runner(self, workflow, langfuse_plugin=None) -> Runner:
        """Build a Runner for one workflow run.

        References the module-level ``Runner`` name so tests can keep
        monkeypatching ``core.executor.Runner`` as the single fake seam.
        """
        plugins = [LoggingPlugin()]
        if langfuse_plugin is not None:
            # Inject the trace-name identity: under Runner(node=...) ADK builds
            # InvocationContext with agent=None, so the plugin cannot recover
            # the root name from the context (see LangfusePlugin.root_name).
            langfuse_plugin.root_name = getattr(workflow, "name", None)
            plugins.append(langfuse_plugin)
        return Runner(
            app=App(name=APP_NAME, root_agent=workflow, plugins=plugins),
            session_service=self._session_service,
        )

    async def _clean_journey_text(
        self, itinerary: dict, title: str, author: str, kind: object, job_id: str, near_me: bool = False
    ) -> dict:
        """Enforce the plain-words rules of core/journey_rewrite.py (QA 186).
        If the text breaks a rule, one text-only rewrite runs, with the same
        stops. A failed rewrite keeps the composed journey: a reader never
        loses a journey to this check."""
        if not self._config.journey_text_check or not itinerary.get("cities"):
            return itinerary
        from .journey_rewrite import gemini_generate, rewrite_journey_text, text_problem

        problem = text_problem(itinerary, "", title or "")
        if problem is None:
            return itinerary
        logger.info("compose_text_rewrite", job_id=job_id[:8], problem=problem[:160])
        generate = self._journey_text_generate or gemini_generate(
            self._config.google_api_key, self._config.model_name
        )
        try:
            result = await rewrite_journey_text(
                itinerary, title=title or "", creator=author or "",
                kind=kind if isinstance(kind, str) else "book", generate=generate,
                travel_note=None,  # a composition has no travel note of its own
                near_me=near_me,
            )
        except Exception as exc:  # noqa: BLE001 - never fail a journey here
            logger.warning("compose_text_rewrite_failed", job_id=job_id[:8], error=str(exc)[:200])
            return itinerary
        logger.info("compose_text_rewritten", job_id=job_id[:8])
        return result["itinerary"]

    def _side_flow_key(self, flow: str, *inputs: str) -> Optional[str]:
        """The cache key of one side flow's answer (ADR #54), None when caching is off.

        ``inputs`` are everything the request adds to that flow's prompts, with
        title and author in key form. They are hashed, so a reader's location
        never sits in the cache file as a readable key.
        """
        if not self._cache_enabled:
            return None
        digest = hashlib.sha256(
            json.dumps(inputs, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:32]
        return f"dv:{self._side_flow_versions[flow]}:{flow}:v1:{digest}"

    async def _write_state(self, job_id: str, user_id: str, delta: dict):
        """Append ``delta`` to the job's state and return the fresh session."""
        where = {"app_name": APP_NAME, "user_id": user_id, "session_id": job_id}
        session = await self._session_service.get_session(**where)
        await self._session_service.append_event(
            session,
            Event(
                invocation_id="system",
                author="system",
                actions=EventActions(state_delta=delta),
            ),
        )
        return await self._session_service.get_session(**where)

    async def _read_side_flow_answer(
        self, flow: str, key: Optional[str], job_id: str
    ) -> Optional[dict]:
        """A saved answer, or None. A read error is a miss, never a failure.

        ``{"state": {...}, "researcher_text": str}``: what the flow's agents
        left in session state, before any guard ran. The caller writes
        ``state`` into its own session and runs the same guards as a fresh run.
        """
        if key is None:
            return None
        try:
            saved = await self._side_flow_cache.get(key)
        except Exception as exc:  # noqa: BLE001 - the cache must never break a flow
            logger.warning(f"{flow}_cache_unreadable", job_id=job_id[:8], error=str(exc))
            return None
        if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
            return None
        return copy.deepcopy(saved)

    async def _drop_replayed_answer(
        self, flow: str, saved: dict, job_id: str, user_id: str
    ) -> None:
        """A saved answer that today's guards leave empty: clear it from the
        session, so the fresh run that follows cannot be read as that answer."""
        logger.warning(f"{flow}_cache_hit_unusable", job_id=job_id[:8])
        await self._write_state(job_id, user_id, dict.fromkeys(saved["state"]))

    async def _store_side_flow_answer(
        self,
        flow: str,
        key: Optional[str],
        job_id: str,
        capture: RunCapture,
        researcher: str,
        state: dict,
    ) -> None:
        """Save a fresh run's answer, as its agents wrote it.

        The caller has checked that the reader got something. An answer whose
        ``researcher`` never searched is not saved either: it is model memory,
        and the next reader deserves a search. A write error is logged, never
        raised.
        """
        if key is None:
            return
        if not capture.searched(researcher):
            logger.info(f"{flow}_cache_not_stored", job_id=job_id[:8], reason="not_searched")
            return
        try:
            await self._side_flow_cache.set(
                key, {"state": state, "researcher_text": capture.text_for(researcher)}
            )
            logger.info(f"{flow}_cache_store", job_id=job_id[:8])
        except Exception as exc:  # noqa: BLE001 - the cache must never break a flow
            logger.warning(f"{flow}_cache_write_failed", job_id=job_id[:8], error=str(exc))

    def _stamp_suggestion_ids(self, suggestions: list) -> list:
        """Overwrite chip ids with fresh server-issued uuid4s."""
        stamped = []
        for chip in suggestions:
            chip = dict(chip)
            chip["id"] = str(uuid.uuid4())
            stamped.append(chip)
        return stamped

    def _build_book_recommendation_chip(self) -> dict:
        """Build the deterministic 'Find books like this' chip.

        The chip is kept separate from `last_suggestions` so the expand
        endpoint never accepts its id and the FE can route on it directly.
        """
        return {
            "id": str(uuid.uuid4()),
            "label": "Find books like this",
            "action_prompt": "",
        }

    # Mirrors the max_length of ExpandRequest.action_prompt in api/models.py
    # (MYS-494).
    _MAX_ACTION_PROMPT_CHARS = 500

    @classmethod
    def _clamp_action_prompt(cls, chip: dict) -> dict:
        """Truncate an overlong composer-generated action_prompt at persist
        time (MYS-494).

        The bound is here and not on SuggestionChip.action_prompt: a
        max_length in the structured-output schema would turn an overlong
        composer output into a compose failure, and a Pydantic validator
        would never run, because ADK writes the raw dict into session state.
        Clamp, don't reject: dropping the chip would cost the reader for our
        composer's fault.
        """
        prompt = chip.get("action_prompt", "")
        if isinstance(prompt, str) and len(prompt) > cls._MAX_ACTION_PROMPT_CHARS:
            logger.warning(
                "suggestion_chip_action_prompt_overlong",
                original_length=len(prompt),
                clamped_to=cls._MAX_ACTION_PROMPT_CHARS,
            )
            chip = dict(chip)
            chip["action_prompt"] = prompt[: cls._MAX_ACTION_PROMPT_CHARS]
        return chip

    async def _persist_suggestions(
        self,
        job_id: str,
        user_id: str,
        suggestions: list,
        itinerary_data: dict | None = None,
        book_recommendation_chip: dict | None = None,
    ) -> list:
        """Persist suggestion chips (and optionally the resolved itinerary) to session state.

        Returns the clamped list that was written to session state (MYS-494).
        Callers must emit this returned list, not the one they passed in: a
        later expand() resolves against the stored copy. When the session is
        missing or the write fails, the original suggestions are returned
        unclamped.
        """
        clamped = suggestions
        try:
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            if session is not None:
                clamped = [
                    self._clamp_action_prompt(chip) for chip in suggestions
                ]
                delta: dict = {SessionStateKeys.LAST_SUGGESTIONS: clamped}
                if itinerary_data is not None:
                    delta[SessionStateKeys.FINAL_ITINERARY] = itinerary_data
                if book_recommendation_chip is not None:
                    delta[SessionStateKeys.BOOK_RECOMMENDATION_CHIP] = book_recommendation_chip
                    delta[SessionStateKeys.BOOK_RECOMMENDATION_CHIP_ID] = book_recommendation_chip["id"]
                event = Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(state_delta=delta),
                )
                await self._session_service.append_event(session, event)
        except Exception:
            logger.warning("persist_suggestions_error", job_id=job_id)
        return clamped

    def _get_session_lock(self, job_id: str) -> asyncio.Lock:
        """Per-job_id lock guarding the concurrency check-then-set in
        expand()/recommend_books() (MYS-401). The comment on the registry in
        __init__ says why an in-process lock is enough.

        Invariant: the lock this method returns is never evicted on this
        call. Eviction therefore runs before the new entry is created; do
        not reorder the two.
        """
        lock = self._session_locks.get(job_id)
        if lock is not None:
            self._session_locks.move_to_end(job_id)
            return lock
        self._evict_stale_session_locks()
        lock = asyncio.Lock()
        self._session_locks[job_id] = lock
        return lock

    def _evict_stale_session_locks(self) -> None:
        """Make room in the per-job_id lock registry (MYS-401).

        Called only from _get_session_lock, before it inserts a new entry,
        so it can never evict the lock that method is about to return.

        Evicts least-recently-used entries until the registry is under the
        cap, but only entries that are neither held nor waited on. Evicting
        one of those would give the next caller a different ``Lock`` and
        defeat the per-job_id serialization. ``asyncio.Lock`` has no public
        way to ask whether anyone waits, hence the ``_waiters`` check. If
        every entry is held or waited on, nothing is evicted and the
        registry may pass the cap: the cap bounds a leak, it is not a hard
        limit.
        """
        if len(self._session_locks) < _SESSION_LOCK_REGISTRY_CAP:
            return
        for job_id, lock in list(self._session_locks.items()):
            if len(self._session_locks) < _SESSION_LOCK_REGISTRY_CAP:
                break
            if lock.locked() or getattr(lock, "_waiters", None):
                continue
            del self._session_locks[job_id]

    async def _mark_session_failed(self, job_id: str, user_id: str) -> None:
        """Persist a failure marker to session state so /status returns FAILED."""
        try:
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            if session is not None:
                event = Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(state_delta={SessionStateKeys.JOB_FAILED: True}),
                )
                await self._session_service.append_event(session, event)
        except Exception:
            logger.warning("mark_session_failed_error", job_id=job_id)

    async def close(self) -> None:
        """Cleanup resources."""
        for cache in (
            self._discovery_cache,
            self._compose_cache,
            self._side_flow_cache,
            self._research_store,
        ):
            close = getattr(cache, "close", None)
            if callable(close):
                close()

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
boundary, token-usage close-out) lives in core/run_harness.py; each flow here
keeps only its business logic (guards, caching, merging, grounding filters)
plus a GuardSpec describing its error-cleanup policy.
"""

import asyncio
import copy
import hashlib
import json
import re
import uuid
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import dataclass
from typing import AsyncGenerator, List, Optional

from google.genai import types

from common.request_source import RequestSource
from core.retry import build_retry_options
from google.adk.errors import StaleSessionError
from google.adk.events import Event
from google.adk.events.event_actions import EventActions
from google.adk.models.google_llm import Gemini
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.plugins.logging_plugin import LoggingPlugin

from agents.saved_research import ResearchRun
from agents.work_prompts import screen_prompt_hash
from agents.book_recommendation_agent import clean_book_recommendations
from agents.book_ties import drop_untied_books
from agents.composer_truncation import COMPOSER_ATTEMPTS, find_composer_truncation
from agents.prompts import preferences_block
from agents.orchestrator import (
    create_book_recommendation_workflow,
    create_book_to_place_discovery_workflow,
    create_book_to_place_composition_workflow,
    create_expansion_workflow,
    create_local_atmosphere_workflow,
)
from google.adk.tools import google_search
from common.author_key import author_key
from common.place_text import place_for_prompt
from common.config import COMPOSER_MAX_OUTPUT_TOKENS
from common.logging import get_logger
from common.title_key import title_key
from models.book import BookMetadata
from models.work import DEFAULT_WORK_KIND, WorkRef
from plugins.langfuse_plugin import LangfusePlugin
from services.research_store import build_research_store, work_id
from services.session_service import create_session_service

from .book_identity import (
    NOT_FOUND_MESSAGE,
    check_book_identity,
    mismatch_message,
)
from .discovery_errors import classify_discovery_failure
from .events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    JobStarted,
    MetadataReady,
    RegionsReady,
    NotCached,
    ItineraryReady,
    ExpansionReady,
    BookRecommendationsReady,
    WorkflowError,
    WorkflowComplete,
)
from .extraction import (
    audit_discovery_grounding,
    discovery_payloads,
    extract_itinerary_from_response,
    extract_expansion_from_state,
    refile_expansion_places,
    drop_off_trip_expansion_places,
    drop_places_in_other_countries,
    job_known_cities,
    extract_book_recommendations_from_state,
    filter_grounded_recommendations,
    validate_composer_envelope,
    validate_trip_itinerary,
    _city_names,
    _drop_suggestions_naming_removed_cities,
    _matches_city_as_standalone_word,
)
from .prompts import (
    build_discovery_prompt,
    build_composition_prompt,
    build_local_atmosphere_prompt,
    build_expansion_prompt,
    build_book_recommendation_prompt,
    NO_EXISTING_PLACES,
)
from .cache import (
    TTLCache,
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
from .guardrails.filming_places import name_filming_only_cities
from .guardrails.cities_without_places import keep_regions_with_researched_places, passing_line
from .guardrails.own_places import keep_regions_with_places
from .guardrails.region_cities import keep_discovered_cities
from .guardrails.region_names import correct_region_names, name_film_regions_after_towns
from .guardrails.screen_claims import SCREEN_WORK_KINDS
from .guardrails.screen_regions import keep_evidenced_screen_regions
from .research_places import build_places
from .route_backfill import with_gateway_towns
from .regions import (
    enrich_region_analysis,
    get_valid_region_ids,
    validate_region_selection,
)
from .run_harness import (
    GuardSpec,
    RunCapture,
    collect_token_usage,
    error_events,
    pump_events,
    run_guarded,
)
from .session_state import SessionStateAccessor, SessionStateKeys
from .shared_runs import Seat, SharedRuns
from .source_links import attach_source_links, keep_sourced_linked_stops
from .types import ExecutorConfig

logger = get_logger("storyland.core.executor")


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


def _map_phase_exception(
    flow_name: str,
    phase: Optional[Phase],
    e: Exception,
    *,
    taste_context: Optional[dict] = None,
) -> WorkflowError:
    """Classify a phase's terminal exception into a client-safe WorkflowError.

    Every ``GuardSpec.map_exception`` in this module uses it, so a child-task
    failure (an ``ExceptionGroup`` with an opaque ``str()``) becomes the same
    typed error on all five flows. ``message`` is never a raw exception
    string; the real exception is only logged (MYS-400).
    """
    compose_error = classify_discovery_failure(e, taste_context=taste_context)
    logger.error(
        f"{flow_name}_error",
        error=str(e),
        error_type=type(e).__name__,
        compose_error_kind=compose_error.kind,
    )
    return WorkflowError(
        message=compose_error.message,
        error_type="DiscoveryComposeError",
        phase=phase,
        reason=compose_error.kind,
        offending_title=compose_error.offending_title,
    )

# Agent name -> human-readable progress descriptions
# The search-backed half of the discovery chain. Their text is captured on
# every fresh run and audited against the formatters' payloads — see
# WorkflowExecutor._audit_discovery_grounding.
DISCOVERY_RESEARCHER_AUTHORS: tuple[str, ...] = (
    "book_context_researcher",
    "city_researcher",
    "landmark_researcher",
    "author_researcher",
)

# Researcher -> the session-state payload its findings become (MYS-816). When
# a researcher returns no search receipts, everything it produced is model
# memory rather than research, so its payload is struck from the grounding
# haystack — see SessionStateAccessor.grounding_research_text.
RESEARCHER_PAYLOAD_KEYS: dict[str, str] = {
    "book_context_researcher": SessionStateKeys.BOOK_CONTEXT,
    "city_researcher": SessionStateKeys.CITY_DISCOVERY,
    "landmark_researcher": SessionStateKeys.LANDMARK_DISCOVERY,
    "author_researcher": SessionStateKeys.AUTHOR_SITES,
}

# The researchers whose places a journey is built from. When one of them ended in
# an error, the discovery is served but not kept (ai-private#157).
PLACE_RESEARCHERS = frozenset({"city_researcher", "landmark_researcher"})

DISCOVERY_AGENT_STEPS: dict[str, str] = {
    "book_context_researcher": "Researching book setting and themes",
    "book_context_formatter": "Formatting book context",
    "city_researcher": "Finding cities related to the book",
    "city_formatter": "Formatting city results",
    "landmark_researcher": "Discovering landmarks and key locations",
    "landmark_formatter": "Formatting landmark results",
    "author_researcher": "Locating author-related sites",
    "author_formatter": "Formatting author sites",
    "region_analyzer": "Analyzing geographic regions",
}

# Agent name -> human-readable progress descriptions for the local-atmosphere flow
LOCAL_ATMOSPHERE_AGENT_STEPS: dict[str, str] = {
    "book_context_researcher": "Researching book mood and themes",
    "book_context_formatter": "Capturing book atmosphere",
    "local_atmosphere_researcher": "Finding atmospheric places near you",
    "local_atmosphere_formatter": "Composing your local outing",
}

EXPANSION_AGENT_STEPS: dict[str, str] = {
    "expansion_researcher": "Searching for new places",
    "expansion_formatter": "Curating your additions",
}

SOFT_CHIP_CAP = 6
HARD_EXPANSION_CAP = 20
BOOK_RECOMMENDATION_HARD_CAP = 5

# Cap on WorkflowExecutor._session_locks (MYS-401). It only bounds a leak and
# is far above real concurrent-job volume. Eviction policy:
# _evict_stale_session_locks.
_SESSION_LOCK_REGISTRY_CAP = 10_000

BOOK_RECOMMENDATION_AGENT_STEPS: dict[str, str] = {
    "book_recommendation_researcher": "Searching for book recommendations",
    "book_recommendation_formatter": "Curating your book picks",
}


@dataclass
class _ComposerOutcome:
    """The last item _run_composer yields: never a stream event."""

    langfuse_plugin: object
    result: Optional[tuple]


@dataclass(frozen=True)
class _ExpansionMerge:
    """An expansion after its guards, and the journey with its places in it."""

    expansion: dict
    parent_city: str
    # What the reader is shown. Places re-filed under another city are not here.
    places: list
    # None when the merged journey is not valid (MYS-401).
    itinerary: Optional[dict]


def _work_kind(work: Optional[WorkRef]) -> str:
    """The journey's work kind; no ``work`` means a book (ADR #31)."""
    return work.kind if work is not None else DEFAULT_WORK_KIND


def _metadata_payload(
    book_title: str, author: str, work: Optional[WorkRef] = None
) -> dict:
    """The ``MetadataReady`` payload for a pre-confirmed work.

    A book's payload is exactly ``BookMetadata.model_dump()``, as before
    ADR #31, so its SSE metadata event stays byte-identical. A film or series
    adds ``kind`` and ``creator`` next to the kept book fields.
    """
    payload = BookMetadata(
        book_title=book_title, author=author, book_found=True
    ).model_dump()
    if _work_kind(work) != DEFAULT_WORK_KIND:
        payload["kind"] = work.kind
        payload["creator"] = work.creator
    return payload

APP_NAME = "storyland"

# The reader-facing words of the NoRegions outcome: discovery mapped no place.
# The site shows its empty state.
NO_REGIONS_MESSAGE = (
    "We couldn't map locations for this book. "
    "Try another title or check the spelling."
)

# A film or series compose that the screen checks left with no city
# (ai-private#106). Not NoRegions: discovery did find this region, the title
# is spelled right, and a retry of the same region would only repeat the
# result. The site gives this error type its own words (storyland-web); this
# message is the fallback.
SCREEN_JOURNEY_EMPTY = "ScreenJourneyEmpty"


def screen_journey_empty_message(work_kind: object) -> str:
    """Plain words for an empty film or series journey in one region."""
    noun = "series" if work_kind == "series" else "film"
    return (
        f"We couldn't find places here that we can tie to a scene or to the story of this {noun}. "
        "Try another place from it, or another title."
    )



def _screen_places_unverified(work_kind: object, unverified: object) -> bool:
    """A film or series discovery whose landmarks came without a search (ai-private#150)."""
    return (
        work_kind in SCREEN_WORK_KINDS
        and isinstance(unverified, list)
        and SessionStateKeys.LANDMARK_DISCOVERY in unverified
    )


def _key_part(value: str) -> str:
    """One `|`-separated cache-key field, escaped so it can't contain a bare `|`."""
    return value.replace("\\", "\\\\").replace("|", "\\|")

class WorkflowExecutor:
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

    @staticmethod
    def _unverified_discovery_keys(
        job_id: str, langfuse_plugin, present_keys: frozenset
    ) -> list:
        """Payload keys that no positive search receipt vouches for.

        The fail-closed input for MYS-816: researchers sometimes skip
        ``google_search`` and still emit places from model memory.

        The test is positive: a payload is verified only when its researcher
        left a search receipt. A payload that is present proves its researcher
        ran, so a present payload with no receipt is unverified, whether the
        researcher skipped the search or the receipt was lost. An agent that
        never ran has no payload and is not listed.

        The cost: if the receipt seam breaks (an ADK callback rename, or an
        agent renamed without ``RESEARCHER_PAYLOAD_KEYS`` following), every
        present payload becomes unverified and each itinerary's strong claims
        are demoted to ``vibe``. That is the chosen direction to fail in; the
        other is claiming ``literal`` for places nobody checked. The
        ``discovery_search_ledger_empty`` warning reports that state.

        Returns a sorted list, so the value in session state and in the cached
        bundle is stable across runs.
        """
        # Report a broken seam before any return below.
        if not langfuse_plugin.observed_any(RESEARCHER_PAYLOAD_KEYS):
            logger.warning(
                "discovery_search_ledger_empty",
                job_id=job_id[:8],
                total=len(RESEARCHER_PAYLOAD_KEYS),
                present=len(present_keys),
            )

        # Positive receipts only, over the payloads that exist.
        searched = langfuse_plugin.searched_agents(RESEARCHER_PAYLOAD_KEYS)
        unverified = sorted(
            name
            for name, key in RESEARCHER_PAYLOAD_KEYS.items()
            if key in present_keys and name not in searched
        )
        if not unverified:
            return []
        keys = sorted(RESEARCHER_PAYLOAD_KEYS[name] for name in unverified)
        logger.info(
            "discovery_unverified_payloads",
            job_id=job_id[:8],
            agents=",".join(unverified),
            kind=",".join(keys),
        )
        return keys

    def _audit_discovery_grounding(
        self,
        job_id: str,
        capture: RunCapture,
        run_state: SessionStateAccessor,
        unverified: Optional[list] = None,
    ) -> None:
        """Log how much of the discovery payload traces to the researchers.

        Observation only: it logs and never touches the payloads (why, in
        ``audit_discovery_grounding``).

        Text from a researcher listed in ``unverified`` is left out of the
        evidence, as in ``grounding_research_text``. Otherwise a researcher
        that searched would vouch for one that did not (MYS-816).

        Fresh runs only. A cache hit has no researcher text, so an audit there
        would log a no-evidence line for every cached title.
        """
        unverified_keys = set(unverified or ())
        researcher_text = "\n".join(
            capture.text_for(author)
            for author in DISCOVERY_RESEARCHER_AUTHORS
            if RESEARCHER_PAYLOAD_KEYS[author] not in unverified_keys
        )
        counts = audit_discovery_grounding(
            {
                "cities": run_state.city_discovery,
                "landmarks": run_state.landmark_discovery,
                "author_sites": run_state.author_sites,
            },
            researcher_text,
        )
        if counts is None:
            # No researcher text was captured, or discovery produced no
            # entries. The first may mean that the capture seam broke.
            logger.info(
                "discovery_grounding_no_capture",
                job_id=job_id[:8],
                captured_chars=len(researcher_text),
            )
            return
        for kind, (grounded, total) in counts.items():
            logger.info(
                "discovery_grounding_audit",
                job_id=job_id[:8],
                kind=kind,
                grounded=grounded,
                total=total,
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

    async def _emit_cached_discovery(
        self,
        job_id: str,
        user_id: str,
        book_title: str,
        author: str,
        cached: dict,
        work: Optional[WorkRef] = None,
    ) -> AsyncGenerator[DomainEvent, None]:
        """Replay a cached discovery result without invoking Gemini.

        The session already exists. ``cached`` is the grounding bundle:
        region_analysis, book_context, the three discovery payloads and the
        unverified-payload list. All of it is written into session state with
        ``append_event``, because compose() reads the grounding from state: a
        hit that replayed only the regions would compose from city names
        alone. The unverified list is replayed too, so an unsearched
        researcher's places cannot claim grounding on a hit (MYS-816).
        """
        # The region checks run on every replay too (ai-private#47), so a
        # region saved before a check existed does not stay in circulation.
        region_analysis, dropped = self._book_regions_with_places(
            await self._guard_regions(cached.get("region_analysis") or {}, cached, job_id, _work_kind(work)),
            cached, job_id, _work_kind(work),
        )
        if dropped and not region_analysis.get("regions"):
            await self._mark_session_failed(job_id, user_id)
            for ev in error_events(job_id, NO_REGIONS_MESSAGE, "NoRegions", phase=Phase.DISCOVERY):
                yield ev
            return
        # A cache hit must never replay a region with no place_key (MYS-460).
        # The version namespace already makes older entries unreachable; this
        # is a second, cheap check.
        region_analysis = enrich_region_analysis(region_analysis)

        yield MetadataReady(metadata=_metadata_payload(book_title, author, work))

        session = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id
        )
        state_delta = {
            SessionStateKeys.BOOK_METADATA: BookMetadata(
                book_title=book_title, author=author, book_found=True
            ).model_dump(),
            **self._replayed_discovery(cached, region_analysis),
        }
        cache_event = Event(
            invocation_id="system",
            author="system",
            actions=EventActions(state_delta=state_delta),
        )
        await self._session_service.append_event(session, cache_event)

        yield RegionsReady(
            job_id=job_id,
            regions=region_analysis.get("regions", []),
            analysis_note=region_analysis.get("analysis_note", ""),
            cached=True,
        )
        yield WorkflowComplete(job_id=job_id)

    @staticmethod
    def _replayed_discovery(cached: dict, region_analysis: dict) -> dict:
        """The session state of a cached discovery bundle."""
        state_delta = {SessionStateKeys.REGION_ANALYSIS: region_analysis}
        # The grounding payloads that compose() reads from state.
        for key, value in (
            (SessionStateKeys.BOOK_CONTEXT, cached.get("book_context")),
            (SessionStateKeys.CITY_DISCOVERY, cached.get("city_discovery")),
            (SessionStateKeys.LANDMARK_DISCOVERY, cached.get("landmark_discovery")),
            (SessionStateKeys.AUTHOR_SITES, cached.get("author_sites")),
        ):
            if value:
                state_delta[key] = value
        # Replayed by type, not truthiness: an empty list means "the pass ran
        # and cleared everyone" (see discovery_verification_ran), so it must
        # not be dropped.
        replayed_verdict = cached.get("unverified_discovery")
        if isinstance(replayed_verdict, list):
            state_delta[SessionStateKeys.UNVERIFIED_DISCOVERY] = replayed_verdict
        return state_delta

    @staticmethod
    def _book_regions_with_places(
        region_analysis: Optional[dict], bundle: dict, job_id: str, kind: str
    ) -> tuple[Optional[dict], int]:
        """``keep_regions_with_places`` (ai-private#119), then ``keep_regions_with_researched_places``
        (ai-private#163), on what the researchers searched for. Books only. A fault in a check lets
        the regions through."""
        if kind in SCREEN_WORK_KINDS:
            return region_analysis, 0
        unverified = bundle.get(SessionStateKeys.UNVERIFIED_DISCOVERY) or ()
        try:
            keys = RESEARCHER_PAYLOAD_KEYS.values()
            searched = [bundle.get(key) for key in keys if key not in unverified]
            remembered = [bundle.get(key) for key in keys if key in unverified]
            kept, dropped = keep_regions_with_places(region_analysis, searched, remembered)
            kept, more = keep_regions_with_researched_places(kept, searched, remembered)
            return kept, dropped + more
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.error("own_places_check_failed", job_id=job_id[:8], error=str(exc), error_type=type(exc).__name__)
            return region_analysis, 0

    async def _guard_regions(
        self, region_analysis: Optional[dict], bundle: dict, job_id: str, kind: str
    ) -> Optional[dict]:
        """The region options after their checks. ``bundle`` holds the discovery
        payloads under their session-state names (a cached bundle, or a job's
        state). Returns the same object when nothing changed. A fault in a check
        lets the regions through: it must never cost a reader the journey.

        In a worker thread: it reads the whole research, and on the event loop
        every other reader's stream and the health check would wait for it."""
        payloads = [bundle.get(key) for key in RESEARCHER_PAYLOAD_KEYS.values()]

        def check() -> Optional[dict]:
            checked = keep_discovered_cities(region_analysis, payloads)
            # After the cities: a name is checked against the towns that stay (ai-private#171).
            if self._config.region_name_check:
                checked = correct_region_names(checked, payloads)
            if kind in SCREEN_WORK_KINDS:
                # Its own overlay says which places are filmed and which are story.
                return name_film_regions_after_towns(checked) if self._config.region_name_check else checked
            # ai-private#85. Without a search, "only filmed there" is model memory.
            unverified = bundle.get(SessionStateKeys.UNVERIFIED_DISCOVERY) or ()
            return name_filming_only_cities(
                checked, [bundle.get(key) for key in RESEARCHER_PAYLOAD_KEYS.values() if key not in unverified]
            )

        try:
            return await asyncio.to_thread(check)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.error(
                "region_guard_failed", job_id=job_id[:8], error=str(exc), error_type=type(exc).__name__
            )
            return region_analysis

    def _versioned_key(self, base_key: str) -> str:
        """Namespace a logical cache key with the model/prompt version hash.

        Applied at the cache boundary, not inside ``_discovery_cache_key``, so
        the logical key stays the same. A model or prompt change flips the
        namespace, and all earlier entries stop matching.
        """
        return f"dv:{self._cache_version}:{base_key}"

    @staticmethod
    def _discovery_cache_key(
        book_title: str,
        author: str,
        preferences: Optional[dict],
        vibe: Optional[str] = None,
        taste_context: Optional[dict] = None,
        kind: str = DEFAULT_WORK_KIND,
    ) -> str:
        """Build a normalized, versioned cache key for a discovery request.

        The versioned prefix lets a logic change invalidate cleanly. A
        ``vibe`` is appended when present, so a request with a vibe never
        reuses a region set cached without it or with another one.
        """
        norm_title = title_key(book_title)
        norm_author = author_key(author)
        # Preferences count only when they reach a prompt. They are parked
        # (agents.prompts.preferences_block), so a pace sent by the MCP
        # plan_trip tool must not search the same book again (ADR #53). When
        # they come back, they split the key again by themselves.
        sent = preferences if preferences_block(preferences) else None
        pref_items = sorted((sent or {}).items(), key=lambda kv: str(kv[0]))
        pref_sig = hashlib.sha1(
            repr(pref_items).encode("utf-8")
        ).hexdigest()
        # v3 (MYS-816): the cached value is the full grounding bundle
        # (region_analysis, book_context, the three discovery payloads and
        # `unverified_discovery`). Bump this version when the bundle's shape
        # changes: compute_cache_version() does not hash this module.
        # `|` and the backslash are escaped in each part, so a title or author
        # containing `|` cannot collide with another pair ("A|B" by "C" vs
        # "A" by "B|C") (storyland-ai-private#12).
        key = f"discover:v3:{_key_part(norm_title)}|{_key_part(norm_author)}|{pref_sig}"
        norm_vibe = (vibe or "").strip().lower()
        if norm_vibe:
            key += f"|vibe={norm_vibe}"
        # The same for a taste_context: a fingerprint of its titles and moods,
        # and nothing added when it is absent.
        if taste_context:
            taste_sig = hashlib.sha1(
                repr(
                    (
                        tuple(taste_context.get("titles") or ()),
                        tuple(taste_context.get("moods") or ()),
                    )
                ).encode("utf-8")
            ).hexdigest()[:12]
            key += f"|taste={taste_sig}"
        # A film and a book with the same title must never share an entry
        # (ADR #31). The kind is added only when it is not a book, so a book's
        # key does not change; tests/unit/test_work_kind.py pins it.
        if kind != DEFAULT_WORK_KIND:
            key += f"|kind={kind}"
            # Films run the screen overlay, which the global fingerprint does
            # not hash, so an overlay edit re-keys screen entries here
            # (ai-private#67).
            key += f"|screen={screen_prompt_hash()}"
        return key

    async def discover(
        self,
        book_title: str,
        author: str,
        preferences: Optional[dict] = None,
        user_id: str = "default",
        vibe: Optional[str] = None,
        taste_context: Optional[dict] = None,
        work: Optional[WorkRef] = None,
        request_source: Optional[RequestSource] = None,
        cache_only: bool = False,
    ) -> AsyncGenerator[DomainEvent, None]:
        """Run phases 1-2: confirm book metadata + location discovery.

        Yields domain events as work progresses. The final meaningful event
        before WorkflowComplete is always either RegionsReady or WorkflowError.
        The one exception is a ``cache_only`` miss, which is a single NotCached.

        Args:
            book_title: Title of the book (pre-confirmed by caller)
            author: Author name (pre-confirmed by caller, required)
            preferences: Optional travel preferences dict
            user_id: User identifier for session isolation
            work: Optional work (book/film/series); absent means a book, and
                book_title/author already mirror it (ADR #31)
            request_source: Set for an MCP-started run; stored in session
                state so every trace on this job is tagged (services#266)
            cache_only: Answer from the cache or not at all (ADR #56). A miss
                creates no session and joins no run in progress.
        """
        job_id = str(uuid.uuid4())

        discovery_key = self._discovery_cache_key(
            book_title,
            author,
            preferences,
            vibe,
            taste_context,
            kind=_work_kind(work),
        )
        cache_key = self._versioned_key(discovery_key)
        # Read before the session exists, and replayed below from this same
        # read: an entry that expires in between must not start a run.
        kept = await self._read_discovery_cache(cache_key, job_id, work) if cache_only else None
        if cache_only and kept is None:
            logger.info("discovery_not_cached")
            yield NotCached()
            return

        initial_state = {
            SessionStateKeys.BOOK_TITLE: book_title,
            SessionStateKeys.AUTHOR: author,
            SessionStateKeys.WORK_KIND: _work_kind(work),
            # compose() keys its cache on this (ADR #40).
            SessionStateKeys.DISCOVERY_CACHE_KEY: discovery_key,
        }
        if preferences:
            initial_state[SessionStateKeys.USER_PREFERENCES] = preferences
        if request_source is not None:
            initial_state[SessionStateKeys.REQUEST_SOURCE] = request_source.to_state()

        try:
            await self._session_service.create_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=job_id,
                state=initial_state,
            )
        except Exception as e:
            logger.error(
                "session_create_failed", error=str(e), error_type=type(e).__name__
            )
            for ev in error_events(
                job_id, "Failed to initialize session", "SessionError"
            ):
                yield ev
            return

        yield JobStarted(job_id=job_id)

        if kept is not None:
            async for ev in self._emit_cached_discovery(
                job_id, user_id, book_title, author, cached=kept, work=work
            ):
                yield ev
            return

        # One run per book at a time (ADR #53). Joined BEFORE the cache is read:
        # a run caches its result before it closes, so whoever leads next
        # finds it there. Off with the cache, so an eval that repeats a book
        # still gets separate runs.
        seat = self._shared_runs.join(cache_key) if self._cache_enabled else None
        try:
            # aclosing: a reader who leaves must free the seat now, not when
            # the abandoned generator is garbage-collected.
            async with aclosing(
                self._discover_in_seat(
                    seat, cache_key, job_id, user_id, book_title, author, vibe, taste_context, work
                )
            ) as events:
                async for ev in events:
                    if seat is not None and isinstance(ev, WorkflowError):
                        # Let a waiting reader start before this one reads its error.
                        seat.leave()
                    yield ev
        finally:
            if seat is not None:
                seat.leave()

    async def _read_discovery_cache(
        self, cache_key: str, job_id: str, work: Optional[WorkRef], found_event: str = "discovery_cache_hit"
    ) -> Optional[dict]:
        """The cached bundle this request may be answered with, or None.
        ``found_event`` is the log name of a hit: only a discover counts as one.

        Only non-empty, validated region sets are cached, so a hit makes no
        Gemini call. An entry that can't be read is a miss: the cache must
        never fail a discover.
        """
        if not self._cache_enabled:
            return None
        try:
            cached = await self._discovery_cache.get(cache_key)
        except Exception as exc:  # noqa: BLE001 - a read error is a miss, as in the other caches
            logger.warning("discovery_cache_unreadable", job_id=job_id[:8], error=str(exc))
            return None
        analysis = cached.get("region_analysis") if isinstance(cached, dict) else None
        if not isinstance(analysis, dict) or not analysis.get("regions"):
            return None
        if _screen_places_unverified(_work_kind(work), cached.get("unverified_discovery")):
            logger.info("discovery_cache_skipped", job_id=job_id[:8], reason="screen_places_unverified")
            return None
        logger.info(found_event, job_id=job_id[:8])
        return cached

    async def _discover_in_seat(
        self,
        seat: Optional[Seat],
        cache_key: str,
        job_id: str,
        user_id: str,
        book_title: str,
        author: str,
        vibe: Optional[str],
        taste_context: Optional[dict],
        work: Optional[WorkRef],
    ) -> AsyncGenerator[DomainEvent, None]:
        """discover() after its session exists: the cache, another request's
        run, or a run of its own. ``seat`` is None when runs are not shared."""

        def replay(bundle: dict) -> AsyncGenerator[DomainEvent, None]:
            return self._emit_cached_discovery(
                job_id=job_id,
                user_id=user_id,
                book_title=book_title,
                author=author,
                cached=bundle,
                work=work,
            )

        if seat is None or seat.leads:
            cached = await self._read_discovery_cache(cache_key, job_id, work)
            if cached:
                if seat is not None:
                    seat.publish(cached)
                async for ev in replay(cached):
                    yield ev
                return

        async def body() -> AsyncGenerator[DomainEvent, None]:
            # Confirm book metadata from provided title/author (no API lookup needed)
            exact_title = book_title
            exact_author = author

            book_metadata = BookMetadata(
                book_title=exact_title,
                author=exact_author,
                book_found=True,
            )

            yield MetadataReady(
                metadata=_metadata_payload(exact_title, exact_author, work)
            )

            # Persist with append_event: a change made in place to
            # session.state does not survive get_session() (MYS-172).
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            metadata_event = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={SessionStateKeys.BOOK_METADATA: book_metadata.model_dump()}
                ),
            )
            await self._session_service.append_event(session, metadata_event)

            yield ProgressEvent(
                phase=Phase.DISCOVERY, step="Starting location discovery"
            )

            # Another request is researching this book: show its steps here
            # and take its result. If it ends without one, join again: the
            # first reader back leads, the others follow that run.
            steps_shown = set()
            while seat is not None and not seat.leads:
                logger.info("discovery_run_joined", job_id=job_id[:8])
                async for ev in seat.follow():
                    if ev.detail not in steps_shown:
                        steps_shown.add(ev.detail)
                        yield ev
                bundle = seat.result
                if bundle is None:
                    seat.join()
                    if not seat.leads:
                        continue
                    logger.info("discovery_run_taken_over", job_id=job_id[:8])
                    bundle = await self._read_discovery_cache(cache_key, job_id, work)
                    if bundle is None:
                        break
                    seat.publish(bundle)
                # A copy: the readers' sessions must not share one object.
                async for ev in replay(copy.deepcopy(bundle)):
                    if not isinstance(ev, MetadataReady):  # this reader has it already
                        yield ev
                return

            langfuse_plugin = self._create_langfuse_plugin(_work_kind(work))
            prompt = build_discovery_prompt(
                exact_title, exact_author, vibe, taste_context
            )
            research = (
                ResearchRun(
                    self._research_store,
                    # Not a validated request: the same strings the agents get.
                    WorkRef.model_construct(
                        kind=_work_kind(work), title=exact_title or "", creator=exact_author or ""
                    ),
                    message=prompt,
                    vibe=vibe,
                )
                if self._research_store is not None
                else None
            )
            # vibe and taste go into the researcher instructions: branch
            # researchers never see the user prompt (ADR #24).
            discovery_workflow = create_book_to_place_discovery_workflow(
                self._model,
                research_model=self._research_model,
                research_thinking_level=self._research_thinking_level,
                book_title=exact_title,
                author=exact_author,
                vibe=vibe,
                taste_context=taste_context,
                work_kind=_work_kind(work),
                research_run=research,
            )
            runner = self._build_runner(discovery_workflow, langfuse_plugin)

            message = types.Content(
                role="user", parts=[types.Part(text=prompt)]
            )

            # Capture the researchers' text to audit the formatters against it
            # below. It costs no extra model call.
            capture = RunCapture()
            async for ev in pump_events(
                runner,
                user_id=user_id,
                session_id=job_id,
                message=message,
                phase=Phase.DISCOVERY,
                agent_steps=DISCOVERY_AGENT_STEPS,
                capture=capture,
                capture_authors=DISCOVERY_RESEARCHER_AUTHORS,
            ):
                if seat is not None:
                    seat.step(ev)
                if ev.detail not in steps_shown:
                    yield ev

            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            run_state = SessionStateAccessor(session.state)

            logger.info(
                "regions_discovered",
                job_id=job_id[:8],
                num_regions=len(run_state.regions),
            )

            # Fail closed on researchers that never searched (MYS-816). Written
            # to session state before compose() can run, with append_event: a
            # typed setter is a no-op against persisted state (MYS-172).
            unverified = self._unverified_discovery_keys(
                job_id, langfuse_plugin, run_state.present_discovery_keys
            )
            # Always written, an empty list included: the key's presence is
            # the only proof that this pass ran
            # (SessionStateAccessor.discovery_verification_ran).
            await self._session_service.append_event(
                session,
                Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(
                        state_delta={
                            SessionStateKeys.UNVERIFIED_DISCOVERY: unverified,
                            SessionStateKeys.RESEARCH_SOURCE: {
                                name: (
                                    "unsearched" if key in unverified
                                    else "reused" if research is not None and name in research.reused
                                    else "live"
                                )
                                for name, key in RESEARCHER_PAYLOAD_KEYS.items()
                                if key in run_state.present_discovery_keys
                            },
                        }
                    ),
                ),
            )
            # Re-read: the accessor above wraps the pre-write dict, and the
            # cache bundle below must store what compose() will actually see.
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            run_state = SessionStateAccessor(session.state)

            self._audit_discovery_grounding(job_id, capture, run_state, unverified)

            # Book-identity guard: the search may have researched a different
            # work than the one typed ("dddd" -> a Tokyo manga). Checked before
            # the region guards and the cache write, so such a run is never
            # emitted, cached or composed (core/book_identity.py). Books only:
            # a film carries its director as `author`, and a researcher that
            # names the source novel's author has not found a wrong work.
            identity = (
                check_book_identity(run_state.book_context, exact_title, exact_author)
                if _work_kind(work) == DEFAULT_WORK_KIND
                else None
            )
            if identity is not None and identity.kind != "ok":
                logger.info(
                    "discovery_book_identity_failed",
                    job_id=job_id[:8],
                    verdict=identity.kind,
                    suggested_title=identity.suggested_title,
                )
                if research is not None:
                    await research.forget_reused()
                if identity.kind == "mismatch":
                    message = mismatch_message(
                        identity.suggested_title or "",
                        identity.suggested_author,
                    )
                    reason = "book_mismatch"
                else:
                    message = NOT_FOUND_MESSAGE
                    reason = "book_not_found"
                # Persist the rejection, not only JOB_FAILED: compose() clears
                # JOB_FAILED on every retry, and the wrong-book regions are
                # still in state. compose() reads this key and refuses.
                await self._session_service.append_event(
                    session,
                    Event(
                        invocation_id="system",
                        author="system",
                        actions=EventActions(
                            state_delta={
                                SessionStateKeys.BOOK_IDENTITY_REJECTED: {
                                    "message": message,
                                    "reason": reason,
                                    "suggested_title": identity.suggested_title,
                                    "suggested_author": identity.suggested_author,
                                },
                                SessionStateKeys.JOB_FAILED: True,
                            }
                        ),
                    ),
                )
                for ev in error_events(
                    job_id,
                    message,
                    "BookNotFound",
                    phase=Phase.DISCOVERY,
                    reason=reason,
                    suggested_title=identity.suggested_title,
                    suggested_author=identity.suggested_author,
                ):
                    yield ev
                return

            # A film or series region must touch a place the research ties to
            # the work itself, a filming or story location (ai-private#106).
            # Dropped before the empty guard below, so a work whose only
            # "regions" were its creator's biography ends as NoRegions.
            screen_regions, dropped_regions = keep_evidenced_screen_regions(
                run_state.region_analysis, _work_kind(work), run_state.book_context
            )
            # ai-private#119: the same for a book whose only "regions" are its author's life.
            # After the city check, so that a saved answer meets the same regions on its replay.
            checked_regions, dropped_book_regions = self._book_regions_with_places(
                await self._guard_regions(screen_regions, session.state, job_id, _work_kind(work)),
                session.state, job_id, _work_kind(work),
            )
            if dropped_regions or dropped_book_regions or checked_regions is not screen_regions:
                await self._session_service.append_event(
                    session,
                    Event(
                        invocation_id="system",
                        author="system",
                        actions=EventActions(
                            state_delta={SessionStateKeys.REGION_ANALYSIS: checked_regions}
                        ),
                    ),
                )
                session = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                run_state = SessionStateAccessor(session.state)

            # Empty-discovery guard: zero regions (an obscure book, an empty
            # search, an extraction miss) is a NoRegions error, not an empty
            # RegionsReady that would count as a success.
            if not run_state.regions:
                logger.info("discovery_empty_regions", job_id=job_id[:8])
                if research is not None:
                    await research.forget_reused()
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    NO_REGIONS_MESSAGE,
                    "NoRegions",
                    phase=Phase.DISCOVERY,
                ):
                    yield ev
                return

            # Add the cross-job place_key (MYS-460) before the payload goes
            # anywhere. The cached value and the emitted value come from this
            # one call, so a cache hit and a fresh run are identical on the
            # wire. Session state is not updated: compose() keys on region_id,
            # not place_key.
            region_analysis = enrich_region_analysis(run_state.region_analysis)
            regions = region_analysis.get("regions", [])

            # Save the research only here, past the book-identity and region
            # guards (ADR #52): findings about the wrong book are never kept.
            if research is not None:
                await research.save(
                    lambda: build_places(
                        research.work,
                        research.findings,
                        {
                            name: session.state.get(key)
                            for name, key in RESEARCHER_PAYLOAD_KEYS.items()
                            if key not in unverified
                        },
                    )
                )

            # Cache only non-empty, validated region sets, with the grounding
            # payloads that compose() reads on a hit. Not cached:
            # - a film or series whose landmark search did not run: its stops
            #   cannot pass the grounding check, so the entry would serve an
            #   empty journey for the whole TTL (ai-private#150);
            # - any work whose place search ended in an error: every reader
            #   would get that thin result (ai-private#157).
            failed = sorted(PLACE_RESEARCHERS & capture.failed_authors)
            if failed:
                logger.warning("discovery_not_cached", job_id=job_id[:8], reason="researcher_error", agents=",".join(failed))
            if (
                self._cache_enabled
                and regions
                and not failed
                and not _screen_places_unverified(_work_kind(work), unverified)
            ):
                bundle = {
                    "region_analysis": region_analysis,
                    "book_context": run_state.book_context,
                    "city_discovery": run_state.city_discovery,
                    "landmark_discovery": run_state.landmark_discovery,
                    "author_sites": run_state.author_sites,
                    # Which of the above are model memory, not research
                    # (MYS-816), so a hit labels stops as the fresh run did.
                    "unverified_discovery": unverified,
                }
                await self._discovery_cache.set(
                    cache_key,
                    bundle,
                )
                if seat is not None:
                    seat.publish(bundle)
            elif seat is not None:
                # Not good enough to cache, so not good enough to share.
                seat.leave()

            yield RegionsReady(
                job_id=job_id,
                regions=regions,
                analysis_note=run_state.analysis_note,
            )

            token_usage = await collect_token_usage(langfuse_plugin)
            yield WorkflowComplete(job_id=job_id, token_usage=token_usage)

        def map_discover_exception(e: Exception) -> WorkflowError:
            return _map_phase_exception(
                "discover", Phase.DISCOVERY, e, taste_context=taste_context
            )

        spec = GuardSpec(
            flow_name="discover",
            job_id=job_id,
            timeout_seconds=self._config.workflow_timeout,
            timeout_message=(
                f"Discovery timed out after {self._config.workflow_timeout}s"
            ),
            phase=Phase.DISCOVERY,
            on_timeout=lambda: self._mark_session_failed(job_id, user_id),
            on_cancel=lambda: self._mark_session_failed(job_id, user_id),
            on_error=lambda: self._mark_session_failed(job_id, user_id),
            map_exception=map_discover_exception,
        )
        async for ev in run_guarded(body(), spec):
            yield ev

    async def compose(
        self,
        job_id: str,
        region_ids: List[int],
        user_id: str = "default",
        request_source: Optional[RequestSource] = None,
    ) -> AsyncGenerator[DomainEvent, None]:
        """Run phase 3: itinerary composition for selected regions.

        Requires a job_id from a previous discover() call.

        Args:
            job_id: Session ID from the discover step
            region_ids: Region IDs selected by the user
            user_id: User identifier (must match the discover request)
            request_source: Set for an MCP-started call; overrides the source
                discover stored (None keeps it), services#266
        """
        # Another writer on this job between the load and the append below (a
        # dropped compose's on_cancel, or a second compose) makes ADK raise
        # StaleSessionError. So the load, everything read from it and the
        # append run once more on a fresh copy; a second conflict ends the
        # stream with the normal error (ai-private#149).
        for attempt in (1, 2):
            try:
                session = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
            except Exception as e:
                logger.error(
                    "compose_session_lookup_failed",
                    job_id=job_id,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                for ev in error_events(
                    job_id, "Failed to retrieve session", "SessionError"
                ):
                    yield ev
                return

            if session is None:
                for ev in error_events(
                    job_id,
                    f"Job {job_id} not found. Run discover first.",
                    "JobNotFound",
                ):
                    yield ev
                return

            state = SessionStateAccessor(session.state)
            # Enriched so a fresh and a replayed discovery give the same regions
            # (ai-private#131): a replay says ``place_key: null`` where ADK's
            # saved state leaves the null out. Otherwise the composer prompt,
            # and so the compose cache key, would differ between the two.
            all_regions = enrich_region_analysis(state.region_analysis).get("regions") or []

            rejection = state.book_identity_rejection
            if rejection is not None:
                # discover() found a different book than the one typed (or none).
                # Its regions are the wrong book's, so no retry may compose them.
                logger.info("compose_refused_book_identity", job_id=job_id[:8])
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    rejection.get("message") or NOT_FOUND_MESSAGE,
                    "BookNotFound",
                    phase=Phase.COMPOSITION,
                    reason=rejection.get("reason"),
                    suggested_title=rejection.get("suggested_title"),
                    suggested_author=rejection.get("suggested_author"),
                ):
                    yield ev
                return

            if not all_regions:
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "No regions found in session. Discovery may not have completed.",
                    "NoRegions",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            selected_regions, invalid_ids = validate_region_selection(
                region_ids, all_regions
            )
            if invalid_ids:
                valid = sorted(get_valid_region_ids(all_regions))
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    f"Invalid region_ids: {invalid_ids}. Valid IDs: {valid}",
                    "InvalidRegionIds",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            # For a retry: unmark the failure, clear the stale itinerary, record the selection.
            clear_delta = {
                SessionStateKeys.JOB_FAILED: False,
                SessionStateKeys.FINAL_ITINERARY: None,
                SessionStateKeys.COMPOSER_ENVELOPE: None,
                SessionStateKeys.SELECTED_REGIONS: selected_regions,
            }
            if request_source is not None:
                clear_delta[SessionStateKeys.REQUEST_SOURCE] = request_source.to_state()
            clear_event = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(state_delta=clear_delta),
            )
            try:
                await self._session_service.append_event(session, clear_event)
                break
            except StaleSessionError:
                if attempt == 1:
                    logger.warning("compose_session_conflict_retry", job_id=job_id)
                    continue
                logger.error("compose_session_conflict", job_id=job_id, attempts=attempt)
                for ev in error_events(
                    job_id, "Failed to retrieve session", "SessionError"
                ):
                    yield ev
                return

        exact_title = state.book_title
        exact_author = state.author

        async def body() -> AsyncGenerator[DomainEvent, None]:
            # The composer sees none of the discovery conversation (ADR #24),
            # so its grounded inputs are passed from session state.
            landmarks = state.landmark_discovery
            if state.work_kind not in SCREEN_WORK_KINDS:
                # ai-private#45: the town that a place outside any town is filed under.
                landmarks = with_gateway_towns(landmarks, all_regions, selected_regions)

            def composer_prompt(title: str, author: str) -> str:
                return build_composition_prompt(
                    title,
                    author,
                    selected_regions,
                    book_context=state.book_context,
                    city_discovery=state.city_discovery,
                    landmark_discovery=landmarks,
                    author_sites=state.author_sites,
                    preferences=state.user_preferences,
                )

            prompt = composer_prompt(exact_title, exact_author)
            # Keyed on the prompt with the title and author in key form, so two
            # spellings that share a discovery share the journey too.
            compose_key = self._compose_cache_key(
                state,
                selected_regions,
                composer_prompt(title_key(exact_title), author_key(exact_author)),
            )
            cached_envelope = await self._read_compose_cache(compose_key, job_id)

            langfuse_plugin = None
            result = None
            if cached_envelope is not None:
                # Replay the stored raw envelope through the same extraction
                # and guards as a fresh run, against this session's grounding
                # (ADR #40). A hit yields no ProgressEvent.
                result = await self._replay_cached_envelope(
                    job_id, user_id, cached_envelope
                )
            if result is None:
                async for ev in self._run_composer(
                    job_id,
                    user_id,
                    session,
                    selected_regions,
                    prompt,
                    compose_key,
                    work_kind=state.work_kind,
                ):
                    if isinstance(ev, _ComposerOutcome):
                        langfuse_plugin, result = ev.langfuse_plugin, ev.result
                    else:
                        yield ev

            if result is None:
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "Failed to extract itinerary from agent response",
                    "ExtractionError",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            itinerary_data, suggestions = result
            towns = _city_names(itinerary_data)
            itinerary_data = await self._source_linked_stops(itinerary_data, state, job_id)
            left = _city_names(itinerary_data)
            if towns - left:  # a chip for a removed town would add places to another one
                suggestions = _drop_suggestions_naming_removed_cities(suggestions, towns - left, left)
            # On a film or series, the screen checks can drop every stop
            # (ai-private#106). The composer's summary may still narrate the
            # dropped city, so an empty journey ends as an error, with its own
            # error type: "check the spelling" is wrong for a title that
            # discovery found.
            if state.work_kind in SCREEN_WORK_KINDS and not itinerary_data.get("cities"):
                logger.info("compose_screen_journey_empty", job_id=job_id[:8])
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    screen_journey_empty_message(state.work_kind),
                    SCREEN_JOURNEY_EMPTY,
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return
            # ai-private#119: the same for a book when the only stops were the author's
            # workplaces or a shop. Its summary would tell of places that are not there.
            if not itinerary_data.get("cities"):
                logger.info("compose_journey_empty", job_id=job_id[:8])
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(job_id, NO_REGIONS_MESSAGE, "NoRegions", phase=Phase.COMPOSITION):
                    yield ev
                return
            # After the guards, which read a source line as evidence, and before
            # the text check, which lets a linked stop say "documented".
            await self._attach_source_links(itinerary_data, state, job_id)
            itinerary_data = await self._clean_journey_text(
                itinerary_data, exact_title, exact_author, state.work_kind, job_id
            )
            itinerary_data = self._with_passing_line(itinerary_data, state, job_id)
            suggestions = self._stamp_suggestion_ids(suggestions)
            book_recommendation_chip = self._build_book_recommendation_chip()
            # Emit the returned (clamped) list, so what the reader is shown
            # matches what a later expand() resolves against (MYS-494).
            suggestions = await self._persist_suggestions(
                job_id, user_id, suggestions, itinerary_data,
                book_recommendation_chip=book_recommendation_chip,
            )
            yield ItineraryReady(
                itinerary=itinerary_data,
                suggestions=suggestions,
                book_recommendation_chip=book_recommendation_chip,
            )

            token_usage = (
                await collect_token_usage(langfuse_plugin)
                if langfuse_plugin is not None
                else None
            )
            yield WorkflowComplete(job_id=job_id, token_usage=token_usage)

        spec = GuardSpec(
            flow_name="compose",
            job_id=job_id,
            timeout_seconds=self._config.workflow_timeout,
            timeout_message=(
                f"Composition timed out after {self._config.workflow_timeout}s"
            ),
            phase=Phase.COMPOSITION,
            on_timeout=lambda: self._mark_session_failed(job_id, user_id),
            on_cancel=lambda: self._mark_session_failed(job_id, user_id),
            on_error=lambda: self._mark_session_failed(job_id, user_id),
            map_exception=lambda e: _map_phase_exception(
                "compose", Phase.COMPOSITION, e
            ),
        )
        async for ev in run_guarded(body(), spec):
            yield ev

    async def _source_linked_stops(self, itinerary: dict, state: SessionStateAccessor, job_id: str) -> dict:
        """A place linked to the film stays only with a page that says so (ai-private#140).
        With no research store, or on a fault, there is no page, so these stops go."""
        if state.work_kind not in SCREEN_WORK_KINDS:
            return itinerary
        places, max_age = [], self._config.source_link_max_age_days
        try:
            if self._research_store is not None and max_age > 0:
                places = await self._research_store.places(work_id(state.work_kind, state.book_title, state.author))
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.error("linked_sources_failed", job_id=job_id[:8], error=str(exc), error_type=type(exc).__name__)
        return keep_sourced_linked_stops(itinerary, places or [], max_age)

    async def _attach_source_links(
        self, itinerary: dict, state: SessionStateAccessor, job_id: str
    ) -> None:
        """Link each claimed stop to the page behind its saved place
        (ai-private#9, core/source_links.py). A fault costs the links, never the
        journey."""
        max_age = self._config.source_link_max_age_days
        if self._research_store is None or max_age <= 0:
            return
        try:
            places = await self._research_store.places(
                work_id(state.work_kind, state.book_title, state.author)
            )
            if places:
                attach_source_links(itinerary, places, max_age)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.error(
                "source_links_failed", job_id=job_id[:8], error=str(exc), error_type=type(exc).__name__
            )

    @staticmethod
    def _with_passing_line(itinerary: dict, state: SessionStateAccessor, job_id: str) -> dict:
        """The opening with one line for the cities of the story where the research found no
        place (ai-private#163). Books only, and after the text check: the line is ours, not the
        model's to rewrite. A fault keeps the journey as it is."""
        if state.work_kind in SCREEN_WORK_KINDS:
            return itinerary
        try:
            line = passing_line(itinerary, *discovery_payloads(state))
            return {**itinerary, "summary_text": f"{(itinerary.get('summary_text') or '').strip()} {line}".strip()} if line else itinerary
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.error("passing_line_failed", job_id=job_id[:8], error=str(exc), error_type=type(exc).__name__)
            return itinerary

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

    def _compose_cache_key(
        self,
        state: SessionStateAccessor,
        selected_regions: list,
        keyed_prompt: str,
    ) -> Optional[str]:
        """The compose cache key, or None when this compose is not cached.

        Cached: a journey through one region of a discovered book (ADR #54).
        A combination of regions is not: few readers pick the same one. Keyed
        on the discover key (title, author, vibe, taste, kind), the region's
        place_key, and a digest of ``keyed_prompt``, the composer prompt with
        title and author in key form. If the discovery was recomputed with
        other grounding or regions, the digest changes, so an envelope is
        replayed only for the input it answered.
        """
        if not self._cache_enabled:
            return None
        discovery_key = state.discovery_cache_key
        if not discovery_key or len(selected_regions) != 1:
            return None
        region = selected_regions[0]
        region_ref = region.get("place_key") or f"id={region.get('region_id')}"
        prompt_sig = hashlib.sha1(keyed_prompt.encode("utf-8")).hexdigest()[:16]
        return (
            f"dv:{self._compose_cache_version}:compose:v1:"
            f"{discovery_key}|region={region_ref}|in={prompt_sig}"
        )

    async def _read_compose_cache(
        self, compose_key: Optional[str], job_id: str
    ) -> Optional[dict]:
        """A cached raw envelope, or None. A read error is a miss, never a failure."""
        if compose_key is None:
            return None
        try:
            cached = await self._compose_cache.get(compose_key)
        except Exception as exc:  # noqa: BLE001 - the cache must never break compose
            logger.warning("compose_cache_unreadable", job_id=job_id[:8], error=str(exc))
            return None
        if not isinstance(cached, dict):
            return None
        logger.info("compose_cache_hit", job_id=job_id[:8])
        return cached

    async def _replay_cached_envelope(
        self, job_id: str, user_id: str, envelope: dict
    ):
        """Write a cached envelope where the composer's output_key puts it, then
        extract exactly as a fresh run does. Returns the extraction result, or
        None (logged) so compose() falls back to a fresh run.
        """
        session = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id
        )
        if session is None:
            return None
        await self._session_service.append_event(
            session,
            Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={SessionStateKeys.COMPOSER_ENVELOPE: envelope}
                ),
            ),
        )
        refreshed = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id
        )
        if refreshed is None:
            return None
        result = extract_itinerary_from_response(
            None, SessionStateAccessor(refreshed.state)
        )
        if result is None:
            logger.warning("compose_cache_hit_unusable", job_id=job_id[:8])
            await self._session_service.append_event(
                refreshed,
                Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(
                        state_delta={SessionStateKeys.COMPOSER_ENVELOPE: None}
                    ),
                ),
            )
        return result

    async def _store_composed_envelope(
        self, compose_key: Optional[str], job_id: str, envelope, result
    ) -> None:
        """Store a fresh run's RAW envelope (ADR #40).

        Only an envelope that extracted into an itinerary with at least one
        city: an empty journey is a degraded answer, and pinning it for the
        TTL would serve it to every reader of that book. A write error is
        logged, never raised.
        """
        if compose_key is None or result is None:
            return
        # Only an envelope that validates on its own: one the text fallback
        # rescued would extract to None on replay.
        if validate_composer_envelope(envelope) is None:
            return
        itinerary_data, _ = result
        if not (itinerary_data or {}).get("cities"):
            return
        try:
            await self._compose_cache.set(compose_key, envelope)
            logger.info("compose_cache_store", job_id=job_id[:8])
        except Exception as exc:  # noqa: BLE001 - the cache must never break compose
            logger.warning("compose_cache_write_failed", job_id=job_id[:8], error=str(exc))

    async def _run_composer(
        self,
        job_id: str,
        user_id: str,
        session,
        selected_regions: list,
        prompt: str,
        compose_key: Optional[str],
        work_kind: str = DEFAULT_WORK_KIND,
    ):
        """Run the composer live. Yields its stream events, then one final
        :class:`_ComposerOutcome` that compose() consumes itself.
        """
        yield ProgressEvent(
            phase=Phase.COMPOSITION,
            step="Creating personalized itinerary",
            detail=f"{len(selected_regions)} region(s) selected",
        )

        langfuse_plugin = self._create_langfuse_plugin(work_kind)
        composition_workflow = create_book_to_place_composition_workflow(
            self._model, work_kind=work_kind
        )
        runner = self._build_runner(composition_workflow, langfuse_plugin)
        message = types.Content(
            role="user", parts=[types.Part(text=prompt)]
        )

        # A truncated envelope raises at the model boundary
        # (agents/composer_truncation.py) and is retried up to
        # COMPOSER_ATTEMPTS. The last truncation re-raises into run_guarded,
        # which maps it to a client-safe error, never a half-recovered
        # itinerary (ai-private#33).
        for attempt in range(1, COMPOSER_ATTEMPTS + 1):
            capture = RunCapture()
            try:
                async for ev in pump_events(
                    runner,
                    user_id=user_id,
                    session_id=job_id,
                    message=message,
                    phase=Phase.COMPOSITION,
                    agent_steps={},
                    capture=capture,
                    track_final_response=True,
                ):
                    yield ev
                break
            except Exception as exc:
                truncated = find_composer_truncation(exc)
                if truncated is None or attempt == COMPOSER_ATTEMPTS:
                    raise
                logger.warning(
                    "composer_truncation_retry",
                    job_id=job_id,
                    attempt=attempt,
                    finish_reason=truncated.finish_reason,
                    output_length=truncated.output_length,
                )

        # Re-fetch session to get output_key data
        refreshed = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id
        )
        active_session = refreshed if refreshed is not None else session

        run_state = SessionStateAccessor(active_session.state)
        result = extract_itinerary_from_response(
            capture.final_response, run_state
        )

        await self._store_composed_envelope(
            compose_key, job_id, run_state.composer_envelope, result
        )
        yield _ComposerOutcome(langfuse_plugin=langfuse_plugin, result=result)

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

    async def local_atmosphere(
        self,
        book_title: str,
        author: str,
        location_label: str,
        lat: float,
        lng: float,
        radius_km: int = 80,
        preferences: Optional[dict] = None,
        user_id: str = "default",
        work: Optional[WorkRef] = None,
    ) -> AsyncGenerator[DomainEvent, None]:
        """Run the single-phase local-atmosphere workflow.

        Yields a ``MetadataReady`` event followed by progress events, an
        ``ItineraryReady`` (or ``WorkflowError``) event, and a final
        ``WorkflowComplete``.

        Args:
            book_title: Exact book title.
            author: Exact author name.
            location_label: Human-readable user location (e.g. "New York, NY").
            lat: Latitude (-90..90).
            lng: Longitude (-180..180).
            radius_km: Travel radius in km (defaults to 80, ≈ 1 hour driving).
            preferences: Optional travel preferences dict.
            user_id: User identifier for session isolation.
        """
        job_id = str(uuid.uuid4())
        # The label is data in the prompts, cleaned like a typed place (ai-private#174).
        # The API has cleaned it already; this covers callers that skip the API.
        location_label = place_for_prompt(location_label)

        initial_state = {
            SessionStateKeys.BOOK_TITLE: book_title,
            SessionStateKeys.AUTHOR: author,
            SessionStateKeys.WORK_KIND: _work_kind(work),
            SessionStateKeys.USER_LOCATION: {
                "label": location_label,
                "lat": lat,
                "lng": lng,
                "radius_km": radius_km,
            },
        }
        if preferences:
            initial_state[SessionStateKeys.USER_PREFERENCES] = preferences

        try:
            await self._session_service.create_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=job_id,
                state=initial_state,
            )
        except Exception as e:
            logger.error(
                "session_create_failed", error=str(e), error_type=type(e).__name__
            )
            for ev in error_events(
                job_id, "Failed to initialize session", "SessionError"
            ):
                yield ev
            return

        yield JobStarted(job_id=job_id)

        async def body() -> AsyncGenerator[DomainEvent, None]:
            book_metadata = BookMetadata(
                book_title=book_title,
                author=author,
                book_found=True,
            )
            yield MetadataReady(
                metadata=_metadata_payload(book_title, author, work)
            )

            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            # Persist via append_event: in-place mutation of session.state
            # does not survive get_session() (MYS-172).
            metadata_event = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={SessionStateKeys.BOOK_METADATA: book_metadata.model_dump()}
                ),
            )
            await self._session_service.append_event(session, metadata_event)

            yield ProgressEvent(
                phase=Phase.COMPOSITION,
                step="Building local-atmosphere itinerary",
                detail=f"within ~{radius_km} km of {location_label}",
            )

            # lat and lng reach no prompt, so they are not in the key. The label
            # is in the agents' instructions, not in the message, so it is a key
            # input of its own (ai-private#174).
            cache_key = self._side_flow_key(
                "local_atmosphere",
                build_local_atmosphere_prompt(
                    title_key(book_title), author_key(author), location_label, radius_km,
                    preferences=preferences,
                ),
                location_label,
                preferences_block(preferences),
            )
            langfuse_plugin = None
            result = None
            saved = await self._read_side_flow_answer("local_atmosphere", cache_key, job_id)
            if saved is not None:
                replayed = await self._write_state(job_id, user_id, saved["state"])
                result = extract_itinerary_from_response(
                    None, SessionStateAccessor(replayed.state), flow="local_atmosphere"
                )
                if result is not None and result[0].get("cities"):
                    logger.info("local_atmosphere_cache_hit", job_id=job_id[:8])
                else:
                    result = None
                    await self._drop_replayed_answer("local_atmosphere", saved, job_id, user_id)

            if result is None:
                langfuse_plugin = self._create_langfuse_plugin()
                workflow = create_local_atmosphere_workflow(
                    self._model,
                    book_title=book_title,
                    author=author,
                    location_label=location_label,
                    radius_km=radius_km,
                    preferences=preferences,
                )
                runner = self._build_runner(workflow, langfuse_plugin)

                prompt = build_local_atmosphere_prompt(
                    book_title, author, location_label, radius_km,
                    preferences=preferences,
                )
                message = types.Content(
                    role="user", parts=[types.Part(text=prompt)]
                )

                capture = RunCapture()
                async for ev in pump_events(
                    runner,
                    user_id=user_id,
                    session_id=job_id,
                    message=message,
                    phase=Phase.COMPOSITION,
                    agent_steps=LOCAL_ATMOSPHERE_AGENT_STEPS,
                    capture=capture,
                    capture_authors=("local_atmosphere_researcher",),
                    track_final_response=True,
                ):
                    yield ev

                refreshed = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                active_session = refreshed if refreshed is not None else session

                run_state = SessionStateAccessor(active_session.state)
                result = extract_itinerary_from_response(
                    capture.final_response, run_state, flow="local_atmosphere"
                )
                # ai-private#172: the composer's wording check. Once, on the fresh
                # outing; what is saved is the checked text, so a repeat pays nothing.
                envelope = run_state.composer_envelope
                if result is not None:
                    itinerary, chips = result
                    checked = await self._clean_journey_text(
                        itinerary, book_title, author, run_state.work_kind, job_id, near_me=True
                    )
                    if checked is not itinerary and isinstance(envelope, dict):
                        envelope = {**envelope, "itinerary": checked}
                        await self._write_state(job_id, user_id, {SessionStateKeys.COMPOSER_ENVELOPE: envelope})
                    result = checked, chips
                # Like compose: only an envelope that validates on its own, and
                # only one that gave the reader a place to go.
                if (
                    result is not None
                    and result[0].get("cities")
                    and validate_composer_envelope(run_state.composer_envelope) is not None
                ):
                    answer = {SessionStateKeys.COMPOSER_ENVELOPE: envelope}
                    if run_state.book_context:
                        # recommend_books() reads its themes from here.
                        answer[SessionStateKeys.BOOK_CONTEXT] = run_state.book_context
                    await self._store_side_flow_answer(
                        "local_atmosphere", cache_key, job_id, capture,
                        "local_atmosphere_researcher", answer,
                    )

            if result is None:
                await self._mark_session_failed(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "Failed to extract local-atmosphere itinerary",
                    "ExtractionError",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            itinerary_data, suggestions = result
            suggestions = self._stamp_suggestion_ids(suggestions)
            book_recommendation_chip = self._build_book_recommendation_chip()
            # Emit the returned (clamped) list, so what the reader is shown
            # matches what a later expand() resolves against (MYS-494).
            suggestions = await self._persist_suggestions(
                job_id, user_id, suggestions, itinerary_data,
                book_recommendation_chip=book_recommendation_chip,
            )
            yield ItineraryReady(
                itinerary=itinerary_data,
                suggestions=suggestions,
                book_recommendation_chip=book_recommendation_chip,
            )

            token_usage = (
                await collect_token_usage(langfuse_plugin)
                if langfuse_plugin is not None
                else None
            )
            yield WorkflowComplete(job_id=job_id, token_usage=token_usage)

        spec = GuardSpec(
            flow_name="local_atmosphere",
            job_id=job_id,
            timeout_seconds=self._config.workflow_timeout,
            timeout_message=(
                f"Local-atmosphere flow timed out after "
                f"{self._config.workflow_timeout}s"
            ),
            phase=Phase.COMPOSITION,
            on_timeout=lambda: self._mark_session_failed(job_id, user_id),
            on_cancel=lambda: self._mark_session_failed(job_id, user_id),
            on_error=lambda: self._mark_session_failed(job_id, user_id),
            map_exception=lambda e: _map_phase_exception(
                "local_atmosphere", Phase.COMPOSITION, e
            ),
        )
        async for ev in run_guarded(body(), spec):
            yield ev

    @staticmethod
    def _resolve_trusted_action_prompt(last_suggestions: list, action_id: str) -> str:
        """Look up the server-stored action_prompt for a validated chip id.

        The client-echoed `action_prompt` request field must never reach an
        agent instruction; only the value the server stored on the chip in
        `_persist_suggestions` may (MYS-167). Callers validate `action_id`
        against `last_suggestions` first. An id with no matching chip
        resolves to "".
        """
        resolved_chip = next(
            (chip for chip in last_suggestions if chip.get("id") == action_id), None
        )
        return (resolved_chip or {}).get("action_prompt", "")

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

    @staticmethod
    def _merge_expansion(
        run_state: SessionStateAccessor,
        itinerary: dict,
        existing_names: list[str],
        parent_city: str,
        researcher_text: str,
        searched: bool,
    ) -> Optional[_ExpansionMerge]:
        """Guard the expansion in ``run_state`` and merge it into ``itinerary``.

        Runs on a fresh answer and on a saved one (ADR #54), so a guard fix
        applies to saved answers at once. None when there is no valid expansion.
        ``researcher_text`` and ``searched`` are the expansion researcher's findings
        and receipt: with the job's discovery research, what a new place's claim
        may stand on (ai-private#17).
        """
        expansion_data = extract_expansion_from_state(run_state, researcher_text, searched)
        if expansion_data is None:
            return None
        cities = itinerary.get("cities", [])

        # Post-filter: remove duplicates by case-insensitive name match
        existing_lower = {n.split(" (")[0].lower() for n in existing_names}
        new_places = [
            p for p in expansion_data.get("places", [])
            if p.get("name", "").lower() not in existing_lower
        ]

        # Force source="expansion" on all new stops
        for place in new_places:
            place["source"] = "expansion"

        # Determine actual parent city (match against itinerary cities)
        returned_city = expansion_data.get("parent_city", parent_city)
        matched_city = parent_city
        for city in cities:
            if city.get("name", "").lower() == returned_city.lower():
                matched_city = city["name"]
                break

        # The home city is the first one whose name matches; with no match
        # the places go to the first city.
        updated_itinerary = dict(itinerary)
        source_cities = list(updated_itinerary.get("cities", []))
        home_index = next(
            (
                i
                for i, city in enumerate(source_cities)
                if city.get("name", "").lower() == matched_city.lower()
            ),
            0 if source_cities else None,
        )
        # A new place whose address names a different city on this trip is
        # saved under that city and left out of this event, which carries
        # one parent_city (ai-private#20). The web app saves the on-screen
        # itinerary and never reloads it from /status, so the reader does
        # not see, save or share a re-filed place.
        refiled: dict = {}
        if home_index is not None:
            matched_city = source_cities[home_index].get("name", parent_city)
            new_places, refiled = refile_expansion_places(
                source_cities, home_index, new_places
            )
            # A place whose address names a city this job's discovery knows
            # but the trip doesn't (Bogotá under Aracataca) has no city here
            # to go to, so it is dropped (ai-private#103).
            new_places, _dropped = drop_off_trip_expansion_places(
                source_cities,
                home_index,
                new_places,
                job_known_cities(run_state.region_analysis, run_state.city_discovery),
            )
            if run_state.from_stored_journey:
                # Often no discovery is known here, so the check above has no
                # cities to compare with (ai-private#176).
                new_places, _dropped = drop_places_in_other_countries(source_cities, new_places)
        updated_cities = []
        for i, city in enumerate(source_cities):
            city = dict(city)
            added = (new_places if i == home_index else []) + refiled.get(i, [])
            if added:
                city["stops"] = list(city.get("stops", [])) + added
            updated_cities.append(city)

        updated_itinerary["cities"] = updated_cities

        return _ExpansionMerge(
            expansion=expansion_data,
            parent_city=matched_city,
            places=new_places,
            itinerary=validate_trip_itinerary(updated_itinerary),
        )

    async def expand(
        self,
        job_id: str,
        action_id: str,
        action_label: str,
        action_prompt: str,
        user_id: str = "default",
    ) -> AsyncGenerator[DomainEvent, None]:
        """Expand the itinerary with new places based on a suggestion chip.

        Requires a completed job_id (compose or local-atmosphere). Validates the
        action_id against the stored suggestion chips, then takes the expansion
        instruction from that stored chip, never from the client-echoed
        action_prompt argument. So a caller cannot steer the researcher's
        instruction by sending its own string with a valid chip id (MYS-167).
        Yields ProgressEvent → ExpansionReady → WorkflowComplete.

        Args:
            job_id: Session ID from a completed compose/local-atmosphere call.
            action_id: ID of the suggestion chip the user clicked.
            action_label: Human-readable chip label (for logging only).
            action_prompt: Client-echoed chip prompt text. Not trusted:
                display-only, like action_label. Kept as a request field for
                FE wire compatibility.
            user_id: User identifier (must match the original session).
        """
        # Concurrency guard (MYS-401): every admission decision (job lookup,
        # failed or not-ready state, HARD_EXPANSION_CAP, action_id validity,
        # the in-progress flag) is made from one session snapshot fetched
        # under the per-job_id lock. Do not add a read before the lock: a
        # stale snapshot would admit a second click on a chip that a finished
        # expansion has already consumed, and pay for a second Gemini call.
        error_message: Optional[str] = None
        error_kind: Optional[str] = None
        state: Optional[SessionStateAccessor] = None
        expansion_count = 0
        last_suggestions: list = []
        trusted_action_prompt = ""
        lock_session = None

        try:
            async with self._get_session_lock(job_id):
                lock_session = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                if lock_session is None:
                    error_message = f"Job {job_id} not found."
                    error_kind = "JobNotFound"
                else:
                    state = SessionStateAccessor(lock_session.state)
                    if state.failed:
                        error_message = "Job is in a failed state."
                        error_kind = "JobFailed"
                    elif state.final_itinerary is None:
                        error_message = (
                            "Itinerary not yet composed. Run compose or "
                            "local-atmosphere first."
                        )
                        error_kind = "ItineraryNotReady"
                    else:
                        # Hard cap: refuse if already at max expansions
                        expansion_count = state.expansion_count
                        if expansion_count >= HARD_EXPANSION_CAP:
                            error_message = (
                                f"Expansion limit reached "
                                f"({HARD_EXPANSION_CAP} expansions per "
                                f"session)."
                            )
                            error_kind = "ExpansionLimitReached"
                        else:
                            # The action_id must be a chip id in this
                            # fresh snapshot. Empty last_suggestions
                            # (capped, missing, or legacy session) is
                            # also a rejection.
                            last_suggestions = state.last_suggestions
                            valid_ids = {
                                chip.get("id")
                                for chip in last_suggestions
                                if chip.get("id")
                            }
                            if action_id not in valid_ids:
                                error_message = (
                                    "Invalid action_id. It must match a "
                                    "suggestion chip from the last "
                                    "response."
                                )
                                error_kind = "InvalidActionId"
                            elif state.expansion_in_progress:
                                error_message = (
                                    "An expansion is already in progress "
                                    "for this session."
                                )
                                error_kind = "ExpansionInProgress"
                            else:
                                # The chip's server-stored prompt
                                # (MYS-167). The `action_prompt`
                                # parameter must never reach an agent
                                # instruction.
                                trusted_action_prompt = (
                                    self._resolve_trusted_action_prompt(
                                        last_suggestions, action_id
                                    )
                                )
                                lock_event = Event(
                                    invocation_id="system",
                                    author="system",
                                    actions=EventActions(
                                        state_delta={
                                            SessionStateKeys.EXPANSION_IN_PROGRESS: True
                                        }
                                    ),
                                )
                                await self._session_service.append_event(
                                    lock_session, lock_event
                                )
        except Exception as e:
            # A session-backend error in the block above (the fetch or the
            # flag write) ends as a client-safe SessionError and
            # WorkflowComplete, not as a truncated stream (MYS-400).
            logger.error(
                "expand_session_lookup_failed",
                job_id=job_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            error_message = "Failed to retrieve session"
            error_kind = "SessionError"

        if error_kind is not None:
            for ev in error_events(job_id, error_message, error_kind):
                yield ev
            return

        async def body() -> AsyncGenerator[DomainEvent, None]:
            yield ProgressEvent(
                phase=Phase.COMPOSITION,
                step=f"Finding places: {action_label}",
            )

            # Build dedupe list from current itinerary + prior expansions
            itinerary = state.final_itinerary or {}
            existing_names: list[str] = []
            for city in itinerary.get("cities", []):
                city_name = city.get("name", "")
                for stop in city.get("stops", []):
                    stop_name = stop.get("name", "")
                    if stop_name:
                        existing_names.append(f"{stop_name} ({city_name})")

            existing_places = "\n".join(existing_names) if existing_names else NO_EXISTING_PLACES

            # Target city: the first trip city named in the trusted
            # action_prompt (MYS-167), else the first city.
            cities = itinerary.get("cities", [])
            parent_city = cities[0].get("name", "") if cities else ""
            trip_city_names = [c.get("name", "") for c in cities if c.get("name")]
            for city in cities:
                city_name = city.get("name", "")
                if city_name and _matches_city_as_standalone_word(
                    city_name, trusted_action_prompt, trip_city_names
                ):
                    parent_city = city_name
                    break

            book_title = state.book_title
            author = state.author

            cache_key = self._side_flow_key(
                "expand",
                build_expansion_prompt(
                    title_key(book_title), author_key(author), parent_city, trusted_action_prompt
                ),
                existing_places,
            )
            langfuse_plugin = None
            merge = None
            saved = await self._read_side_flow_answer("expand", cache_key, job_id)
            if saved is not None:
                active_session = await self._write_state(job_id, user_id, saved["state"])
                run_state = SessionStateAccessor(active_session.state)
                merge = self._merge_expansion(
                    run_state, itinerary, existing_names, parent_city,
                    # Only an answer whose researcher searched is ever saved.
                    saved.get("researcher_text") or "", True,
                )
                if merge is not None and merge.places and merge.itinerary is not None:
                    logger.info("expand_cache_hit", job_id=job_id[:8])
                else:
                    merge = None
                    await self._drop_replayed_answer("expand", saved, job_id, user_id)

            if merge is None:
                langfuse_plugin = self._create_langfuse_plugin()
                expansion_wf = create_expansion_workflow(
                    self._model,
                    google_search,
                    book_title=book_title,
                    author=author,
                    parent_city=parent_city,
                    action_prompt=trusted_action_prompt,
                    existing_places=existing_places,
                )
                runner = self._build_runner(expansion_wf, langfuse_plugin)

                prompt = build_expansion_prompt(book_title, author, parent_city, trusted_action_prompt)
                message = types.Content(
                    role="user", parts=[types.Part(text=prompt)]
                )

                capture = RunCapture()
                async for ev in pump_events(
                    runner,
                    user_id=user_id,
                    session_id=job_id,
                    message=message,
                    phase=Phase.COMPOSITION,
                    agent_steps=EXPANSION_AGENT_STEPS,
                    capture=capture,
                    capture_authors=("expansion_researcher",),
                ):
                    yield ev

                # Re-fetch session after agent run
                refreshed = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                active_session = refreshed if refreshed is not None else lock_session

                run_state = SessionStateAccessor(active_session.state)
                merge = self._merge_expansion(
                    run_state, itinerary, existing_names, parent_city,
                    capture.text_for("expansion_researcher"), capture.searched("expansion_researcher"),
                )
                if merge is not None and merge.places and merge.itinerary is not None:
                    await self._store_side_flow_answer(
                        "expand", cache_key, job_id, capture, "expansion_researcher",
                        {SessionStateKeys.LAST_EXPANSION: run_state.last_expansion},
                    )

            if merge is None:
                await self._clear_expansion_lock(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "Failed to extract expansion result from agent response",
                    "ExtractionError",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            expansion_data = merge.expansion
            new_places = merge.places
            matched_city = merge.parent_city

            # The merge works on raw dicts, so the merged itinerary was
            # validated again (MYS-401). An invalid merge is not persisted:
            # FINAL_ITINERARY keeps the itinerary from before the merge, and
            # /status goes on serving a valid result.
            updated_itinerary = merge.itinerary
            if updated_itinerary is None:
                logger.error(
                    "expansion_merge_validation_failed",
                    job_id=job_id[:8],
                    matched_city=matched_city,
                )
                await self._clear_expansion_lock(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "Failed to merge new places into the itinerary.",
                    "MergeValidationError",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            # Stamp new suggestion ids and apply soft cap
            new_suggestions = expansion_data.get("suggestions", [])
            new_expansion_count = expansion_count + 1
            if new_expansion_count >= SOFT_CHIP_CAP:
                new_suggestions = []
            else:
                new_suggestions = self._stamp_suggestion_ids(new_suggestions)
                # expand() writes LAST_SUGGESTIONS itself, without
                # _persist_suggestions, so the clamp runs here. The same
                # list is persisted and emitted below (MYS-494).
                new_suggestions = [
                    self._clamp_action_prompt(chip) for chip in new_suggestions
                ]

            # Accumulate this expansion in session state
            prior_expansions = run_state.expansions
            this_expansion = {
                "parent_city": matched_city,
                "places": new_places,
                "action_label": action_label,
                "action_id": action_id,
            }

            persist_event = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={
                        SessionStateKeys.FINAL_ITINERARY: updated_itinerary,
                        SessionStateKeys.EXPANSIONS: prior_expansions + [this_expansion],
                        SessionStateKeys.EXPANSION_COUNT: new_expansion_count,
                        SessionStateKeys.LAST_SUGGESTIONS: new_suggestions,
                        SessionStateKeys.EXPANSION_IN_PROGRESS: False,
                    }
                ),
            )
            await self._session_service.append_event(active_session, persist_event)

            token_usage = (
                await collect_token_usage(langfuse_plugin)
                if langfuse_plugin is not None
                else None
            )

            logger.info(
                "expansion_complete",
                job_id=job_id[:8],
                matched_city=matched_city,
                new_places=len(new_places),
                expansion_count=new_expansion_count,
            )

            yield ExpansionReady(
                parent_city=matched_city,
                places=new_places,
                suggestions=new_suggestions,
                book_recommendation_chip=run_state.book_recommendation_chip,
            )
            yield WorkflowComplete(job_id=job_id, token_usage=token_usage)

        async def timeout_cleanup() -> None:
            await self._clear_expansion_lock(job_id, user_id)
            await self._mark_session_failed(job_id, user_id)

        spec = GuardSpec(
            flow_name="expand",
            job_id=job_id,
            timeout_seconds=self._config.workflow_timeout,
            timeout_message=(
                f"Expansion timed out after {self._config.workflow_timeout}s"
            ),
            phase=Phase.COMPOSITION,
            on_timeout=timeout_cleanup,
            on_cancel=lambda: self._clear_expansion_lock(job_id, user_id),
            on_error=lambda: self._clear_expansion_lock(job_id, user_id),
            map_exception=lambda e: _map_phase_exception(
                "expand", Phase.COMPOSITION, e
            ),
        )
        async for ev in run_guarded(body(), spec):
            yield ev

    async def expand_stored(
        self,
        book_title: str,
        author: str,
        itinerary: dict,
        action_label: str,
        action_prompt: str,
        user_id: str = "default",
        work: Optional[WorkRef] = None,
        request_source: Optional[RequestSource] = None,
    ) -> AsyncGenerator[DomainEvent, None]:
        """expand() for a journey saved in the Library, which has no live session
        (ai-private#176). Same events as expand().

        A new session gets the journey, the chip, and this work's discovery when
        the cache still holds it. Nothing is discovered or composed: an expand
        reads the discovery only to check its own answer, so without an entry
        those checks have less to go on and no other step runs. The new job's id
        is in WorkflowComplete, and its follow-up chips work with expand().

        ``itinerary`` is ``core.stored_journey.session_journey``'s valid copy.
        ``action_prompt`` reaches an agent's instruction, so the caller must send
        a chip it stored itself, never text from a browser (MYS-167).
        """
        job_id, chip_id = str(uuid.uuid4()), str(uuid.uuid4())
        chip = self._clamp_action_prompt(
            {"id": chip_id, "label": action_label, "action_prompt": " ".join(action_prompt.split())}
        )
        cache_key = self._versioned_key(
            self._discovery_cache_key(book_title, author, None, kind=_work_kind(work))
        )
        cached = await self._read_discovery_cache(
            cache_key, job_id, work, found_event="expand_stored_discovery_found"
        )
        state = {
            SessionStateKeys.BOOK_TITLE: book_title,
            SessionStateKeys.AUTHOR: author,
            SessionStateKeys.WORK_KIND: _work_kind(work),
            SessionStateKeys.FROM_STORED_JOURNEY: True,
            SessionStateKeys.FINAL_ITINERARY: itinerary,
            SessionStateKeys.LAST_SUGGESTIONS: [chip],
        }
        if cached is not None:
            regions = await self._guard_regions(
                cached.get("region_analysis") or {}, cached, job_id, _work_kind(work)
            )
            state.update(self._replayed_discovery(cached, regions))
        if request_source is not None:
            state[SessionStateKeys.REQUEST_SOURCE] = request_source.to_state()
        logger.info("expand_stored", job_id=job_id[:8], cached=cached is not None)
        try:
            await self._session_service.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id, state=state
            )
        except Exception as e:
            logger.error("session_create_failed", error=str(e), error_type=type(e).__name__)
            for ev in error_events(job_id, "Failed to initialize session", "SessionError"):
                yield ev
            return
        async with aclosing(
            self.expand(job_id, chip_id, action_label, chip["action_prompt"], user_id)
        ) as events:
            async for ev in events:
                yield ev

    async def recommend_books(
        self,
        job_id: str,
        action_id: str,
        action_label: str,
        action_prompt: str,
        user_id: str = "default",
    ) -> AsyncGenerator[DomainEvent, None]:
        """Recommend books based on the current book + destination itinerary.

        Requires a completed job_id (compose or local-atmosphere). Validates
        action_id against the stored book-recommendation chip id. Yields
        ProgressEvent → BookRecommendationsReady → WorkflowComplete.

        Args:
            job_id: Session ID from a completed compose/local-atmosphere call.
            action_id: ID of the 'Find books like this' chip.
            action_label: Human-readable chip label (for logging only).
            action_prompt: Unused for book recs; kept for interface symmetry with expand.
            user_id: User identifier (must match the original session).
        """
        # Concurrency guard (MYS-401), as in expand(): every admission
        # decision is made from one session snapshot fetched under the
        # per-job_id lock, with no read before the lock.
        error_message: Optional[str] = None
        error_kind: Optional[str] = None
        state: Optional[SessionStateAccessor] = None
        book_recommendation_count = 0
        lock_session = None

        try:
            async with self._get_session_lock(job_id):
                lock_session = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                if lock_session is None:
                    error_message = f"Job {job_id} not found."
                    error_kind = "JobNotFound"
                else:
                    state = SessionStateAccessor(lock_session.state)
                    if state.failed:
                        error_message = "Job is in a failed state."
                        error_kind = "JobFailed"
                    elif state.final_itinerary is None:
                        error_message = (
                            "Itinerary not yet composed. Run compose or "
                            "local-atmosphere first."
                        )
                        error_kind = "ItineraryNotReady"
                    else:
                        # Hard cap
                        book_recommendation_count = state.book_recommendation_count
                        if book_recommendation_count >= BOOK_RECOMMENDATION_HARD_CAP:
                            error_message = (
                                f"Book recommendation limit reached "
                                f"({BOOK_RECOMMENDATION_HARD_CAP} per "
                                f"session)."
                            )
                            error_kind = "BookRecommendationLimitReached"
                        else:
                            # The action_id must be the books chip id in
                            # this fresh snapshot.
                            stored_chip_id = state.book_recommendation_chip_id
                            if not stored_chip_id or action_id != stored_chip_id:
                                error_message = (
                                    "Invalid action_id. Use the 'Find "
                                    "books like this' chip id from the "
                                    "itinerary response."
                                )
                                error_kind = "InvalidActionId"
                            elif state.book_recs_in_progress:
                                error_message = (
                                    "A book recommendation request is "
                                    "already in progress for this "
                                    "session."
                                )
                                error_kind = "BookRecsInProgress"
                            else:
                                lock_event = Event(
                                    invocation_id="system",
                                    author="system",
                                    actions=EventActions(
                                        state_delta={
                                            SessionStateKeys.BOOK_RECS_IN_PROGRESS: True
                                        }
                                    ),
                                )
                                await self._session_service.append_event(
                                    lock_session, lock_event
                                )
        except Exception as e:
            # As in expand(): a session-backend error in the block above
            # ends as a client-safe SessionError, not a truncated stream.
            logger.error(
                "recommend_books_session_lookup_failed",
                job_id=job_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            error_message = "Failed to retrieve session"
            error_kind = "SessionError"

        if error_kind is not None:
            for ev in error_events(job_id, error_message, error_kind):
                yield ev
            return

        async def body() -> AsyncGenerator[DomainEvent, None]:
            yield ProgressEvent(
                phase=Phase.COMPOSITION,
                step="Finding books like this",
            )

            book_title = state.book_title
            author = state.author

            itinerary = state.final_itinerary or {}
            cities = [city["name"] for city in itinerary.get("cities", []) if city.get("name")]
            destinations = ", ".join(cities) or "unknown"

            book_context = state.book_context or {}
            themes_list = book_context.get("themes", [])
            themes = ", ".join(themes_list) if themes_list else "literary fiction"

            def guarded(answer: SessionStateAccessor, researcher_text: str) -> Optional[dict]:
                # Grounding guard: drop any formatter title that is not among
                # the researcher's candidates. With the schema floor of
                # REC_MIN_RESULTS, a thin research result gives fewer picks,
                # not an invented book. Fail-open (see the filter docstring).
                found = filter_grounded_recommendations(
                    extract_book_recommendations_from_state(answer), researcher_text
                )
                # ai-private#130: plain titles and cover names, no "source book".
                cleaned = clean_book_recommendations(found, book_title)
                # ai-private#167: a book tied to nothing goes when 3 others have a tie.
                return drop_untied_books(
                    cleaned, book_title, cities, themes_list, floor=getattr(self._config, "rec_min_results", 3)
                )

            cache_key = self._side_flow_key(
                "recommend_books",
                build_book_recommendation_prompt(
                    title_key(book_title), author_key(author), destinations
                ),
                themes,
            )
            langfuse_plugin = None
            rec_data = None
            saved = await self._read_side_flow_answer("recommend_books", cache_key, job_id)
            if saved is not None:
                active_session = await self._write_state(job_id, user_id, saved["state"])
                rec_data = guarded(
                    SessionStateAccessor(active_session.state), saved.get("researcher_text") or ""
                )
                if rec_data is not None and rec_data.get("recommendations"):
                    logger.info("recommend_books_cache_hit", job_id=job_id[:8])
                else:
                    rec_data = None
                    await self._drop_replayed_answer("recommend_books", saved, job_id, user_id)

            if rec_data is None:
                langfuse_plugin = self._create_langfuse_plugin()
                book_rec_wf = create_book_recommendation_workflow(
                    self._model,
                    google_search,
                    book_title=book_title,
                    author=author,
                    destinations=destinations,
                    themes=themes,
                )
                runner = self._build_runner(book_rec_wf, langfuse_plugin)

                prompt = build_book_recommendation_prompt(book_title, author, destinations)
                message = types.Content(
                    role="user", parts=[types.Part(text=prompt)]
                )

                # Capture the grounded researcher output so we can post-validate
                # the formatter's titles against it.
                capture = RunCapture()
                async for ev in pump_events(
                    runner,
                    user_id=user_id,
                    session_id=job_id,
                    message=message,
                    phase=Phase.COMPOSITION,
                    agent_steps=BOOK_RECOMMENDATION_AGENT_STEPS,
                    capture=capture,
                    capture_authors=("book_recommendation_researcher",),
                ):
                    yield ev

                # Re-fetch session after agent run
                refreshed = await self._session_service.get_session(
                    app_name=APP_NAME, user_id=user_id, session_id=job_id
                )
                active_session = refreshed if refreshed is not None else lock_session

                run_state = SessionStateAccessor(active_session.state)
                rec_data = guarded(run_state, capture.text_for("book_recommendation_researcher"))
                if rec_data is not None and rec_data.get("recommendations"):
                    await self._store_side_flow_answer(
                        "recommend_books", cache_key, job_id, capture,
                        "book_recommendation_researcher",
                        {SessionStateKeys.LAST_BOOK_RECOMMENDATIONS: run_state.last_book_recommendations},
                    )

            if rec_data is None:
                await self._clear_book_recs_lock(job_id, user_id)
                for ev in error_events(
                    job_id,
                    "Failed to extract book recommendations from agent response",
                    "ExtractionError",
                    phase=Phase.COMPOSITION,
                ):
                    yield ev
                return

            recommendations = rec_data.get("recommendations", [])
            floor = getattr(self._config, "rec_min_results", 3)
            if len(recommendations) < floor:
                logger.info(
                    "book_recommendations_below_floor",
                    count=len(recommendations),
                    floor=floor,
                )
            # LLM sometimes hallucinates Amazon image IDs. Strip them so BookCard
            # renders gracefully without a broken img tag; leave other valid URLs.
            for rec in recommendations:
                url: str = rec.get("image_url") or ""
                if url and "amazon" in url.lower():
                    rec["image_url"] = None
            new_count = book_recommendation_count + 1

            persist_event = Event(
                invocation_id="system",
                author="system",
                actions=EventActions(
                    state_delta={
                        SessionStateKeys.LAST_BOOK_RECOMMENDATIONS: rec_data,
                        SessionStateKeys.BOOK_RECOMMENDATION_COUNT: new_count,
                        SessionStateKeys.BOOK_RECS_IN_PROGRESS: False,
                    }
                ),
            )
            await self._session_service.append_event(active_session, persist_event)

            token_usage = (
                await collect_token_usage(langfuse_plugin)
                if langfuse_plugin is not None
                else None
            )

            logger.info(
                "book_recommendations_complete",
                job_id=job_id[:8],
                count=len(recommendations),
                book_recommendation_count=new_count,
            )

            yield BookRecommendationsReady(
                recommendations=recommendations,
                book_recommendation_count=new_count,
            )
            yield WorkflowComplete(job_id=job_id, token_usage=token_usage)

        async def timeout_cleanup() -> None:
            await self._clear_book_recs_lock(job_id, user_id)
            await self._mark_session_failed(job_id, user_id)

        spec = GuardSpec(
            flow_name="recommend_books",
            job_id=job_id,
            timeout_seconds=self._config.workflow_timeout,
            timeout_message=(
                f"Book recommendation timed out after {self._config.workflow_timeout}s"
            ),
            phase=Phase.COMPOSITION,
            on_timeout=timeout_cleanup,
            on_cancel=lambda: self._clear_book_recs_lock(job_id, user_id),
            on_error=lambda: self._clear_book_recs_lock(job_id, user_id),
            map_exception=lambda e: _map_phase_exception(
                "recommend_books", Phase.COMPOSITION, e
            ),
        )
        async for ev in run_guarded(body(), spec):
            yield ev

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

    async def _clear_expansion_lock(self, job_id: str, user_id: str) -> None:
        """Clear EXPANSION_IN_PROGRESS flag after error or cancellation."""
        try:
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            if session is not None:
                event = Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(
                        state_delta={SessionStateKeys.EXPANSION_IN_PROGRESS: False}
                    ),
                )
                await self._session_service.append_event(session, event)
        except Exception:
            logger.warning("clear_expansion_lock_error", job_id=job_id)

    async def _clear_book_recs_lock(self, job_id: str, user_id: str) -> None:
        """Clear BOOK_RECS_IN_PROGRESS flag after error or cancellation."""
        try:
            session = await self._session_service.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=job_id
            )
            if session is not None:
                event = Event(
                    invocation_id="system",
                    author="system",
                    actions=EventActions(
                        state_delta={SessionStateKeys.BOOK_RECS_IN_PROGRESS: False}
                    ),
                )
                await self._session_service.append_event(session, event)
        except Exception:
            logger.warning("clear_book_recs_lock_error", job_id=job_id)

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

"""The discover flow: research a book, film or series and name its regions.

``DiscoveryFlow`` is one part of ``core.executor.WorkflowExecutor``, which holds
the state and the shared helpers these methods call through ``self``.
"""

import asyncio
import copy
import hashlib
import uuid
from contextlib import aclosing
from typing import AsyncGenerator, Optional

from google.genai import types

from common.request_source import RequestSource
from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.saved_research import ResearchRun
from agents.work_prompts import screen_prompt_hash
from agents.prompts import preferences_block
from agents.orchestrator import create_book_to_place_discovery_workflow
from common.author_key import author_key
from common.title_key import title_key
from models.book import BookMetadata
from models.work import DEFAULT_WORK_KIND, WorkRef

from ..book_identity import (
    NOT_FOUND_MESSAGE,
    check_book_identity,
    mismatch_message,
)
from ..events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    JobStarted,
    MetadataReady,
    RegionsReady,
    NotCached,
    WorkflowError,
    WorkflowComplete,
)
from ..extraction import audit_discovery_grounding
from ..prompts import build_discovery_prompt
from ..guardrails.filming_places import name_filming_only_cities
from ..guardrails.cities_without_places import keep_regions_with_researched_places
from ..guardrails.own_places import keep_regions_with_places
from ..guardrails.region_cities import keep_discovered_cities
from ..guardrails.region_names import correct_region_names, name_film_regions_after_towns
from ..guardrails.screen_claims import SCREEN_WORK_KINDS
from ..guardrails.screen_regions import keep_evidenced_screen_regions
from ..research_places import build_places
from ..regions import enrich_region_analysis
from ..run_harness import (
    GuardSpec,
    RunCapture,
    collect_token_usage,
    error_events,
    pump_events,
    run_guarded,
)
from ..session_state import SessionStateAccessor, SessionStateKeys
from ..shared_runs import Seat

from .shared import APP_NAME, NO_REGIONS_MESSAGE, _map_phase_exception, _metadata_payload, _work_kind, logger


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


class DiscoveryFlow:
    """Discovery: the shared run, its cache, and the region guards."""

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

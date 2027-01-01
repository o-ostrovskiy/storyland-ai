"""The expand flow: add places to a journey, live or from the stored discovery.

``ExpansionFlow`` is one part of ``core.executor.WorkflowExecutor``, which holds
the state and the shared helpers these methods call through ``self``.
"""

import uuid
from contextlib import aclosing
from dataclasses import dataclass
from typing import AsyncGenerator, Optional

from google.genai import types

from common.request_source import RequestSource
from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.orchestrator import create_expansion_workflow
from google.adk.tools import google_search
from common.author_key import author_key
from common.title_key import title_key
from models.work import WorkRef

from ..events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    ExpansionReady,
    WorkflowComplete,
)
from ..extraction import (
    extract_expansion_from_state,
    refile_expansion_places,
    drop_off_trip_expansion_places,
    drop_places_in_other_countries,
    job_known_cities,
    validate_trip_itinerary,
    _matches_city_as_standalone_word,
)
from ..prompts import (
    build_expansion_prompt,
    NO_EXISTING_PLACES,
)
from ..run_harness import (
    GuardSpec,
    RunCapture,
    collect_token_usage,
    error_events,
    pump_events,
    run_guarded,
)
from ..session_state import SessionStateAccessor, SessionStateKeys

from .shared import APP_NAME, _map_phase_exception, _work_kind, logger


EXPANSION_AGENT_STEPS: dict[str, str] = {
    "expansion_researcher": "Searching for new places",
    "expansion_formatter": "Curating your additions",
}

SOFT_CHIP_CAP = 6
HARD_EXPANSION_CAP = 20


@dataclass(frozen=True)
class _ExpansionMerge:
    """An expansion after its guards, and the journey with its places in it."""

    expansion: dict
    parent_city: str
    # What the reader is shown. Places re-filed under another city are not here.
    places: list
    # None when the merged journey is not valid (MYS-401).
    itinerary: Optional[dict]


class ExpansionFlow:
    """Expand and expand_stored: the run, its guards, and the merge into the journey."""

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

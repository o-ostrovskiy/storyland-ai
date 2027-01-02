"""The compose flow: build the journey through the region the reader chose.

``CompositionFlow`` is one part of ``core.executor.WorkflowExecutor``, which holds
the state and the shared helpers these methods call through ``self``.
"""

import hashlib
from dataclasses import dataclass
from typing import AsyncGenerator, List, Optional

from google.genai import types

from common.request_source import RequestSource
from google.adk.errors import StaleSessionError
from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.composer_truncation import COMPOSER_ATTEMPTS, find_composer_truncation
from agents.orchestrator import create_book_to_place_composition_workflow
from common.author_key import author_key
from common.title_key import title_key
from models.work import DEFAULT_WORK_KIND
from services.research_store import work_id

from ..book_identity import NOT_FOUND_MESSAGE
from ..events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    ItineraryReady,
    WorkflowComplete,
)
from ..extraction import (
    discovery_payloads,
    extract_itinerary_from_response,
    validate_composer_envelope,
    _city_names,
    _drop_suggestions_naming_removed_cities,
)
from ..prompts import build_composition_prompt
from ..guardrails.cities_without_places import passing_line
from ..guardrails.screen_claims import SCREEN_WORK_KINDS
from ..route_backfill import with_gateway_towns
from ..regions import (
    enrich_region_analysis,
    get_valid_region_ids,
    validate_region_selection,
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
from ..source_links import attach_source_links, keep_sourced_linked_stops

from .shared import APP_NAME, NO_REGIONS_MESSAGE, _map_phase_exception, logger


@dataclass
class _ComposerOutcome:
    """The last item _run_composer yields: never a stream event."""

    langfuse_plugin: object
    result: Optional[tuple]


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


class CompositionFlow:
    """Compose: the composer run, its cache, and the checks on its journey."""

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

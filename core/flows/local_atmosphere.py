"""The local atmosphere ("near me") flow: an outing near the reader in a book's mood.

``LocalAtmosphereFlow`` is one part of ``core.executor.WorkflowExecutor``, which
holds the state and the shared helpers this method calls through ``self``.
"""

import uuid
from typing import AsyncGenerator, Optional

from google.genai import types

from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.prompts import preferences_block
from agents.orchestrator import create_local_atmosphere_workflow
from common.author_key import author_key
from common.place_text import place_for_prompt
from common.title_key import title_key
from models.book import BookMetadata
from models.work import WorkRef

from ..events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    JobStarted,
    MetadataReady,
    ItineraryReady,
    WorkflowComplete,
)
from ..extraction import (
    extract_itinerary_from_response,
    validate_composer_envelope,
)
from ..prompts import build_local_atmosphere_prompt
from ..run_harness import (
    GuardSpec,
    RunCapture,
    collect_token_usage,
    error_events,
    pump_events,
    run_guarded,
)
from ..session_state import SessionStateAccessor, SessionStateKeys

from .shared import APP_NAME, _map_phase_exception, _metadata_payload, _work_kind, logger


# Agent name -> human-readable progress descriptions for the local-atmosphere flow
LOCAL_ATMOSPHERE_AGENT_STEPS: dict[str, str] = {
    "book_context_researcher": "Researching book mood and themes",
    "book_context_formatter": "Capturing book atmosphere",
    "local_atmosphere_researcher": "Finding atmospheric places near you",
    "local_atmosphere_formatter": "Composing your local outing",
}


class LocalAtmosphereFlow:
    """Local atmosphere: one run from a book and a location to an outing."""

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

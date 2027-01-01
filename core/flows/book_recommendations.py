"""The book recommendations flow: books to read next, tied to the journey.

``BookRecommendationFlow`` is one part of ``core.executor.WorkflowExecutor``,
which holds the state and the shared helpers these methods call through ``self``.
"""

from typing import AsyncGenerator, Optional

from google.genai import types

from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.book_recommendation_agent import clean_book_recommendations
from agents.book_ties import drop_untied_books
from agents.orchestrator import create_book_recommendation_workflow
from google.adk.tools import google_search
from common.author_key import author_key
from common.title_key import title_key

from ..events import (
    DomainEvent,
    Phase,
    ProgressEvent,
    BookRecommendationsReady,
    WorkflowComplete,
)
from ..extraction import (
    extract_book_recommendations_from_state,
    filter_grounded_recommendations,
)
from ..prompts import build_book_recommendation_prompt
from ..run_harness import (
    GuardSpec,
    RunCapture,
    collect_token_usage,
    error_events,
    pump_events,
    run_guarded,
)
from ..session_state import SessionStateAccessor, SessionStateKeys

from .shared import APP_NAME, _map_phase_exception, logger


BOOK_RECOMMENDATION_HARD_CAP = 5


BOOK_RECOMMENDATION_AGENT_STEPS: dict[str, str] = {
    "book_recommendation_researcher": "Searching for book recommendations",
    "book_recommendation_formatter": "Curating your book picks",
}


class BookRecommendationFlow:
    """Book recommendations: the run, its grounding filter, and its lock."""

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

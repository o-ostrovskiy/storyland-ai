"""
Typed session state access.

Wraps the ADK session.state dict with typed properties, eliminating
magic string key access scattered across the codebase.
"""

import json
from typing import Optional, List

from common.request_source import STATE_KEY as REQUEST_SOURCE_STATE_KEY


class SessionStateKeys:
    """Constants for all session state keys used by agents and orchestration."""

    BOOK_TITLE = "book_title"
    AUTHOR = "author"
    # Kind of work the journey starts from: "book" | "film" | "series" (ADR #31).
    # Sessions created before it was written read back as "book".
    WORK_KIND = "work_kind"
    BOOK_METADATA = "book_metadata"
    BOOK_CONTEXT = "book_context"
    READER_PROFILE = "reader_profile"
    CITY_DISCOVERY = "city_discovery"
    LANDMARK_DISCOVERY = "landmark_discovery"
    AUTHOR_SITES = "author_sites"
    REGION_ANALYSIS = "region_analysis"
    SELECTED_REGIONS = "selected_regions"
    FINAL_ITINERARY = "final_itinerary"
    COMPOSER_ENVELOPE = "composer_envelope"
    LAST_SUGGESTIONS = "last_suggestions"
    EXPANSIONS = "expansions"
    EXPANSION_COUNT = "expansion_count"
    EXPANSION_IN_PROGRESS = "expansion_in_progress"
    LAST_EXPANSION = "last_expansion"
    LAST_BOOK_RECOMMENDATIONS = "last_book_recommendations"
    LAST_PLACE_TO_BOOK = "last_place_to_book"
    BOOK_RECOMMENDATION_COUNT = "book_recommendation_count"
    BOOK_RECS_IN_PROGRESS = "book_recs_in_progress"
    BOOK_RECOMMENDATION_CHIP_ID = "book_recommendation_chip_id"
    BOOK_RECOMMENDATION_CHIP = "book_recommendation_chip"
    # Discovery payload keys whose researcher never called google_search on
    # this run (MYS-816). Written by discover(), read by grounding_research_text.
    UNVERIFIED_DISCOVERY = "unverified_discovery"
    # Researcher name -> "live" | "reused" | "unsearched" for a fresh discovery
    # (ADR #52). The eval runners read it, so a run on saved research never
    # reads as a test of research. A Discovery cache hit does not carry it.
    RESEARCH_SOURCE = "research_source"
    USER_PREFERENCES = "user:preferences"
    USER_LOCATION = "user_location"
    JOB_FAILED = "job_failed"
    # Where the run came from (common/request_source.py): only MCP-started jobs
    # carry it; the Langfuse plugin turns it into trace tags/metadata.
    REQUEST_SOURCE = REQUEST_SOURCE_STATE_KEY
    # Set by discover() when the book-identity guard rejects the run (the
    # search researched a different work, or none). compose() refuses such a
    # job even after JOB_FAILED is cleared (ai#317). Value: the BookNotFound
    # error payload.
    BOOK_IDENTITY_REJECTED = "book_identity_rejected"
    # The discover() cache key (unversioned) this job was discovered under.
    # compose() builds its own cache key from it (ADR #40); a session that
    # predates it has none and simply composes fresh.
    DISCOVERY_CACHE_KEY = "discovery_cache_key"
    # True on a job that expand_stored() made from a saved journey (ai-private#176).
    FROM_STORED_JOURNEY = "from_stored_journey"


class SessionStateAccessor:
    """Typed, READ-ONLY wrapper around session.state dict.

    Usage:
        state = SessionStateAccessor(session.state)
        metadata = state.book_metadata  # typed access, no magic strings

    Do not add a setter (MYS-172). ADK does not persist an in-place mutation
    of ``session.state`` (``state[key] = value``) across ``get_session()``, so
    a setter here would be a silent no-op. Write state at the call site with
    ``session_service.append_event(session,
    Event(actions=EventActions(state_delta={...})))``.
    """

    def __init__(self, state: dict):
        self._state = state

    @property
    def book_metadata(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.BOOK_METADATA)

    @property
    def region_analysis(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.REGION_ANALYSIS)

    @property
    def regions(self) -> List[dict]:
        ra = self.region_analysis or {}
        return ra.get("regions", [])

    @property
    def analysis_note(self) -> str:
        ra = self.region_analysis or {}
        return ra.get("analysis_note", "")

    @property
    def selected_regions(self) -> List[dict]:
        return self._state.get(SessionStateKeys.SELECTED_REGIONS, [])

    @property
    def final_itinerary(self) -> Optional[object]:
        return self._state.get(SessionStateKeys.FINAL_ITINERARY)

    @property
    def user_preferences(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.USER_PREFERENCES)

    @property
    def failed(self) -> bool:
        return bool(self._state.get(SessionStateKeys.JOB_FAILED))

    @property
    def book_identity_rejection(self) -> Optional[dict]:
        value = self._state.get(SessionStateKeys.BOOK_IDENTITY_REJECTED)
        return value if isinstance(value, dict) else None

    @property
    def book_title(self) -> str:
        bm = self.book_metadata or {}
        return bm.get("book_title", "") or self._state.get(SessionStateKeys.BOOK_TITLE, "")

    @property
    def author(self) -> str:
        bm = self.book_metadata or {}
        return bm.get("author", "") or self._state.get(SessionStateKeys.AUTHOR, "")

    @property
    def work_kind(self) -> str:
        """Kind of work this journey starts from; ``"book"`` when unset."""
        return self._state.get(SessionStateKeys.WORK_KIND) or "book"

    @property
    def discovery_cache_key(self) -> Optional[str]:
        value = self._state.get(SessionStateKeys.DISCOVERY_CACHE_KEY)
        return value if isinstance(value, str) and value else None

    @property
    def from_stored_journey(self) -> bool:
        return self._state.get(SessionStateKeys.FROM_STORED_JOURNEY) is True

    @property
    def composer_envelope(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.COMPOSER_ENVELOPE)

    @property
    def last_suggestions(self) -> List[dict]:
        return self._state.get(SessionStateKeys.LAST_SUGGESTIONS, [])

    @property
    def expansions(self) -> List[dict]:
        return self._state.get(SessionStateKeys.EXPANSIONS, [])

    @property
    def expansion_count(self) -> int:
        return int(self._state.get(SessionStateKeys.EXPANSION_COUNT, 0))

    @property
    def expansion_in_progress(self) -> bool:
        return bool(self._state.get(SessionStateKeys.EXPANSION_IN_PROGRESS, False))

    @property
    def last_expansion(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.LAST_EXPANSION)

    @property
    def book_context(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.BOOK_CONTEXT)

    @property
    def city_discovery(self) -> Optional[object]:
        return self._state.get(SessionStateKeys.CITY_DISCOVERY)

    @property
    def landmark_discovery(self) -> Optional[object]:
        return self._state.get(SessionStateKeys.LANDMARK_DISCOVERY)

    @property
    def author_sites(self) -> Optional[object]:
        return self._state.get(SessionStateKeys.AUTHOR_SITES)

    @property
    def unverified_discovery(self) -> List[str]:
        """Discovery payload keys produced without a search (MYS-816)."""
        value = self._state.get(SessionStateKeys.UNVERIFIED_DISCOVERY)
        return value if isinstance(value, list) else []

    @property
    def research_source(self) -> dict:
        """How each researcher's findings were obtained (ADR #52); {} if unrecorded."""
        value = self._state.get(SessionStateKeys.RESEARCH_SOURCE)
        return value if isinstance(value, dict) else {}

    @property
    def discovery_verification_ran(self) -> bool:
        """Did the fail-closed pass write a verdict for this run (MYS-816)?

        ``unverified_discovery`` returns ``[]`` for two opposite states: the
        pass ran and cleared every researcher, and the pass never ran (an
        early error, an old cache entry). Both make
        ``all_discovery_unverified`` False. The presence of the key tells them
        apart: the executor always writes it, also as an empty list. An empty
        list is a verdict; a missing key is silence.
        """
        return isinstance(
            self._state.get(SessionStateKeys.UNVERIFIED_DISCOVERY), list
        )

    def _discovery_payloads(self) -> List[tuple]:
        """The (key, value) discovery payloads that are actually present."""
        return [
            (key, value)
            for key, value in (
                (SessionStateKeys.BOOK_CONTEXT, self.book_context),
                (SessionStateKeys.CITY_DISCOVERY, self.city_discovery),
                (SessionStateKeys.LANDMARK_DISCOVERY, self.landmark_discovery),
                (SessionStateKeys.AUTHOR_SITES, self.author_sites),
            )
            if value
        ]

    @property
    def present_discovery_keys(self) -> frozenset:
        """The discovery payload keys this run produced.

        A payload's existence is the only proof downstream that its researcher
        ran. The enforcement path uses it to tell "the researcher did not run"
        from "it ran and left no search receipt" (MYS-816).
        """
        return frozenset(key for key, _ in self._discovery_payloads())

    @property
    def all_discovery_unverified(self) -> bool:
        """True when no present discovery payload is usable as evidence (MYS-816).

        ``grounding_research_text`` is "" both when no discovery ran (the
        local-atmosphere path) and when every researcher skipped
        ``google_search``. The downstream guard fails open on an empty
        haystack, which is right for the first case and wrong for the second.
        Callers pass this flag to ``downgrade_ungrounded_match_types`` so the
        second case fails closed.

        The exact rule: at least one discovery payload is non-empty, and every
        non-empty one came from a researcher with no search receipt. An empty
        payload counts as absent. So a run where three researchers returned
        nothing and the fourth answered from memory demotes the whole
        itinerary. That is intended: the haystack of that run is empty, and
        without the flag every literal claim would survive on no evidence.
        Pinned by ``test_a_single_unverified_payload_still_disqualifies``.

        False when no discovery ran, and also when the fail-closed pass never
        ran. This property cannot tell those two apart; read
        ``discovery_verification_ran`` before treating False as "everything
        checked out".
        """
        present = self._discovery_payloads()
        if not present:
            return False
        skip = set(self.unverified_discovery)
        return all(key in skip for key, _ in present)

    @property
    def grounding_research_text(self) -> str:
        """Concatenate the grounded discovery research into one text blob.

        Joins the book-context, city, landmark and author-site discovery
        outputs into one string, so itinerary claims can be checked against
        what the research found. Returns "" when there is no discovery
        research (the local-atmosphere path); callers then leave labels
        unchanged.

        Payloads whose researcher never searched are excluded (MYS-816). A
        researcher that skips ``google_search`` still names places from model
        memory, and those names are not evidence. A composer stop that traces
        only to such a payload is demoted to the weakest claim. The composer
        still sees those payloads, because they are often correct; they just
        cannot back a literal/historical claim.
        """
        skip = set(self.unverified_discovery)
        parts: List[str] = []
        for key, value in self._discovery_payloads():
            if key in skip:
                continue
            if isinstance(value, str):
                parts.append(value)
            else:
                try:
                    parts.append(json.dumps(value, ensure_ascii=False, default=str))
                except (TypeError, ValueError):
                    parts.append(str(value))
        return "\n".join(parts)

    @property
    def last_book_recommendations(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.LAST_BOOK_RECOMMENDATIONS)

    @property
    def last_place_to_book(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.LAST_PLACE_TO_BOOK)

    @property
    def book_recommendation_count(self) -> int:
        return int(self._state.get(SessionStateKeys.BOOK_RECOMMENDATION_COUNT, 0))

    @property
    def book_recs_in_progress(self) -> bool:
        return bool(self._state.get(SessionStateKeys.BOOK_RECS_IN_PROGRESS, False))

    @property
    def book_recommendation_chip_id(self) -> Optional[str]:
        return self._state.get(SessionStateKeys.BOOK_RECOMMENDATION_CHIP_ID)

    @property
    def book_recommendation_chip(self) -> Optional[dict]:
        return self._state.get(SessionStateKeys.BOOK_RECOMMENDATION_CHIP)

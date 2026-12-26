"""
API request and response models.

Defines Pydantic models for:
- HTTP request bodies (DiscoverRequest, ComposeRequest)
- SSE event payloads (progress, metadata, regions, itinerary, error, done)
- REST response bodies (HealthResponse, JobStatusResponse)
"""

from enum import Enum
from typing import Optional, List, Literal

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from common.label_text import clean_author, clean_title
from common.place_text import place_for_prompt
from core.stored_journey import session_journey
from core.wikidata import is_qid
from models.urls import https_only
from models.work import WorkKind, WorkRef


# Request Models

# Input-size bounds: reject oversized payloads with a 422 BEFORE any prompt is
# built or Gemini is called (cost + prompt-injection-surface guard). 200 matches
# the existing UserLocation.label / ExpandRequest caps.
MAX_TITLE_LENGTH = 200
MAX_AUTHOR_LENGTH = 200
MAX_PREFERENCES_KEYS = 30
MAX_PREFERENCE_KEY_LENGTH = 100
MAX_PREFERENCE_VALUE_LENGTH = 500


def _bound_preferences(value):
    """Bound the free-form preferences dict (key count + per-key/value length)."""
    if value is None:
        return value
    if len(value) > MAX_PREFERENCES_KEYS:
        raise ValueError(
            f"preferences may contain at most {MAX_PREFERENCES_KEYS} keys"
        )
    for key, val in value.items():
        if not isinstance(key, str) or len(key) > MAX_PREFERENCE_KEY_LENGTH:
            raise ValueError(
                "preferences keys must be strings of at most "
                f"{MAX_PREFERENCE_KEY_LENGTH} characters"
            )
        if len(str(val)) > MAX_PREFERENCE_VALUE_LENGTH:
            raise ValueError(
                f"preferences values must be at most {MAX_PREFERENCE_VALUE_LENGTH} characters"
            )
    return value


# Curated mood/vibe set mirrored from the gateway (storyland-services). The
# gateway already validates + normalizes before forwarding, but we re-validate
# here so the AI service never trusts an unbounded value into the discovery
# prompt (defense in depth). Canonical form is lower-case; "slow-burn" keeps its
# hyphen. Absent ⇒ today's behavior exactly; an unrecognized value is a 422.
ALLOWED_VIBES = frozenset(
    {"cozy", "melancholic", "adventurous", "slow-burn", "atmospheric", "hopeful"}
)


def _validate_vibe(value):
    """Normalize + validate an optional mood/vibe token.

    Returns the canonical lower-case token, or None when absent/blank. Raises
    ValueError (→ 422) for a non-string or an out-of-set value so an unknown
    vibe is never silently dropped into the prompt.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("vibe must be a string")
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized not in ALLOWED_VIBES:
        allowed = ", ".join(sorted(ALLOWED_VIBES))
        raise ValueError(f"vibe must be one of: {allowed}")
    return normalized


# Bounds for the optional imported-reading-history taste signal (StoryGraph /
# Goodreads CSV import, PR1). The gateway (storyland-services) already parses +
# bounds it, but the AI service re-bounds here so an unbounded history can never
# inflate the discovery prompt (cost + prompt-injection surface). We TRUNCATE
# rather than 422: a large legitimate reading history is normal input, not an
# attack, and rejecting it would needlessly fail discovery.
MAX_TASTE_TITLES = 20
MAX_TASTE_MOODS = 12
MAX_TASTE_STRING_LENGTH = 200


def _bound_taste_context(value):
    """Normalize + bound an optional ``{"titles": [...], "moods": [...]}`` block.

    Strings are stripped and length-capped; blanks dropped; each list is
    de-duplicated case-insensitively (first occurrence wins, order preserved)
    and truncated to its cap. Returns a normalized dict, or None when
    absent/empty so the prompt + cache key stay byte-identical to a no-taste
    request. Raises ValueError (→ 422) only for a structurally wrong type.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("taste_context must be an object")

    def _clean(items, cap):
        if items is None:
            return []
        if not isinstance(items, (list, tuple)):
            raise ValueError("taste_context titles/moods must be lists")
        out, seen = [], set()
        for item in items:
            if not isinstance(item, str):
                continue
            normalized = item.strip()[:MAX_TASTE_STRING_LENGTH].strip()
            if not normalized:
                continue
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(normalized)
            if len(out) >= cap:
                break
        return out

    titles = _clean(value.get("titles"), MAX_TASTE_TITLES)
    moods = _clean(value.get("moods"), MAX_TASTE_MOODS)
    if not titles and not moods:
        return None
    result = {}
    if titles:
        result["titles"] = titles
    if moods:
        result["moods"] = moods
    return result


def _mirror_work_into_book_fields(data):
    """Let a request name its work with ``work`` instead of the book fields.

    Runs before field validation. When ``work`` is present and ``book_title`` /
    ``author`` are absent, they are filled from ``work.title`` / ``work.creator``
    so every downstream reader of the book fields keeps working unchanged (the
    book fields stay on the wire, ADR #31). When both are sent they must name
    the same work: a silent pick between two different titles would research
    the wrong one. Without ``work`` the data passes through untouched, so a
    book-only request validates exactly as before.
    """
    if not isinstance(data, dict):
        return data
    work = data.get("work")
    if work is None:
        return data
    if isinstance(work, WorkRef):
        title, creator = work.title, work.creator
    elif isinstance(work, dict):
        title, creator = work.get("title"), work.get("creator")
    else:
        return data  # field validation reports the wrong type
    if not isinstance(title, str) or not isinstance(creator, str):
        return data  # field validation reports the missing/invalid member
    data = dict(data)
    for field_name, value in (("book_title", title), ("author", creator)):
        sent = data.get(field_name)
        if sent is None:
            data[field_name] = value
        elif (
            isinstance(sent, str)
            and sent.strip().casefold() != value.strip().casefold()
        ):
            raise ValueError(
                f"{field_name} and work must name the same work when both are sent"
            )
    return data


class DiscoverRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/discover."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "book_title": "1984",
                    "author": "George Orwell",
                },
                {
                    "book_title": "Pride and Prejudice",
                    "author": "Jane Austen",
                    "preferences": {"budget": "luxury", "preferred_pace": "relaxed"},
                },
            ]
        }
    }

    book_title: str = Field(
        min_length=1, max_length=MAX_TITLE_LENGTH, description="Title of the book"
    )
    author: str = Field(
        min_length=1, max_length=MAX_AUTHOR_LENGTH, description="Author name (required)"
    )
    work: Optional[WorkRef] = Field(
        default=None,
        description=(
            "Optional work the journey starts from (book, film or series). "
            "Absent ⇒ book_title + author, kind=book, unchanged behavior."
        ),
    )
    preferences: Optional[dict] = Field(
        default=None, description="User travel preferences"
    )
    vibe: Optional[str] = Field(
        default=None,
        description=(
            "Optional explicit mood/vibe to bias discovery toward (curated set: "
            "cozy, melancholic, adventurous, slow-burn, atmospheric, hopeful). "
            "Absent ⇒ unchanged behavior."
        ),
    )
    taste_context: Optional[dict] = Field(
        default=None,
        description=(
            "Optional imported reading-history taste signal "
            '({"titles": [...], "moods": [...]}) used to bias discovery toward '
            "grounded places that resonate with the reader's demonstrated taste. "
            "Bounded + de-duplicated server-side; absent ⇒ unchanged behavior."
        ),
    )
    cache_only: bool = Field(
        default=False,
        description=(
            "Answer from the discovery cache or not at all. A hit streams like any "
            "cached answer; a miss streams one `not_cached` event, creates no job "
            "and calls no model."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def mirror_work(cls, data):
        """Fill the book fields from ``work`` when only ``work`` is sent."""
        return _mirror_work_into_book_fields(data)

    @property
    def work_ref(self) -> WorkRef:
        """The request's work; a book-only request is ``kind="book"``."""
        if self.work is not None:
            return self.work
        return WorkRef(kind="book", title=self.book_title, creator=self.author)

    @field_validator("book_title")
    @classmethod
    def validate_book_title(cls, value: str) -> str:
        """One clean line (``common.label_text``), and never an empty one."""
        normalized = clean_title(value)
        if not normalized:
            raise ValueError("book_title must not be empty")
        return normalized

    @field_validator("author")
    @classmethod
    def validate_author(cls, value: str) -> str:
        """One clean line (``common.label_text``), and never an empty one."""
        normalized = clean_author(value)
        if not normalized:
            raise ValueError("author must not be empty")
        return normalized

    @field_validator("preferences")
    @classmethod
    def validate_preferences(cls, value):
        """Bound preferences size before it flows into the prompt."""
        return _bound_preferences(value)

    @field_validator("vibe")
    @classmethod
    def validate_vibe(cls, value):
        """Validate/normalize the optional mood/vibe token before the prompt."""
        return _validate_vibe(value)

    @field_validator("taste_context")
    @classmethod
    def validate_taste_context(cls, value):
        """Normalize + bound the optional imported taste signal before the prompt."""
        return _bound_taste_context(value)


class ComposeRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/{job_id}/compose."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"region_ids": [1]},
                {"region_ids": [1, 2]},
            ]
        }
    }

    region_ids: List[int] = Field(
        min_length=1,
        description="Selected region IDs from the discover response",
    )


class ExpandRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/{job_id}/expand."""

    action_id: str = Field(
        min_length=1,
        description="ID of the suggestion chip that was clicked (server-issued uuid4)",
    )
    action_label: str = Field(
        min_length=1,
        max_length=100,
        description="Human-readable chip label (for logging only)",
    )
    action_prompt: str = Field(
        min_length=1,
        max_length=500,
        description="Expansion instruction carried by the chip",
    )


class StoredChip(BaseModel):
    """A suggestion chip as the gateway stored it with the journey."""

    label: str = Field(min_length=1, max_length=100, description="Chip label, shown in the progress step")
    action_prompt: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "The chip's instruction. It reaches an agent, so the gateway sends the text IT "
            "stored with the journey, never what the browser sent (MYS-167)"
        ),
    )

    @field_validator("label", "action_prompt")
    @classmethod
    def one_line(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("must not be blank")
        return normalized


class ExpandStoredRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/expand-stored (internal: gateway → AI).

    ai-private#176: "Add new places" on a journey opened from the Library, which has
    no live discovery session. Caller: storyland-services (services#525).
    """

    book_title: str = Field(min_length=1, max_length=MAX_TITLE_LENGTH, description="Title of the book")
    author: str = Field(min_length=1, max_length=MAX_AUTHOR_LENGTH, description="Author name (required)")
    work: Optional[WorkRef] = Field(
        default=None,
        description="Optional work (book, film or series). Absent ⇒ book_title + author, kind=book.",
    )
    itinerary: dict = Field(description="The stored journey: {cities: [{name, country, stops: [{name, …}]}], …}")
    chip: StoredChip

    @model_validator(mode="before")
    @classmethod
    def mirror_work(cls, data):
        """Fill the book fields from ``work`` when only ``work`` is sent."""
        return _mirror_work_into_book_fields(data)

    @property
    def work_ref(self) -> WorkRef:
        """The request's work; a book-only request is ``kind="book"``."""
        return self.work or WorkRef(kind="book", title=self.book_title, creator=self.author)

    @field_validator("book_title")
    @classmethod
    def validate_book_title(cls, value: str) -> str:
        normalized = clean_title(value)
        if not normalized:
            raise ValueError("book_title must not be empty")
        return normalized

    @field_validator("author")
    @classmethod
    def validate_author(cls, value: str) -> str:
        normalized = clean_author(value)
        if not normalized:
            raise ValueError("author must not be empty")
        return normalized

    @field_validator("itinerary")
    @classmethod
    def usable_journey(cls, value: dict) -> dict:
        """The copy an expand works on; a journey it cannot use is a 422, before anything is spent."""
        return session_journey(value)


class RecommendBooksRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/{job_id}/recommend-books."""

    action_id: str = Field(
        min_length=1,
        description="ID of the 'Find books like this' chip (server-issued uuid4)",
    )
    action_label: str = Field(
        min_length=1,
        max_length=100,
        description="Human-readable chip label (for logging only)",
    )
    action_prompt: str = Field(
        default="",
        max_length=500,
        description="Unused for book recommendations; kept for interface symmetry with expand",
    )


class PlaceToBookRequest(BaseModel):
    """Request body for POST /api/v1/place-to-book (internal: gateway → AI).

    Reverse-discovery input: a free-text destination resolved to grounded,
    literal/vibe-labelled book candidates. The gateway (storyland-services)
    calls this endpoint, then runs the authoritative Google Books existence
    check on each returned candidate.
    """

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"place": "Lisbon"},
                {"place": "the Scottish Highlands"},
            ]
        }
    }

    place: str = Field(
        min_length=1,
        max_length=120,
        description="Free-text destination (e.g. 'Lisbon', 'Tokyo, Japan')",
    )
    cache_only: bool = Field(
        default=False,
        description=(
            "Answer from the place cache or not at all. A miss returns "
            "`cached: false` with no candidates and calls no model."
        ),
    )
    place_qid: Optional[str] = Field(
        default=None,
        description=(
            "The place's Wikidata id (e.g. 'Q597') when the gateway's place check "
            "already found it, so it is not looked up again. A value that is not a "
            "well-formed id counts as missing."
        ),
    )

    @field_validator("place_qid", mode="before")
    @classmethod
    def drop_malformed_place_qid(cls, value: object) -> Optional[str]:
        """The id only saves a lookup, so a bad one never refuses the request."""
        return value if is_qid(value) else None

    @field_validator("place")
    @classmethod
    def validate_place(cls, value: str) -> str:
        """Require a non-empty, non-whitespace place string."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("place must not be empty")
        return normalized


class UserLocation(BaseModel):
    """User's current location for the local-atmosphere flow."""

    lat: float = Field(ge=-90, le=90, description="Latitude in decimal degrees")
    lng: float = Field(ge=-180, le=180, description="Longitude in decimal degrees")
    label: str = Field(
        min_length=1,
        max_length=200,
        description="Human-readable location (e.g., 'New York, NY 10013')",
    )

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        """Cleaned like a typed place (``common.place_text``, ai-private#174): it is quoted in the prompts."""
        normalized = place_for_prompt(value)
        if not normalized:
            raise ValueError("label must not be empty")
        return normalized


class LocalAtmosphereRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/local-atmosphere.

    Single-phase flow: caller supplies a book and a current location, the
    workflow returns a TripItinerary of nearby places that match the book's
    atmosphere — no region selection step.
    """

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "book_title": "Wuthering Heights",
                    "author": "Emily Brontë",
                    "user_location": {
                        "lat": 40.7128,
                        "lng": -74.0060,
                        "label": "New York, NY 10013",
                    },
                    "radius_km": 80,
                    "preferences": {
                        "budget": "moderate",
                        "preferred_pace": "relaxed",
                    },
                },
            ]
        }
    }

    book_title: str = Field(
        min_length=1, max_length=MAX_TITLE_LENGTH, description="Title of the book"
    )
    author: str = Field(
        min_length=1, max_length=MAX_AUTHOR_LENGTH, description="Author name (required)"
    )
    work: Optional[WorkRef] = Field(
        default=None,
        description=(
            "Optional work the journey starts from (book, film or series). "
            "Absent ⇒ book_title + author, kind=book, unchanged behavior."
        ),
    )
    user_location: UserLocation = Field(description="User's current location")
    radius_km: int = Field(
        default=80,
        ge=10,
        le=200,
        description="Search radius in km from the user's location",
    )
    preferences: Optional[dict] = Field(
        default=None, description="User travel preferences"
    )

    @model_validator(mode="before")
    @classmethod
    def mirror_work(cls, data):
        """Fill the book fields from ``work`` when only ``work`` is sent."""
        return _mirror_work_into_book_fields(data)

    @property
    def work_ref(self) -> WorkRef:
        """The request's work; a book-only request is ``kind="book"``."""
        if self.work is not None:
            return self.work
        return WorkRef(kind="book", title=self.book_title, creator=self.author)

    @field_validator("book_title")
    @classmethod
    def validate_book_title(cls, value: str) -> str:
        normalized = clean_title(value)
        if not normalized:
            raise ValueError("book_title must not be empty")
        return normalized

    @field_validator("author")
    @classmethod
    def validate_author(cls, value: str) -> str:
        normalized = clean_author(value)
        if not normalized:
            raise ValueError("author must not be empty")
        return normalized

    @field_validator("preferences")
    @classmethod
    def validate_preferences(cls, value):
        return _bound_preferences(value)


# SSE Event Models


class SSEProgressEvent(BaseModel):
    """Progress update during workflow execution."""

    event: Literal["progress"] = "progress"
    phase: int = Field(description="Current phase (1, 2, or 3)")
    step: str = Field(description="Current step description")
    detail: Optional[str] = Field(
        default=None, description="Additional detail"
    )


class SSEStartedEvent(BaseModel):
    """Job has been registered with a session and has a stable job_id.

    Emitted as early as possible so a client whose SSE connection drops mid-run
    can recover the job via GET /itinerary/{job_id}/status.
    """

    event: Literal["started"] = "started"
    job_id: str


class SSEMetadataEvent(BaseModel):
    """Work metadata confirmed from the upstream service (book unless ``kind`` says otherwise)."""

    event: Literal["metadata"] = "metadata"
    book_title: str
    author: str
    description: Optional[str] = None
    published_date: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    image_url: Optional[str] = None
    kind: Optional[WorkKind] = Field(
        default=None,
        description="Kind of work (film/series). Absent on the wire ⇒ book.",
    )
    creator: Optional[str] = Field(
        default=None,
        description="Director (film) or creator (series). Absent ⇒ book; see author.",
    )

    @model_serializer(mode="wrap")
    def _omit_absent_work_fields(self, handler: SerializerFunctionWrapHandler):
        """Keep a book's metadata event byte-identical to the pre-work contract.

        ``kind`` / ``creator`` are only serialized when set (a film or series);
        a book event carries exactly the fields it always did, so fe, be and
        ios parse it unchanged.
        """
        data = handler(self)
        for key in ("kind", "creator"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @field_validator("image_url", mode="before")
    @classmethod
    def _image_url_https_only(cls, value):
        return https_only(value)


class SSERegionsEvent(BaseModel):
    """Region analysis results for user selection."""

    event: Literal["regions"] = "regions"
    job_id: str = Field(description="Job ID for the compose endpoint")
    regions: List[dict] = Field(description="Region options from RegionAnalysis")
    analysis_note: str = Field(default="")
    cached: bool = Field(
        default=False,
        description=(
            "True when this request searched nothing (the regions came from the "
            "cache, or from another reader's run for the same book); false after "
            "a run of its own"
        ),
    )


class SSENotCachedEvent(BaseModel):
    """The only event of a ``cache_only`` discover that found nothing cached.

    There is no ``started`` before it and no ``done`` after it: no job exists.
    """

    event: Literal["not_cached"] = "not_cached"


class SSEItineraryEvent(BaseModel):
    """Final itinerary result."""

    event: Literal["itinerary"] = "itinerary"
    itinerary: dict = Field(description="TripItinerary as dict")
    suggestions: List[dict] = Field(
        default_factory=list,
        description="Contextual suggestion chips for follow-up expansions",
    )
    book_recommendation_chip: Optional[dict] = Field(
        default=None,
        description="Server-stamped 'Find books like this' chip (separate from expansion chips)",
    )


class SSEExpansionEvent(BaseModel):
    """Expansion result: new places added to an existing city."""

    event: Literal["expansion"] = "expansion"
    parent_city: str = Field(description="City where new places were added")
    places: List[dict] = Field(description="New CityStop entries")
    suggestions: List[dict] = Field(
        default_factory=list,
        description="Fresh contextual suggestion chips",
    )
    book_recommendation_chip: Optional[dict] = Field(
        default=None,
        description="Server-stamped 'Find books like this' chip (separate from expansion chips)",
    )


class SSEBookRecommendationsEvent(BaseModel):
    """Book recommendations result: 5 books related to the current book + destinations."""

    event: Literal["book_recommendations"] = "book_recommendations"
    recommendations: List[dict] = Field(description="BookRecommendation entries")
    book_recommendation_count: int = Field(
        description="Total number of recommendation requests made this session"
    )


class SSEErrorEvent(BaseModel):
    """Error during workflow execution."""

    event: Literal["error"] = "error"
    message: str
    error_type: str = Field(default="WorkflowError")
    phase: Optional[int] = Field(
        default=None, description="Phase where error occurred"
    )
    reason: Optional[str] = Field(
        default=None,
        description=(
            "Machine-readable failure class for recovery UX "
            '("transient" | "taste_validation" | "book_not_found" | "book_mismatch"). '
            "Absent for unclassified errors."
        ),
    )
    offending_title: Optional[str] = Field(
        default=None,
        description="taste_context title that failed validation (reason=taste_validation)",
    )
    suggested_title: Optional[str] = Field(
        default=None,
        description=(
            "error_type=BookNotFound, reason=book_mismatch: title of the book the "
            "search found instead of the one requested (for a 'did you mean?')"
        ),
    )
    suggested_author: Optional[str] = Field(
        default=None,
        description="Author of suggested_title (reason=book_mismatch)",
    )


class SSEDoneEvent(BaseModel):
    """Stream completion marker."""

    event: Literal["done"] = "done"
    job_id: str
    token_usage: Optional[dict] = Field(
        default=None, description="Token usage stats if available"
    )


# REST Response Models


class JobStatus(str, Enum):
    """Possible job states derived from session state keys."""

    PENDING = "pending"
    SEARCHING = "searching"
    DISCOVERING = "discovering"
    REGIONS_READY = "regions_ready"
    COMPOSING = "composing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatusResponse(BaseModel):
    """Response for GET /api/v1/itinerary/{job_id}/status."""

    job_id: str
    status: JobStatus
    book_title: Optional[str] = None
    author: Optional[str] = None
    has_regions: bool = False
    has_itinerary: bool = False


class HealthResponse(BaseModel):
    """Response for GET /api/v1/health."""

    status: str = "healthy"
    version: str = "0.1.0"


class JourneyRewriteRequest(BaseModel):
    """Request body for POST /api/v1/itinerary/rewrite-text (internal: gateway → AI).

    services#378: a saved journey whose stops are kept gets new text from the
    current prompts. Towns, stops and days come back exactly as sent.
    """

    book_title: str = Field(min_length=1, max_length=500)
    author: str = Field(min_length=1, max_length=300)
    kind: str = Field(default="book", pattern="^(book|film|series)$")
    itinerary: dict
    travel_note: str = Field(default="", max_length=5000)


class JourneyRewriteResponse(BaseModel):
    itinerary: dict
    travel_note: str = ""

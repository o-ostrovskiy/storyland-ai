"""
Place→Book reverse-discovery models (AI candidate layer).

These models describe the *candidate* shape the storyland-ai reverse-routing
capability produces for a destination: grounded books set in (literal) or
evoking (vibe) a place, each with a short "why it fits" explanation.

This is the AI layer only. The Google Books *existence* check and the final
user-facing grounding object live in the BE (storyland-services) place→book
endpoint, which calls this capability and decorates each candidate. Keeping the
existence check out of the AI layer respects the standing rule that book
existence is verified in BE via the Google Books API, not ai-side.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from models.place_story import PlaceStoryCandidate


# Strongest first: the order of an answer, and which label wins for a book listed twice.
MATCH_ORDER = ("literal", "mentioned", "vibe")
MatchType = Literal["literal", "mentioned", "vibe"]

# What kind of story a book is: the place page has one section per kind
# (ai-private#142).
BookKind = Literal["crime", "history", "nonfiction", "love", "family", "fantasy", "novel"]

# The part of a journey a book suits.
JourneyMoment = Literal[
    "before_booking", "on_the_way", "in_a_cafe", "rainy_evening", "one_sitting", "ride_home"
]


class PlaceBookCandidate(BaseModel):
    """A single place→book candidate from the reverse-routing pipeline."""

    title: str = Field(description="Exact book title")
    author: str = Field(description="Primary author full name")
    description: Optional[str] = Field(
        default=None,
        description="Brief, real synopsis from the researcher; null when none was found",
    )
    why_it_fits: str = Field(
        description="1-2 sentences on why this book suits a trip to the place"
    )
    match_type: Literal["literal", "vibe"] = Field(
        description=(
            "'literal' = the story is set in the place | "
            "'vibe' = it evokes the place's mood but is not set there"
        )
    )
    maps_to: Optional[str] = Field(
        default=None,
        description=(
            "Real location the story maps to (literal matches only). "
            "MUST be null for vibe matches."
        ),
    )
    kind: Optional[BookKind] = Field(
        default=None, description="What kind of story it is; null when unknown"
    )
    classic: bool = Field(
        default=False, description="True for a book that most readers already know"
    )


class PlaceBookCandidateWithMention(PlaceBookCandidate):
    """The formatter's candidate when mentions are on (ai-private#86). A class of its own:
    without the switch, the model's schema holds no word about them."""

    match_type: MatchType = Field(
        description=(
            "'literal' = the story is set in the place | "
            "'mentioned' = the story happens elsewhere, and the book names the place | "
            "'vibe' = it evokes the place's mood but is not set there"
        )
    )
    maps_to: Optional[str] = Field(
        default=None,
        description=(
            "Real location the story maps to (literal), or that the mention names (mentioned; "
            "null when it names none). MUST be null for vibe matches."
        ),
    )
    mention: Optional[str] = Field(
        default=None,
        description="Mentioned matches only: one sentence on where the book names the place; otherwise null",
    )


CandidateSource = Literal["search", "wikidata"]


class PlaceBookCandidateWithReceipts(PlaceBookCandidateWithMention):
    """A resolver candidate with where it came from (ai-private#81).

    Kept apart from ``PlaceBookCandidate`` on purpose: that class is the
    formatter's ``output_schema``, and a model that sees a ``work_qid`` field
    can invent one. These fields are filled only by code, from the Wikidata
    lookup and the researcher's grounded text. All are optional, so the
    ``/place-to-book`` contract stays backward compatible and cached answers
    written before this field existed still validate.
    """

    sources: Optional[List[CandidateSource]] = Field(
        default=None,
        description=(
            "Where the book was found: 'search' (named in the researcher's "
            "grounded search text) and/or 'wikidata' (a P840 narrative-location "
            "statement). Null when the resolver ran search only (the default)."
        ),
    )
    work_qid: Optional[str] = Field(
        default=None, description="Wikidata QID of the work (receipt), when Wikidata listed it"
    )
    place_qid: Optional[str] = Field(
        default=None,
        description=(
            "Wikidata QID of the place the P840 statement names: the place asked "
            "for, or a place inside it"
        ),
    )


class PlaceBookPick(BaseModel):
    """The one book to read if the reader reads only one."""

    title: str = Field(description="A title from the candidates list, spelled the same")
    why: str = Field(description="1-2 sentences: what the book is like, what of the place it shows")


class PlaceBookMoment(BaseModel):
    """A book for one part of the journey."""

    moment: JourneyMoment = Field(description="The part of the journey")
    title: str = Field(description="A title from the candidates list, spelled the same")
    why: str = Field(description="One short sentence about the book")


class PlaceBookKindLine(BaseModel):
    """One sentence on what the books of a kind show of the place."""

    kind: BookKind
    line: str = Field(description="At most 12 words")


class PlaceToBookCandidates(BaseModel):
    """Formatter output: the labelled candidate list for a place.

    The list MAY be empty: an ungroundable / obscure place should yield zero
    candidates (→ a clean not-found state) rather than a fabricated list.
    """

    candidates: List[PlaceBookCandidate] = Field(
        default_factory=list,
        description=(
            "Grounded, labelled book candidates for the place; "
            "empty when none can be grounded (never pad with invented books)"
        ),
    )
    pick: Optional[PlaceBookPick] = Field(
        default=None, description="The one book to read; null when there are no candidates"
    )
    moments: List[PlaceBookMoment] = Field(
        default_factory=list, description="A book for each part of the journey; may be empty"
    )
    kind_lines: List[PlaceBookKindLine] = Field(
        default_factory=list, description="One line per kind that has 2 or more candidates"
    )


class PlaceToBookCandidatesWithMentions(PlaceToBookCandidates):
    """Formatter output when mentions are on."""

    candidates: List[PlaceBookCandidateWithMention] = Field(
        default_factory=list,
        description=(
            "Grounded, labelled book candidates for the place; "
            "empty when none can be grounded (never pad with invented books)"
        ),
    )


class PlaceToBookResult(BaseModel):
    """Resolver result: candidates plus a found/not-found envelope.

    Mirrors the BE place→book contract minus the Google Books ``grounding``
    object (BE adds that). ``found=False`` carries an empty ``candidates`` list
    and a human message — never a fabricated list.
    """

    place: str = Field(description="The raw place string the caller asked for")
    query: str = Field(description="Normalized place key used for caching/lookup")
    found: bool = Field(
        description="True when at least one grounded candidate was produced"
    )
    message: Optional[str] = Field(
        default=None,
        description="Human-readable note for the not-found state; null when found",
    )
    cached: bool = Field(
        default=False,
        description=(
            "True when the answer came from the cache. False in the answer to a "
            "cache_only request means the place is not cached and was not looked up."
        ),
    )
    candidates: List[PlaceBookCandidateWithReceipts] = Field(
        default_factory=list,
        description="Labelled candidates; empty when not found",
    )
    pick: Optional[PlaceBookPick] = Field(
        default=None, description="The one book to read; null when there are no candidates"
    )
    moments: List[PlaceBookMoment] = Field(
        default_factory=list, description="A book for each part of the journey; may be empty"
    )
    kind_lines: List[PlaceBookKindLine] = Field(
        default_factory=list, description="One line per kind that has 2 or more candidates"
    )
    stories: Optional[List[PlaceStoryCandidate]] = Field(
        default=None,
        description=(
            "Films and series, each 'set_here', 'filmed_here' or both. Empty when the search "
            "found none; null when nobody looked or the search could not be completed. "
            "`found` and `message` are about the books only."
        ),
    )
    # The book researchers' own statement that nobody can travel to this place, never
    # drawn from a search that found or asked nothing. Not part
    # of the answer or of the saved entry.
    _invented_place: bool = PrivateAttr(default=False)

    @property
    def names_invented_place(self) -> bool:
        return self._invented_place

    def as_invented_place(self) -> "PlaceToBookResult":
        self._invented_place = True
        return self

    @field_validator("candidates", mode="before")
    @classmethod
    def _accept_plain_candidates(cls, value):
        """A plain ``PlaceBookCandidate`` is still a valid entry (it has no
        receipts): Pydantic would otherwise reject the parent class here."""
        if isinstance(value, list):
            return [
                v.model_dump() if isinstance(v, PlaceBookCandidate) else v for v in value
            ]
        return value

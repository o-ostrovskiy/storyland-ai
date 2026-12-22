"""Films and series for a place (storyland-team-os#78).

"Set here" and "filmed here" are two different claims, and both can be true of one title.
``screen_claims`` lists the ones that the research proves, each by its own line: ``set_here``
when the story takes place there, ``filmed_here`` when scenes were shot there. One is never
read out of the other. ``screen_claim`` is the first of them, for a reader of one claim.
Whether the title exists is checked by the gateway against TMDB, the way it checks books against
Google Books.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, computed_field

StoryKind = Literal["film", "series"]
ScreenClaim = Literal["set_here", "filmed_here"]
# The order a reader sees them in.
SCREEN_CLAIMS: tuple[ScreenClaim, ...] = ("set_here", "filmed_here")


class _Story(BaseModel):
    kind: StoryKind = Field(description="'film' or 'series'")
    title: str = Field(description="Exact title in English")
    creator: str = Field(default="", description="Director of a film, creator of a series; '' when unknown")
    year: Optional[int] = Field(default=None, description="Year of first release; null when unknown")
    why_it_fits: str = Field(default="", description="One sentence on what the story is about")
    maps_to: Optional[str] = Field(
        default=None,
        description="Real location inside the place that the first claim's line names; null when it names none",
    )


class PlaceStoryDraft(_Story):
    """What the formatter returns. The model names no claim: it hands over the research's
    lines, and ``core.place_stories`` reads the claims out of them."""

    set_evidence: Optional[str] = Field(
        default=None, description="The researcher's SET line for this title, word for word; null without one"
    )
    filmed_evidence: Optional[str] = Field(
        default=None, description="The researcher's FILMED line for this title, word for word; null without one"
    )


class PlaceStoryCandidate(_Story):
    """One film or series for a place, with every claim that the research proves."""

    screen_claims: List[ScreenClaim] = Field(
        min_length=1,
        description=(
            "'set_here' = the story takes place in the place | 'filmed_here' = scenes were shot "
            "there. Both when each has its own proof; 'set_here' comes first"
        ),
    )

    @computed_field(description="The first of screen_claims, for a reader of one claim")  # type: ignore[prop-decorator]
    @property
    def screen_claim(self) -> ScreenClaim:
        return self.screen_claims[0]


class PlaceStories(BaseModel):
    """Formatter output. Empty is valid: many places have no film."""

    stories: List[PlaceStoryDraft] = Field(default_factory=list, description="Films and series; may be empty")

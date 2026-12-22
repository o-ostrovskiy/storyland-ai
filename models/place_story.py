"""Films and series for a place (storyland-team-os#78).

"Set here" and "filmed here" are two different claims. Every title carries exactly
one: ``set_here`` when the story takes place there, ``filmed_here`` when scenes were
shot there and the story takes place elsewhere (or nothing confirms that it
takes place there). Whether the title exists is checked by the gateway against TMDB, the way
it checks books against Google Books.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

StoryKind = Literal["film", "series"]
ScreenClaim = Literal["filmed_here", "set_here"]


class PlaceStoryCandidate(BaseModel):
    """One film or series for a place."""

    kind: StoryKind = Field(description="'film' or 'series'")
    title: str = Field(description="Exact title in English")
    creator: str = Field(default="", description="Director of a film, creator of a series; '' when unknown")
    year: Optional[int] = Field(default=None, description="Year of first release; null when unknown")
    screen_claim: ScreenClaim = Field(
        description=(
            "'set_here' = the story takes place in the place | "
            "'filmed_here' = scenes were shot there, and that is all the research confirms"
        )
    )
    why_it_fits: str = Field(default="", description="One sentence on what the story is about")
    maps_to: Optional[str] = Field(
        default=None, description="Real location inside the place that the claim names; null when it names none"
    )


class PlaceStoryDraft(PlaceStoryCandidate):
    """What the formatter returns: a candidate plus the line that states its claim.
    ``core.place_stories`` checks the line; it never leaves the service."""

    claim_evidence: str = Field(description="The researcher's SET or FILMED line for this title, word for word")


class PlaceStories(BaseModel):
    """Formatter output. Empty is valid: many places have no film."""

    stories: List[PlaceStoryDraft] = Field(default_factory=list, description="Films and series; may be empty")

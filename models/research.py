"""What the research store keeps (ADR #52): findings and places.

``SavedFinding`` is one researcher's searched answer for one work. It is raw
model text plus its search receipts, kept only so the same search is not paid
for twice. Nothing reads facts from it.

``PlaceEntity`` is one place tied to one work, taken from the validated
formatter output. It is the row a knowledge graph of places and works reads.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from models.work import WorkKind


class ResearchSource(BaseModel):
    """One web page the search returned. ``uri`` is Google's redirect link."""

    title: str = ""
    uri: str = ""


class ResearchSupport(BaseModel):
    """A passage of the researcher's answer and the pages that back it.

    Positions, not text: for a table row Google marks only the closing ``|``.
    """

    start: int = Field(description="First byte of the passage in SavedFinding.text, UTF-8")
    end: int = Field(description="Byte after the passage")
    sources: List[int] = Field(description="Indexes into SavedFinding.sources")


class SavedFinding(BaseModel):
    """One researcher's searched answer. An answer without receipts is never one."""

    key: str
    agent: str
    model: str
    work_id: str
    text: str
    queries: List[str] = Field(default_factory=list)
    # Same order as the response's grounding chunks, so ``supports`` can index it.
    sources: List[ResearchSource] = Field(default_factory=list)
    supports: List[ResearchSupport] = Field(default_factory=list)
    found_at: str = Field(description="When the search ran, ISO 8601 UTC")


class PlaceEntity(BaseModel):
    """One place found for one work. Unknown values are null, never guessed."""

    id: str = Field(description="Row id. Not the place's identity: two rows can name one real place")
    finding_key: str = Field(description="The SavedFinding this row came from")
    work_id: str = Field(description="Stable id of the work: hash of kind, title and creator")
    work_kind: WorkKind
    work_title: str
    work_creator: str
    name: str
    kind: Literal["city", "landmark", "author_site", "location"] = Field(
        description="location: a film's story or filming place as one search string, not split into fields"
    )
    role: Optional[str] = Field(
        default=None,
        description=(
            "How the place belongs to the work. Landmarks: in_book, model, experience, "
            "scenic_stop, route_point, filmed_only, mood_only (a film or series: in_work instead of in_book, "
            "inspired and fan_place for places linked to it, "
            "older films also related_to_setting). "
            "Others: setting (city; filming_location when only an adaptation was shot there), author_site, "
            "filming_location, story_location"
        ),
    )
    label: Optional[str] = Field(
        default=None, description="The formatter's own word: landmark_type, or an author site's type (museum, birthplace)"
    )
    city: Optional[str] = None
    region: Optional[str] = None
    country: Optional[str] = None
    address: Optional[str] = None
    scene: Optional[str] = Field(default=None, description="The scene, character or link to the work, one sentence")
    sources: List[ResearchSource] = Field(
        default_factory=list,
        description="Pages behind the line or list item that names this place; empty when the receipts do not say",
    )
    agent: str = Field(description="The researcher that found it")
    model: str = Field(description="The model that researcher ran on")
    found_at: str = Field(description="When the search ran, ISO 8601 UTC; reuse does not move it")

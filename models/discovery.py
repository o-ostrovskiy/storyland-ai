"""
Discovery-related Pydantic models.

Contains models for cities, landmarks, and author sites discovered during
the research phase of itinerary creation.
"""

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator
from typing import Any, List, Optional

from common.logging import get_logger

from .place_key import mint_checked_place_key

logger = get_logger("storyland.models.discovery")


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _label_required(schema: dict) -> None:
    """In the schema that the model is sent, a landmark's label is required and never null.
    Validation still accepts a place without one, so an older saved answer loads."""
    label = schema["properties"]["landmark_type"]
    label.pop("anyOf", None)
    label.pop("default", None)
    label["type"] = "string"
    schema["required"] = [*schema.get("required", []), "landmark_type"]


def _role_required(schema: dict) -> None:
    """The same for a city's role, which may be null: the research does not always say."""
    schema["properties"]["city_role"].pop("default", None)
    schema["required"] = [*schema.get("required", []), "city_role"]


# The docstrings and field texts of the classes below are sent to the model as its
# output schema. A comment is not, so notes for us belong in comments.


class CityInfo(BaseModel):
    """Information about a city to visit"""

    model_config = ConfigDict(json_schema_extra=_role_required)

    name: str = Field(description="City name")
    country: str = Field(description="Country name")
    relevance: str = Field(description="How this city relates to the book")
    # ai-private#85. A string, not a Literal: one odd word must not fail the discovery.
    city_role: Optional[str] = Field(
        default=None,
        description="'setting', 'author' or 'filmed_only' (only a film or series was shot there). Null if the research does not say.",
    )


class CityDiscovery(BaseModel):
    """Discovery results for cities"""

    cities: List[CityInfo] = Field(description="List of cities related to the book")


class LandmarkInfo(BaseModel):
    """Information about a landmark"""

    # The paid evals of 2026-12-26: while the label was optional here, the formatter left it
    # out for a sixth of the places, and nothing after it could tell a book's own place.
    model_config = ConfigDict(json_schema_extra=_label_required)

    name: str = Field(description="Landmark or place name")
    city: Optional[str] = Field(
        default=None,
        description="City where landmark is located. Null for non-urban stops (trailheads, scenic overlooks, route stops)."
    )
    region: Optional[str] = Field(
        default=None,
        description="Region or area for non-urban stops (e.g., 'Sierra Nevada, California', 'Pacific Crest Trail, Section C')."
    )
    # Prompt v8 (storyland-ai-private#107): the researcher now returns the
    # street address it found. Optional so v7-era cached payloads still load.
    address: Optional[str] = Field(
        default=None,
        description="Street address from the research, or the neighbourhood if no street address was found. Null if unknown; never guessed."
    )
    connection: str = Field(description="How this landmark relates to the book")
    landmark_type: Optional[str] = Field(
        default=None,
        description=(
            "Type of stop. Prompt v8: 'in_book' (named in the book or a scene happens there), "
            "'model' (documented real model for a place in the book), 'experience', "
            "'scenic_stop', 'route_point', 'filmed_only' (only a screen adaptation was shot there), "
            "'mood_only' (mood link only; ranks last). "
            "A film or series: 'filmed', 'set', 'filmed_and_set', 'inspired', 'fan_place', 'mood_only'. "
            "Before v8: 'mentioned in book', 'related to setting', 'suggested for atmosphere'."
        )
    )

    # ai-private#170: what the "author wrote it here" check compares (core/guardrails/written_here.py).
    author_years: Optional[str] = Field(
        default=None,
        description="Years the author lived, stayed or worked here, as the research states them ('1864 to 1870'). Null if not stated.",
    )

    # ai-private#46: with neither, the place cannot be put on a map or in a day.
    # A region alone is enough (a trailhead, a stop on a route).
    @model_validator(mode="after")
    def _needs_a_city_or_a_region(self) -> "LandmarkInfo":
        if _is_blank(self.city) and _is_blank(self.region):
            raise ValueError("a landmark needs a city or a region")
        return self


class LandmarkDiscovery(BaseModel):
    """Discovery results for landmarks"""

    landmarks: List[LandmarkInfo] = Field(
        description="List of landmarks related to the book"
    )

    # ai-private#46: ADK validates the whole answer at once, so one landmark with no
    # location would fail the discovery. It is left out here and the rest goes on.
    # Any other defect still fails, as before.
    @field_validator("landmarks", mode="before")
    @classmethod
    def _leave_out_landmarks_with_no_location(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        kept = [
            item for item in value
            if not (isinstance(item, dict) and _is_blank(item.get("city")) and _is_blank(item.get("region")))
        ]
        if len(kept) < len(value):
            logger.warning("landmarks_without_location_dropped", count=len(value) - len(kept), total=len(value))
        bare = sum(isinstance(item, dict) and _is_blank(item.get("landmark_type")) for item in kept)
        if bare:
            logger.warning("landmarks_without_label", count=bare, total=len(kept))
        return kept


class AuthorSiteInfo(BaseModel):
    """Information about author-related sites"""

    name: str = Field(description="Site name")
    type: str = Field(description="Type of site (museum, birthplace, etc.)")
    city: str = Field(description="City where site is located")
    author_years: Optional[str] = Field(
        default=None,
        description="Years the author lived, stayed or worked here, as the research states them ('1864 to 1870'). Null if not stated.",
    )
    written_here: Optional[str] = Field(
        default=None, description="What the author wrote at this site, one sentence with titles. Null if the research does not say."
    )


class AuthorSites(BaseModel):
    """Discovery results for author-related sites"""

    author_sites: List[AuthorSiteInfo] = Field(
        description="List of author-related sites"
    )
    book_published: Optional[str] = Field(
        default=None, description="Year the book first came out, as the research states it. Null if not stated, or for a film or series."
    )

    # A model may answer 1859 as a number, and one such field must not fail the discovery.
    @field_validator("book_published", mode="before")
    @classmethod
    def _year_as_text(cls, value: Any) -> Any:
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


class RegionCity(BaseModel):
    """A city within a travel region"""

    name: str = Field(description="City name")
    country: str = Field(description="Country name")


class RegionOption(BaseModel):
    """A practical travel region grouping nearby cities.

    ``region_id`` is an ORDINAL WITHIN ONE RESPONSE, not an identity: it is
    meaningless across two jobs (see models/place_key.py). The cross-job identity
    is ``place_key``, minted from the structured geo fields below — never from
    ``region_name``, which is prose.
    """

    region_id: int = Field(description="Unique identifier for the region (1, 2, 3...)")
    region_name: str = Field(
        description="Descriptive name for the region (e.g., 'New England, USA', 'Western Europe')"
    )
    country_code: Optional[str] = Field(
        default=None,
        description=(
            "ISO 3166-1 alpha-2 country code of this region's primary locality, "
            "uppercase (e.g. 'FR', 'US', 'JP'). Omit ONLY if genuinely unknown — never guess."
        ),
    )
    primary_locality: Optional[str] = Field(
        default=None,
        description=(
            "The single principal city this region is anchored on, as a bare place name "
            "with no country and no qualifier (e.g. 'Paris', 'Boston', 'Kyoto'). "
            "It MUST be one of the cities listed in `cities`."
        ),
    )
    admin_area: Optional[str] = Field(
        default=None,
        description=(
            "The state, province, or top-level administrative division `primary_locality` "
            "sits in (e.g. 'Maine', 'Oregon', 'Ontario', 'Île-de-France'). Same-named cities "
            "in the SAME country are not rare -- Portland ME and Portland OR both mint the "
            "identical place_key ('us:portland') from country_code + primary_locality alone. "
            "admin_area is a second, independent disambiguator carried alongside place_key -- "
            "never folded INTO the key itself (a per-admin-area key would split a single real "
            "region like 'Île-de-France' from 'Paris Region' into two keys for the same place, "
            "the uk:london / gb:london defect one layer down). Omit ONLY if genuinely unknown; "
            "never guess."
        ),
    )
    cities: List[RegionCity] = Field(description="Cities in this region")
    estimated_days: int = Field(
        description="Estimated total days to visit all cities in this region", ge=1, le=30
    )
    travel_note: str = Field(
        description="How to travel between cities (e.g., 'All cities accessible by car within 2-3 hours')"
    )
    highlights: str = Field(
        description="Key attractions or reasons to choose this region"
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def place_key(self) -> Optional[str]:
        """Canonical cross-job identity, DERIVED — never emitted by the model.

        A computed field is absent from the *validation* JSON schema (which is
        what ADK hands the LLM as ``output_schema``) and present in the
        *serialization* dump. So the model is asked for the two grounded
        descriptions it can actually know, and the identity every downstream
        intersection keys on is minted by us, deterministically. The model can
        neither invent a key nor collide two places by emitting the same one.

        Routed through ``mint_checked_place_key`` — the SAME checked seam
        ``core/regions.py``'s ``enrich_region_analysis`` uses — not
        ``mint_place_key`` directly. ``mint_place_key`` alone only refuses
        missing/invalid fields; it has no way to know whether
        ``primary_locality`` is even one of this region's own ``cities``. Two
        mint paths with two different rules is exactly how a caller ends up
        reading the unchecked answer (MYS-460 review). Today ADK writes the
        agent's raw parsed JSON dict into session state, so this property
        never materialises at runtime on its own — but the first caller that
        constructs a ``RegionOption`` and reads ``.place_key`` (a future PR2
        codepath, a test, a script) must get the checked answer, not a second
        set of rules.
        """
        cities = [c.model_dump() for c in self.cities]
        return mint_checked_place_key(self.country_code, self.primary_locality, cities)


class RegionAnalysis(BaseModel):
    """Analysis of discovered locations grouped into practical travel regions"""

    regions: List[RegionOption] = Field(
        description="List of practical travel regions, each containing cities that can be visited together"
    )
    analysis_note: str = Field(
        description="Brief explanation of why locations were grouped this way"
    )

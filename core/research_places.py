"""Turn validated discovery output into place entities (ADR #52).

Reads only what the formatters wrote under their Pydantic schemas, item by
item; the researchers' raw text is used for one thing, finding which pages
back the line or list item that names the place. Payloads of a researcher that did not
search are skipped, so every entity has a search behind it.

A book's ``primary_locations`` are not saved: that list may hold an invented
place or a whole continent. A film's story and filming locations are real
places by schema (``models/screen.py``), so they are.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Dict, Iterator, List, Mapping, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError

from common.logging import get_logger
from models.discovery import AuthorSiteInfo, CityInfo, LandmarkInfo
from models.place_key import resolve_country_name
from models.research import PlaceEntity, ResearchSource, SavedFinding
from models.screen import ScreenResearch
from models.work import DEFAULT_WORK_KIND, WorkRef

logger = get_logger("storyland.core.research_places")


def _items(payload: object, field: str, model: Type[BaseModel]) -> Iterator[BaseModel]:
    """Each entry of ``payload[field]`` that passes ``model``; the rest are logged."""
    entries = payload.get(field) if isinstance(payload, Mapping) else None
    for entry in entries if isinstance(entries, list) else []:
        try:
            item = model.model_validate(entry)
        except ValidationError:
            logger.warning("research_place_invalid", kind=field)
            continue
        if item.name.strip():
            yield item


def _landmark_role(label: Optional[str], kind: str) -> Optional[str]:
    """``in_book``, ``model``, …; the older film labels in the same vocabulary."""
    if not label or not label.strip():
        return None
    role = "_".join(label.strip().lower().split())
    if role in ("in_book", "mentioned_in_book"):
        return "in_book" if kind == DEFAULT_WORK_KIND else "in_work"
    if role in ("filmed", "set", "filmed_and_set"):  # screen_v6; ``label`` keeps which one
        return "in_work"
    if role == "suggested_for_atmosphere":
        return "mood_only"
    return role


def _passages_about(name: str, text: str) -> List[Tuple[int, int]]:
    """Byte ranges of the lines that name the place, each with its indented
    sub-items: a table row, a sentence, or a list entry with its details."""
    lines, start = [], 0
    for line in text.split("\n"):
        end = start + len(line.encode("utf-8"))
        lines.append((start, end, len(line) - len(line.lstrip()), line))
        start = end + 1
    ranges = []
    for i, (start, end, indent, line) in enumerate(lines):
        if name.casefold() not in line.casefold():
            continue
        for _, next_end, next_indent, next_line in lines[i + 1:]:
            if not next_line.strip() or next_indent <= indent:
                break
            end = next_end
        ranges.append((start, end))
    return ranges


def _backing(name: str, finding: SavedFinding) -> List[ResearchSource]:
    """Pages behind the passages about the place, the one behind most of them
    first. No guess: an answer whose receipts mark no such passage gives none."""
    ranges = _passages_about(name, finding.text)
    support = Counter(
        i for s in finding.supports for i in s.sources
        if any(start <= s.start and s.end <= end for start, end in ranges)
    )
    # most_common keeps the first-seen order between equals.
    return [finding.sources[i] for i, _count in support.most_common() if finding.sources[i].uri]


def _text(value: Optional[str]) -> Optional[str]:
    return (value or "").strip() or None


def build_places(
    work: WorkRef, findings: Mapping[str, SavedFinding], payloads: Mapping[str, object]
) -> List[PlaceEntity]:
    """Every place this discovery found, one entity each.

    ``findings`` holds the searched researchers by agent name, ``payloads`` the
    formatter output by the same names.
    """
    places: Dict[str, PlaceEntity] = {}

    def add(finding: SavedFinding, name: str, kind: str, role: Optional[str], **details: Optional[str]) -> None:
        name = name.strip()
        parts = [finding.key, kind, role or "", name.casefold(), (details.get("city") or "").casefold()]
        if kind == "city":
            # London in the United Kingdom and London in Canada are two rows;
            # "England" and "United Kingdom" are still one.
            country = (details.get("country") or "").strip()
            parts.append(resolve_country_name(country) or country.casefold())
        identity = "\x00".join(parts)
        row_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        places[row_id] = PlaceEntity(
            id=row_id,
            finding_key=finding.key,
            work_id=finding.work_id,
            work_kind=work.kind,
            work_title=work.title,
            work_creator=work.creator,
            name=name,
            kind=kind,
            role=role,
            sources=_backing(name, finding),
            agent=finding.agent,
            model=finding.model,
            found_at=finding.found_at,
            **{k: _text(v) for k, v in details.items()},
        )

    # A landmark carries no country. It gets one only when a searched city of
    # the same name has exactly one.
    countries: Dict[str, set] = {}
    if finding := findings.get("city_researcher"):
        for city in _items(payloads.get("city_researcher"), "cities", CityInfo):
            countries.setdefault(city.name.strip().casefold(), set()).add(city.country.strip())
            role = "filming_location" if (city.city_role or "").strip().lower() == "filmed_only" else "setting"
            add(finding, city.name, "city", role, city=city.name, country=city.country, scene=city.relevance)

    def country_of(city: Optional[str]) -> Optional[str]:
        known = countries.get((city or "").strip().casefold(), set())
        return next(iter(known)) if len(known) == 1 else None

    if finding := findings.get("landmark_researcher"):
        for mark in _items(payloads.get("landmark_researcher"), "landmarks", LandmarkInfo):
            add(
                finding, mark.name, "landmark", _landmark_role(mark.landmark_type, work.kind),
                label=mark.landmark_type, city=mark.city, region=mark.region,
                country=country_of(mark.city), address=mark.address, scene=mark.connection,
            )
    if finding := findings.get("author_researcher"):
        for site in _items(payloads.get("author_researcher"), "author_sites", AuthorSiteInfo):
            add(
                finding, site.name, "author_site", "author_site",
                label=site.type, city=site.city, country=country_of(site.city),
            )
    context = payloads.get("book_context_researcher")
    finding = findings.get("book_context_researcher")
    if finding and work.kind != DEFAULT_WORK_KIND and isinstance(context, Mapping):
        try:
            screen = ScreenResearch.model_validate(context)
        except ValidationError:
            logger.warning("research_place_invalid", kind="screen_locations")
        else:
            for role, names in (
                ("filming_location", screen.filming_locations), ("story_location", screen.story_locations)
            ):
                for name in names:
                    add(finding, name, "location", role)
    return list(places.values())

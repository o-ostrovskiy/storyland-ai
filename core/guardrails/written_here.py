"""An "the author wrote it here" claim needs research that says so (storyland-ai-private#170).

A journey through A Tale of Two Cities said of Dickens's Swiss chalet that he "wrote
segments of the novel while working inside this structure". The chalet was a gift
of 1864; the novel came out in 1859. Nothing compared the two.

``weaken_unsupported_writing_claims`` finds a sentence that says the author wrote this
work at the stop, and looks for support in this discovery's research on that very
place:

* the research says that this work was written there; or
* it gives the years the author had the place ("1809 to 1817") and they cover the
  year the book came out, when the research states that year.

A place whose years all come after the book came out is never supported, whatever else
the research says. Another work by name ("his novel The Mystery of Edwin Drood") is no
support for this one.

Without support, the sentence is taken out. The rest of the text stays; when nothing is
left, the research's own line about the place is used, or the sentence without its place
("Charles Dickens wrote segments of the novel"), and the stop drops to ``vibe``, because
the claim was all it stood on. Nothing is added and no stop is removed.

``WRITTEN_HERE_CHECK``: ``research`` (default; Olga, 2026-12-25: "softer first") is the
rule above; ``dates`` also asks for a year where the research says that the work was
written there; ``off`` checks nothing. Any other value counts as the default.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Optional, Set

from common.logging import get_logger
from core.guardrails.region_cities import as_data, holds, strings, words
from core.route_backfill import names_match

logger = get_logger("storyland.guardrails.written_here")

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WROTE = re.compile(r"\b(?:wrote|written|writing|penned|drafted|composed|finished|completed)\b", re.IGNORECASE)
_PLACE_CLAUSE = (
    r"(?:\bhere\b|\bwhile\s+(?:he|she|they|living|staying|working|sitting|lodging|renting)\b"
    r"|\b(?:in|inside|within|at|from)\s+(?:this|these|the|his|her|its)\s+(?:very\s+)?"
    r"(?:house|home|cottage|room|rooms|study|structure|building|chalet|cabin|desk|hotel|apartment|flat|farm|villa|place|garden|spot|café|cafe)\b)"
)
_AT_THE_STOP = re.compile(_PLACE_CLAUSE + r"|^\s*(?:the\s+\w+\s+)?where\b", re.IGNORECASE)
_CUT_PLACE = re.compile(r",?\s*" + _PLACE_CLAUSE + r".*$", re.IGNORECASE)
_OTHER_TEXT = re.compile(r"\b(?:letters?|diary|diaries|journals?|notes?|postcards?|a\s+will)\b", re.IGNORECASE)
_THE_WORK = re.compile(r"\b(?:the|this|his|her)\s+(?:novel|book|story|play|memoir|manuscript|poem|tale)s?\b", re.IGNORECASE)
#: "the novel “Great Expectations”": a capital right behind the word is a name.
_NAME_BEHIND = re.compile(r"""\s+["“'‘*_]*([A-Z]\w*)""")
_THE_AUTHOR = re.compile(r"\bthe\s+(?:author|novelist|writer|playwright|poet)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(1[4-9]\d\d|20\d\d)\b")
_CAME_OUT = re.compile(
    r"\b(?:published|came\s+out|first\s+edition|serialized|released)\b[^.;]{0,30}?\b(1[4-9]\d\d|20\d\d)\b"
    r"|\b(1[4-9]\d\d|20\d\d)\s+(?:novel|book|memoir|play)\b", re.IGNORECASE
)
#: How long before it came out a book can have been written and still fit.
_WRITING_YEARS = 5


def _names_the_author(text: str, author: str) -> bool:
    surname = words(author)[-1:]
    return bool(_THE_AUTHOR.search(text)) or holds(words(text), surname)


def _names_the_work(text: str, title: str, author: str) -> bool:
    """This work by its title, or as "the novel" with no other work's name behind it."""
    if holds(words(text), words(title.split(":")[0])):
        return True
    return any(
        not (name := _NAME_BEHIND.match(text, match.end())) or name.group(1).lower() in words(author)
        for match in _THE_WORK.finditer(text)
    )


def is_writing_claim(sentence: str, author: str, title: str = "") -> bool:
    """Does the sentence say that the author wrote (this work) at the stop?"""
    return bool(
        _WROTE.search(sentence)
        and _AT_THE_STOP.search(sentence)
        and _names_the_author(sentence, author)
        and (_names_the_work(sentence, title, author) or not _OTHER_TEXT.search(sentence))
    )


def _years(text: str) -> Set[int]:
    return {int(y) for y in _YEAR.findall(text)}


def _came_out(texts: Iterable[str]) -> Optional[int]:
    found = [int(a or b) for text in texts for a, b in _CAME_OUT.findall(text)]
    return min(found) if found else None


def _supported(place_texts: List[str], came_out: Optional[int], author: str, title: str, need_dates: bool) -> bool:
    for text in place_texts:
        # The year the book came out is no date of the place.
        years = _years(_CAME_OUT.sub(" ", text))
        if came_out is not None and years and min(years) > came_out:
            return False
    for text in place_texts:
        years = _years(_CAME_OUT.sub(" ", text))
        if _WROTE.search(text) and _names_the_work(text, title, author) and (years or not need_dates):
            return True
        if came_out is not None and len(years) > 1 and min(years) <= came_out <= max(years) + _WRITING_YEARS:
            return True
    return False


def _records(payloads: Iterable[object]) -> List[dict]:
    out = []
    for payload in payloads:
        data = as_data(payload)
        for field in ("landmarks", "author_sites"):
            items = data.get(field) if isinstance(data, dict) else None
            out += [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
    return out


def weaken_unsupported_writing_claims(
    itinerary: Optional[dict], payloads: Iterable[object], author: str, title: str
) -> Optional[dict]:
    """Take out every writing claim that the research does not support. Mutates and returns ``itinerary``."""
    mode = (os.getenv("WRITTEN_HERE_CHECK") or "research").strip().lower()
    payloads = [p for p in payloads if p]
    if mode == "off" or not payloads or not isinstance(itinerary, dict) or not words(author):
        return itinerary
    records = _records(payloads)
    came_out = _came_out(text for payload in payloads for text in strings(payload))
    weakened = []
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if not isinstance(stop, dict):
                continue
            fields = {f: stop[f] for f in ("book_hook", "notes", "reason") if isinstance(stop.get(f), str)}
            claims = {
                f: [s for s in _SENTENCE.split(text) if is_writing_claim(s, author, title)]
                for f, text in fields.items()
            }
            if not any(claims.values()):
                continue
            own = [r for r in records if names_match(stop.get("name"), r.get("name"), author.split())]
            about = [str(r.get("connection") or r.get("type") or "") for r in own]
            if _supported(about, came_out, author, title, need_dates=mode == "dates"):
                continue
            for field, found in claims.items():
                if found:
                    _take_out(stop, field, found, about, author, title)
            weakened.append(stop.get("name"))
    if weakened:
        logger.warning("writing_claims_weakened", count=len(weakened), stops=weakened)
    return itinerary


def _take_out(stop: dict, field: str, claims: List[str], about: List[str], author: str, title: str) -> None:
    rest = " ".join(s for s in _SENTENCE.split(stop[field]) if s not in claims).strip()
    if rest or field != "reason":
        stop[field] = rest or None
        return
    # A stop needs a reason, and this claim was all it had.
    own = [t.strip() for t in about if len(t.split()) > 3 and not is_writing_claim(t, author, title)]
    stop[field] = own[0] if own else (_CUT_PLACE.sub("", claims[0]).rstrip(" .") or claims[0].rstrip(" .")) + "."
    stop["match_type"] = "vibe"
    stop["grounding_source"] = None
    if "book_hook" in stop:
        stop["book_hook"] = None

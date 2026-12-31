"""An "the author wrote it here" claim needs research that says so (storyland-ai-private#170).

A journey through A Tale of Two Cities said of Dickens's Swiss chalet that he "wrote
segments of the novel while working inside this structure". The chalet was a gift
of 1864; the novel came out in 1859. Nothing compared the two.

``weaken_unsupported_writing_claims`` finds a sentence that says the author wrote this
work at the stop, and looks for support in this discovery's research on that very
place:

* the research says that this work was written there; or
* it gives the years the author had the place ("1809 to 1817") and they cover the
  year the book came out.

From prompt v20 the research records these years on their own (``author_years`` of a place,
``book_published``), so they are read there first; the sentences are read as before.

When the author came to the place only after the book came out, the claim is never
supported, whatever else the research says. A title that stands for a series is the
exception: its year is one book's, so nothing is taken out. Another work by name ("his novel The
Mystery of Edwin Drood") is no support for this one.

**Each year counts only for what the text ties it to.** The year a museum opened or a
house was built, the year of another book, the author's birth: none of them says
anything here. A year that is tied to nothing is no evidence, and never a conflict.

Without support, the sentence is taken out whole. The rest of the text stays; when
nothing is left, the research's own line about the place is used, or the sentence
without its place ("Charles Dickens wrote segments of the novel"), and the stop drops to
``vibe``, because the claim was all it stood on. A claim that cannot be cut without
leaving a fragment stays and is logged (``writing_claims_left_uncut``). Nothing is added
and no stop is removed.

``WRITTEN_HERE_CHECK``: ``research`` (default; Olga, 2026-12-25: "softer first") is the
rule above; ``dates`` also asks for a year where the research says that the work was
written there; ``off`` checks nothing. Any other value counts as the default.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Set

from common.logging import get_logger
from core.guardrails.region_cities import as_data, holds, strings, words
from core.route_backfill import names_match

logger = get_logger("storyland.guardrails.written_here")

_WROTE = re.compile(r"\b(?:wrote|written|writing|penned|drafted|composed|finished|completed)\b", re.IGNORECASE)
#: What research may call it: "worked on The Sun Also Rises in 1925".
_WORKED = re.compile(_WROTE.pattern + r"|\b(?:worked\s+on|began|started|revised)\b", re.IGNORECASE)
_WROTE_IT = re.compile(r"\b(?:wrote|written|penned|drafted|composed|finished|completed)\s+it\b", re.IGNORECASE)
_PLACE_CLAUSE = (
    r"(?:\bhere\b|\bwhile\s+(?:he|she|they|living|staying|working|sitting|lodging|renting)\b"
    r"|\b(?:in|inside|within|at|from)\s+(?:this|these|the|his|her|its)\s+(?:very\s+)?"
    r"(?:house|home|cottage|room|rooms|study|structure|building|chalet|cabin|desk|hotel|apartment|flat|farm|villa|place|garden|spot|café|cafe)\b)"
)
_AT_THE_STOP = re.compile(_PLACE_CLAUSE + r"|^\s*(?:the\s+\w+\s+)?where\b", re.IGNORECASE)
_CUT_PLACE = re.compile(r",?\s*" + _PLACE_CLAUSE + r".*$", re.IGNORECASE)
_THE_WORK = re.compile(r"\b(?:the|this|his|her)\s+(?:novel|book|story|play|memoir|manuscript|poem|tale)\b", re.IGNORECASE)
#: "the novel “Great Expectations”": a capital right behind the word is a name.
_NAME_BEHIND = re.compile(r"""\s+["“'‘*_]*([A-Z]\w*)""")
_THE_AUTHOR = re.compile(r"\bthe\s+(?:author|novelist|writer|playwright|poet)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(1[4-9]\d\d|20\d\d)\b")
#: How long before it came out a book can have been written and still fit.
_WRITING_YEARS = 5

# --- years: what a text ties each one to ---
_CLAUSE = re.compile(r"[;(),]|\.\s")
#: The author came to the place or had it. The years beside it are the place's.
_HELD = re.compile(
    r"\b(?:lived|living|stayed|staying|rented|renting|leased|owned|bought|purchased|acquired|received|given|gift|moved|"
    r"settled|resided|occupied|kept|got|home\s+from|house\s+from)\b", re.IGNORECASE
)
#: Years of the building, the museum, the author's life or a book: not when the author had the place.
_NOT_HELD = re.compile(
    r"\b(?:museum|open|opened|opens|reopened|restored|renovated|rebuilt|built|founded|established|plaque|demolished|"
    r"closed|donated|heritage|listed|born|died|death|published|novel|book)\b", re.IGNORECASE
)
#: "Neapolitan Novels", "the last Harry Potter book"; and "Harry Potter and the Deathly
#: Hallows" for the title "Harry Potter" (``_may_be_a_series``).
_SERIES_WORD = re.compile(r"\b(?:series|saga|trilogy|tetralogy|quartet|quintet|cycle|sequence|chronicles|novels|books)\b", re.IGNORECASE)
_ONE_OF_SEVERAL = re.compile(
    r"\b(?:last|final|second|third|fourth|fifth|sixth|seventh|later)\s+(?:\w+\s+){0,3}?(?:book|novel|volume|part|installment)\b",
    re.IGNORECASE,
)
_UNTIL_DEATH = re.compile(r"\b(?:until|till)\s+(?:his|her|their)\s+death\b", re.IGNORECASE)
_CAME_OUT_WORD = r"(?:published|came\s+out|appeared|serialized|serialised|released)"
_CAME_OUT = re.compile(
    rf"\b{_CAME_OUT_WORD}\b\s+(?:\w+\s+){{0,2}}?(1[4-9]\d\d|20\d\d)\b"
    r"|\b(1[4-9]\d\d|20\d\d)\s+(?:novel|book|memoir|play)\b", re.IGNORECASE
)
#: Between the title and its year only such words may stand: "was first published in".
_TO_ITS_YEAR = re.compile(
    rf"""^[\s,"”’*_]*\(?(?P<said>(?:(?:was|were|first|originally|finally|{_CAME_OUT_WORD}|in|and|which)\s+){{0,6}})$""",
    re.IGNORECASE,
)
_STARTS_WITH_CAME_OUT = re.compile(rf"\s*(?:first\s+|originally\s+)?{_CAME_OUT_WORD}\b", re.IGNORECASE)

# --- sentences ---
#: A period after one of these, or after an initial ("C.S."), ends a sentence only
#: when the next word is one that opens sentences.
_ABBREVIATIONS = frozenset(
    "st ste mr mrs ms dr prof rev sr jr mt ft ave rd blvd apt no nos vol ch p pp vs ca c b d etc eg ie ed eds inc co "
    "gen col capt lt sgt hon jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_OPENERS = frozenset(
    "the a an he she it they we you his her its their this that these those in on at after before when while where "
    "today now here there then and but for from as by with visit see look walk every some many both one".split()
)
_END = re.compile(r"""[.!?]+["”’')\]]*\s+""")
_DANGLING = frozenset("a an the of and or in at on to for with from by his her its their this that as while when where".split())


def split_sentences(text: str) -> List[str]:
    """The sentences of ``text``. "C.S. Lewis" and "St. Petersburg" end none."""
    out, start = [], 0
    for match in _END.finditer(text):
        after = text[match.end():]
        if not after:
            break
        first = after.lstrip("\"“‘'([")[:1]
        if not (first.isupper() or first.isdigit()):
            continue
        before = text[start:match.start()].split()
        last = before[-1].lstrip("\"“‘'([") if before else ""
        initials = re.fullmatch(r"(?:[^\W\d_]\.)*[^\W\d_]", last) is not None
        if text[match.start()] == "." and (initials or last.lower().replace(".", "") in _ABBREVIATIONS):
            opener = re.match(r"\w+", after.lstrip("\"“‘'(["))
            if not opener or opener.group().lower() not in _OPENERS:
                continue
        out.append(text[start:match.end()].strip())
        start = match.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def _is_whole(sentence: str) -> bool:
    """Can it stand alone? Not when a quote or a bracket opens in it and never closes."""
    return (
        sentence.count("(") == sentence.count(")")
        and sentence.count("“") == sentence.count("”")
        and sentence.count('"') % 2 == 0
        and sentence.lstrip("\"“‘'([")[:1].upper() == sentence.lstrip("\"“‘'([")[:1]
    )


def _names_the_author(text: str, author: str) -> bool:
    surname = words(author)[-1:]
    return bool(_THE_AUTHOR.search(text)) or holds(words(text), surname)


def _other_work_behind(text: str, end: int, author: str) -> bool:
    name = _NAME_BEHIND.match(text, end)
    return name is not None and name.group(1).lower() not in words(author)


def _title(title: str) -> List[str]:
    return words(title.split(":")[0])


def _names_the_work(text: str, title: str, author: str) -> bool:
    """This work by its title, or as "the novel" with no other work's name behind it."""
    if holds(words(text), _title(title)):
        return True
    return any(not _other_work_behind(text, m.end(), author) for m in _THE_WORK.finditer(text))


def _names_the_series(text: str, title: str) -> bool:
    """"the early Harry Potter novels" for Harry Potter and the Philosopher's Stone."""
    name = _title(title)
    return len(name) > 2 and not set(name[:2]) & _DANGLING and holds(words(text), name[:2])


def _may_be_a_series(title: str, texts: Iterable[str]) -> bool:
    """Does the title stand for more than one book? Then the one year that we know is one
    book's, and the author can have finished another at a later place."""
    if _SERIES_WORD.search(title):
        return True
    name = r"[\W_]+".join(re.escape(w) for w in re.findall(r"\w+", title.split(":")[0]))
    longer = re.compile(rf"\b(?i:{name})(?:\s+and\s+the|:)\s+[A-Z]") if name else None
    return any(_ONE_OF_SEVERAL.search(t) or (longer and longer.search(t)) for t in texts)


def is_writing_claim(sentence: str, author: str, title: str = "") -> bool:
    """Does the sentence say that the author wrote this work at the stop?

    "Hemingway wrote here every morning" names no work, so nothing here can call it false.
    """
    return bool(
        _WROTE.search(sentence)
        and _AT_THE_STOP.search(sentence)
        and _names_the_author(sentence, author)
        and (_names_the_work(sentence, title, author) or _WROTE_IT.search(sentence))
    )


def _years(text: str) -> Set[int]:
    return {int(y) for y in _YEAR.findall(text)}


def publication_years(texts: Iterable[str], title: str, author: str) -> Set[int]:
    """The years the texts give for THIS book; empty when none is clearly its own."""
    name = [re.escape(w) for w in re.findall(r"\w+", title.split(":")[0])]
    titled = re.compile(r"\b" + r"[\W_]+".join(name) + r"\b", re.IGNORECASE) if name else None
    found: Set[int] = set()
    for sentence in dict.fromkeys(s for text in texts if _YEAR.search(text) for s in split_sentences(text)):
        here = titled.search(sentence) if titled else None
        if here is None:
            # No title: "Published in 1859.", "The novel was published in 1859." or
            # "The 1859 novel is about…", and never with another work's name behind it.
            bare = _STARTS_WITH_CAME_OUT.match(sentence) is not None
            for match in _CAME_OUT.finditer(sentence):
                if re.match(r"""\s*,?\s*["“‘*_]*[A-Z]""", sentence[match.end():]) and match.group(2):
                    continue
                the = re.search(r"\b(?:the|this)\s+$", sentence[: match.start()], re.IGNORECASE)
                if (the if match.group(2) else bare or _names_the_work(sentence, title, author)):
                    found.add(int(match.group(1) or match.group(2)))
            continue
        before, after = sentence[: here.start()], sentence[here.end():]
        year = _YEAR.search(after)
        gap = _TO_ITS_YEAR.match(after[: year.start()]) if year else None
        if gap is not None:
            since_last_year = _YEAR.split(before)[-1]
            said = gap.group("said")
            if after[: year.start()].endswith("(") or re.search(_CAME_OUT_WORD, said + since_last_year, re.IGNORECASE):
                found.add(int(year.group()))
                continue
        # "his 1859 novel A Tale…", "In 1859 Dickens published A Tale…"
        if match := re.search(r"\b(\d{4})\s+(?:novel|book|memoir|play)[\s,\"“*_]*$", before):
            found.add(int(match.group(1)))
        elif match := re.search(rf"\b(\d{{4}}),?\s+[^.;\d]{{0,40}}{_CAME_OUT_WORD}[\s\"“*_]*$", before, re.IGNORECASE):
            found.add(int(match.group(1)))
    return found


def _years_there(text: str) -> Set[int]:
    """The years the text ties to the author's own time at the place."""
    return {
        y for clause in _CLAUSE.split(text)
        if _HELD.search(clause) and not _NOT_HELD.search(_THE_WORK.sub(" ", clause)) for y in _years(clause)
    }


def _recorded_years(author_years: object) -> Set[int]:
    """The years in an ``author_years`` field. A year of the building or of the author's life is not one."""
    text = _UNTIL_DEATH.sub(" ", str(author_years or ""))
    return {y for clause in _CLAUSE.split(text) if not _NOT_HELD.search(clause) for y in _years(clause)}


def _supported(
    place_texts: List[str], recorded: List[Set[int]], came_out: Set[int], author: str, title: str, need_dates: bool
) -> bool:
    there = [years for text in place_texts if (years := _years_there(text))] + [years for years in recorded if years]
    if came_out and there and min(min(years) for years in there) > max(came_out):
        return False
    for sentence in (s for text in place_texts for s in split_sentences(text)):
        if _WORKED.search(sentence) and (_names_the_work(sentence, title, author) or _names_the_series(sentence, title)):
            dated = {y for clause in _CLAUSE.split(sentence) if not re.search(r"\bmuseum\b|\bopened\b", clause, re.I)
                     for y in _years(clause)}
            if dated or not need_dates:
                return True
    return any(
        len(years) > 1 and min(years) <= year <= max(years) + _WRITING_YEARS for years in there for year in came_out
    )


def _published(payload: object) -> str:
    data = as_data(payload)
    return str(data.get("book_published") or "") if isinstance(data, dict) else ""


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
    came_out: Optional[Set[int]] = None
    weakened, left = [], []
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if not isinstance(stop, dict):
                continue
            fields = {f: stop[f] for f in ("book_hook", "notes", "reason") if isinstance(stop.get(f), str)}
            claims = {
                f: [s for s in split_sentences(text) if is_writing_claim(s, author, title)]
                for f, text in fields.items()
            }
            if not any(claims.values()):
                continue
            own = [r for r in records if names_match(stop.get("name"), r.get("name"), author.split())]
            about = [str(t or "") for r in own for t in (r.get("connection") or r.get("type"), r.get("written_here"))]
            recorded = [_recorded_years(r.get("author_years")) for r in own]
            if came_out is None:  # most journeys make no such claim: read the research only then
                came_out = publication_years((t for p in payloads for t in strings(p)), title, author)
                came_out |= {y for p in payloads for y in _years(_published(p))}
            if _supported(about, recorded, came_out, author, title, need_dates=mode == "dates"):
                continue
            if _may_be_a_series(title, [*about, *(s for found in claims.values() for s in found)]):
                continue
            changed = _without_claims(stop, claims, about, author, title)
            if changed is None:
                left.append(stop.get("name"))
                continue
            stop.update(changed)
            weakened.append(stop.get("name"))
    if weakened:
        logger.warning("writing_claims_weakened", count=len(weakened), stops=weakened)
    if left:
        logger.warning("writing_claims_left_uncut", count=len(left), stops=left)
    return itinerary


def _without_claims(stop: dict, claims: Dict[str, List[str]], about: List[str], author: str, title: str) -> Optional[dict]:
    """The stop's changed fields, or None when a claim cannot be cut without leaving a fragment."""
    changed: dict = {}
    for field, found in claims.items():
        if not found:
            continue
        rest = [s for s in split_sentences(stop[field]) if s not in found]
        if not all(_is_whole(s) for s in (*rest, *found)):
            return None
        if rest or field != "reason":
            changed[field] = " ".join(rest) or None
            continue
        # A stop needs a reason, and this claim was all it had.
        own = [t.strip() for t in about if len(t.split()) > 3 and not is_writing_claim(t, author, title)]
        reason = own[0] if own else _without_its_place(found[0])
        if reason is None:
            return None
        changed.update(reason=reason, match_type="vibe", grounding_source=None)
        if "book_hook" in stop:
            changed["book_hook"] = None
    return changed


def _without_its_place(claim: str) -> Optional[str]:
    """"Dickens wrote the novel while working here." -> "Dickens wrote the novel."; None when too little is left."""
    cut = _CUT_PLACE.sub("", claim).rstrip(" .,;:")
    if len(cut.split()) < 4 or not _WROTE.search(cut) or words(cut)[-1] in _DANGLING or not _is_whole(cut):
        return None
    return cut + "."

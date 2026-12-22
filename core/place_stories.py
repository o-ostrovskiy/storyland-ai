"""Films and series for a place, beside its books (storyland-team-os#78).

``PlaceStoryResolver`` is the ``PlaceToBookResolver`` the API serves. It answers the
books exactly as its parent does and adds ``stories``: films and series, each marked
``set_here``, ``filmed_here`` or both.

The two searches run side by side, each with its own agents, session and cache entry:

* a film search that fails or finds nothing changes nothing about the books, and a slow one
  holds them for ``STORIES_WAIT_SECONDS`` at most, then goes on and is saved;
* the films' key is ``place2story:v1:<prompt version>:<normalized place>``, in the
  same store and with the same lifetimes as the books' key.

``stories`` is None when nobody looked, or when the search could not be completed. An
empty list means that the search ran and found no film. The two are never mixed.

The claim is the risk here. "Set in" and "filmed in" read alike to a model, so a title
stays only when the researcher's own line for it, word for word in the grounded research,
makes that very claim about this place (``supports_claim``). Both claims can be true of one
title; each then needs a line of its own. A claim without one is left out, never read out
of the other, and a title with neither is dropped. Whether the title exists is checked by
the gateway, against TMDB.
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
import uuid
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from google.adk.tools import google_search
from google.genai import types

from agents.orchestrator import create_place_to_story_workflow
from agents.place_to_story_agent import CLAIM_LINE, PLACE_TO_STORY_OUTPUT_KEY, STORY_RESEARCHER, claim_lines
from agents.prompts import CURRENT_PROMPT_VERSION, prompt_message
from common.logging import get_logger
from common.place_text import place_for_prompt
from models.place_story import SCREEN_CLAIMS, PlaceStories, PlaceStoryCandidate, ScreenClaim
from models.place_to_book import PlaceToBookResult
from models.work import MAX_WORK_YEAR, MIN_WORK_YEAR

from .extraction import is_title_grounded
from .place_to_book import (
    _FUNCTION_WORDS,
    _NO_AUTHOR,
    _NOT_FOUND_TTL_SECONDS,
    _SUFFIX_COUNTRY,
    APP_NAME,
    PLACE_TO_BOOK_TTL_SECONDS,
    WHY_MIN_SHARE,
    PlaceToBookResolver,
    _fold,
    _repeats_place,
    _title_key,
    add_token_usage,
    normalize_place,
)
from .run_harness import RunCapture, collect_token_usage, pump_events

logger = get_logger("storyland.core.place_stories")

_CACHE_KEY_PREFIX = "place2story:v1:"
# The prompt asks for at most 8; the gateway checks at most 8 against TMDB.
MAX_STORIES = 8
# One film search, from start to finish: it is stopped after this.
STORIES_TIMEOUT_SECONDS = 90.0
# How long finished books wait for their films. The two searches start together. A film search
# that needs longer goes on and is saved for the next request.
STORIES_WAIT_SECONDS = 8.0
# Runs of the film workflow before "couldn't check". In the eval of 2026-12-22 the
# researcher searched in 9 of 27 tries, and a search costs far more than a try without one.
_SEARCH_TRIES = 4
# A film search that failed is not paid for again within this time.
_FAILED_TTL_SECONDS = 10 * 60

# The place name counts only while the sentence is still saying where: "set in King's Landing, for which
# Dubrovnik stands in" and "set in London, not Paris" stop before the second name.
_CLAIM_ENDS = frozenset(
    "but although though while whereas which where not never no as for before after then instead rather near outside "
    "based inspired modeled modelled like stand stands stood standing double doubles doubled doubling premiered "
    "premieres released".split()
)
_NEGATIONS = frozenset("no not never none neither nor cannot".split())
_WHERE = frozenset("in on at across throughout around between within along during against inside".split())
_FILMED = frozenset("filmed filming shot shooting".split())
_ADVERBS = frozenset("almost both".split())
# Letters that Unicode does not decompose into a base letter and an accent.
_LETTERS = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "æ": "ae", "Æ": "Ae", "ß": "ss"})


def story_cache_key(place: str) -> str:
    return f"{_CACHE_KEY_PREFIX}{CURRENT_PROMPT_VERSION}:{normalize_place(place)}"


class _Word(NamedTuple):
    text: str  # lower case, without accents
    name: bool  # written with a capital
    joined: bool  # only a space separates it from the word before


def _read(text: object) -> List[_Word]:
    """The words of ``text`` in order; "St." is "saint", "isn't" is "isn" and "not"."""
    plain = unicodedata.normalize("NFKD", text if isinstance(text, str) else "").translate(_LETTERS)
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    plain = re.sub(r"(?<=\w)n['’]t\b", "n not", plain)
    out, end = [], 0
    for m in re.finditer(r"\w+", plain):
        word, gap = m.group(), plain[end:m.start()]
        saint = out and out[-1].text == "saint" and gap == ". "
        text_ = "saint" if word.casefold() == "st" else word.casefold()
        out.append(_Word(text_, word[0].isupper(), bool(saint) or (bool(out) and gap.isspace())))
        end = m.end()
    return out


def _words(text: object) -> List[str]:
    return [w.text for w in _read(text)]


def _find(needle: List[str], words: List[str], start: int = 0) -> int:
    """Where ``needle`` stands in ``words`` as one unbroken run, or -1."""
    size = len(needle)
    return next((i for i in range(start, len(words) - size + 1) if needle and words[i:i + size] == needle), -1)


def _place_name(place: str) -> Tuple[List[str], List[str]]:
    """The place's own name and what the reader put after the comma: "Portland, Maine" is
    (["portland"], ["maine"]). "City" goes only when a name of two words is left: New York
    City is New York, and Kansas City is not Kansas."""
    head, *rest = (part.strip() for part in place_for_prompt(place).split(","))
    name = _words(re.sub(r"^(the |(city|state|province|region) of )+", "", head, flags=re.IGNORECASE))
    if len(name) > 1 and name[-1] in ("state", "province", "region"):
        name = name[:-1]
    if len(name) > 2 and name[-1] == "city":
        name = name[:-1]
    return name, _words(rest[0]) if rest else []


def _other_region(typed: List[str], after: List[_Word]) -> bool:
    """True when the sentence puts the name in another region than the reader did:
    "Portland, Oregon" for "Portland, Maine"."""
    if not typed or not after or not after[0].name or after[0].joined:
        return False
    if [w.text for w in after[:len(typed)]] == typed:
        return False
    said = next((_SUFFIX_COUNTRY[" ".join(w.text for w in after[:n])] for n in (2, 1)
                 if " ".join(w.text for w in after[:n]) in _SUFFIX_COUNTRY), None)
    meant = _SUFFIX_COUNTRY.get(" ".join(typed))
    if meant is None:
        return True
    # A country was typed: only another known country contradicts it ("Portland, Oregon" is in the USA).
    return said is not None and said.split("-")[0] != meant.split("-")[0]


def _claim_at(words: List[str], i: int) -> Tuple[Optional[str], int]:
    """The claim that starts at word ``i``, and where its location starts."""
    if words[i] in _FILMED:
        return "filmed_here", i + 1
    if words[i] in ("take", "takes", "taking", "took") and words[i + 1:i + 2] == ["place"]:
        return "set_here", i + 2
    if words[i] in ("unfold", "unfolds", "unfolded", "unfolding"):
        return "set_here", i + 1
    if words[i] == "set":
        for at in range(i + 1, min(i + 4, len(words))):
            if words[at] in _WHERE:
                return "set_here", at + 1
            if not (words[at].endswith("ly") or words[at] in _ADVERBS):
                break
    return None, i


def claims_about(text: str, place: str) -> set:
    """Which claims ``text`` makes about ``place``. Each claim phrase owns the words up to the
    next one or to a word that ends it, and the place must stand there under its whole name:
    not "New York" for York, nor "Portland, Oregon" for Portland, Maine."""
    name, typed_region = _place_name(place)
    read = _read(text)
    words = [w.text for w in read]
    claims: set = set()
    if not name:
        return claims
    for i in range(len(words)):
        claim, start = _claim_at(words, i)
        if claim is None or _NEGATIONS & set(words[max(0, i - 3):i]):
            continue
        end = next((k for k in range(start, len(words)) if words[k] in _CLAIM_ENDS or _claim_at(words, k)[0]), len(words))
        at = _find(name, words[:end], start)
        while at >= 0:
            before, after = read[at - 1], read[at + len(name):]
            longer = (read[at].joined and before.name and before.text != "the") or (
                bool(after) and after[0].joined and after[0].name
            )
            if not longer and not _other_region(typed_region, after):
                claims.add(claim)
                break
            at = _find(name, words[:end], at + 1)
    return claims


def supports_claim(claim: ScreenClaim, evidence: str, title: str, place: str, research: str) -> bool:
    """True when ``evidence`` stands word for word in one line of the research, names the
    title, and then says exactly this about the place."""
    words, title_words = _words(evidence), _words(title)
    at = _find(title_words, words)
    if at < 0 or not any(_find(words, _words(line)) >= 0 for line in research.splitlines()):
        return False
    # Only what follows the title can be the claim: Casablanca is set in Casablanca.
    rest = at + len(title_words)
    if _NEGATIONS & set(words[:at] + words[rest:]):
        return False
    return claim in claims_about(_after_words(evidence, rest), place)


def _after_words(text: str, count: int) -> str:
    """``text`` after its first ``count`` words."""
    ends = [m.end() for m in re.finditer(r"\w+(?:['’]t\b)?", text)]
    return text[ends[count - 1]:] if 0 < count <= len(ends) else text


class _Work(NamedTuple):
    """Which film or series a passage of the research speaks about."""

    year: int
    kind: Optional[str]  # None when the passage does not say


_YEAR = re.compile(r"\b(?:18|19|20|21)\d\d\b")
_SERIES_WORD = re.compile(r"\b\w*series\b|\bseason", re.IGNORECASE)
_FILM_WORD = re.compile(r"\b(?:films?|movies?)\b", re.IGNORECASE)
_SECTION = re.compile(r"^[\W\d_]*(?:the |tv |television )?(?:films?|movies?|\w*series|shows?)[\W_]*$", re.IGNORECASE)
# What may stand between a title and its year, or right after the title: anything else makes it a longer
# title ("Highlander: Endgame"). A film's year can also open a sentence ("Once is a 2007 film").
_AFTER_TITLE = re.compile(r"[\s*_\"”’»]*(?:[(,\[–—-]|(?:is|was|film|movie|series|tv)\b|(?:18|19|20|21)\d\d\b)", re.IGNORECASE)


def _kind_word(text: str) -> Optional[str]:
    """"film" or "series" when ``text`` says one of them and not both."""
    said = {k for k, word in (("film", _FILM_WORD), ("series", _SERIES_WORD)) if word.search(text)}
    return said.pop() if len(said) == 1 else None


def _named_work(line: str, title: str, section: Optional[str]) -> Optional[_Work]:
    """The work that ``line`` introduces under exactly this title, with its year: "**In Cold
    Blood** (Film, 1967)". None when it names another title or no year."""
    spelled = r"[\W_]+".join(re.escape(w) for w in re.findall(r"\w+", title))
    start = re.match(rf"[\W\d_]*(?:SET|FILMED)?[\W_]*(?:the\s+)?{spelled}(?!\w)", line, re.IGNORECASE) if spelled else None
    if start is None or not _AFTER_TITLE.match(line, start.end()):
        return None
    year = _YEAR.search(line, start.end())
    if year is None:
        return None
    # The kind stands beside the year: "(Film, 1967", "(1967 film)", "is a 1967 crime film".
    beside = line[start.end():year.end()] + " ".join([""] + line[year.end():].split()[:2])
    return _Work(int(year.group()), _kind_word(beside) or section)


def line_works(research: str, title: str) -> List[Optional[_Work]]:
    """For each SET and FILMED line, the work called ``title`` that it speaks about.

    A line can name the year itself. If not, it belongs to the heading of its own passage: the
    text between the claim lines before it and itself. None when that text does not say
    which work it means, or names two.
    """
    works: List[Optional[_Work]] = []
    heading: set = set()
    section: Optional[str] = None
    after_claims = False
    for line in research.splitlines():
        if CLAIM_LINE.match(line):
            own = _named_work(line, title, section) if _year_beside_title(line, title) else None
            works.append(own or (next(iter(heading)) if len(heading) == 1 else None))
            after_claims = True
        elif line.strip():
            if after_claims:
                heading, after_claims = set(), False
            if _SECTION.match(line):
                section = _kind_word(line)
            work = _named_work(line, title, section)
            if work is not None:
                heading.add(work)
    return works


def _year_beside_title(line: str, title: str) -> bool:
    """True for "SET: In Cold Blood (1967) is set in …": the year is the work's, not the story's."""
    spelled = r"[\W_]+".join(re.escape(w) for w in re.findall(r"\w+", title))
    return re.search(rf"{spelled}[\s*_\"”’»]*\([^)]*\b(?:18|19|20|21)\d\d\b[^)]*\)", line, re.IGNORECASE) is not None


def _speaks_about(work: Optional[_Work], draft: dict) -> bool:
    """True when the line's work is the draft's: the same year, and not the other kind."""
    return work is not None and work.year == draft.get("year") and work.kind in (None, draft["kind"])


_LINE_FIELD: Dict[ScreenClaim, str] = {"set_here": "set_line", "filmed_here": "filmed_line"}


def clean_stories(drafts: List[dict], research: str, place: str) -> List[PlaceStoryCandidate]:
    """The drafts whose title the research confirms with at least one proven claim, each title once.

    ``research`` is the text of a researcher that really searched. Each claim needs a line of
    its own (``supports_claim``) that speaks about this very work and not another one of the same
    name (``line_works``); one without it is left out and the other stands alone. A
    detail the research does not hold is removed and the title stays: a year, a creator, a
    location, a sentence. So is a sentence that makes an unproven claim about the place.
    """
    words = frozenset(_words(research))
    numbered = claim_lines(research)

    def line(number: Optional[int]) -> str:
        return numbered[number - 1].strip() if number and 0 < number <= len(numbered) else ""

    kept: Dict[tuple, PlaceStoryCandidate] = {}
    for draft in drafts:
        title = draft["title"].strip()
        lines = {claim: line(draft.get(field)) for claim, field in _LINE_FIELD.items()}
        works = line_works(research, title)
        claims = [
            c for c in SCREEN_CLAIMS
            if lines[c]
            and _speaks_about(works[draft[_LINE_FIELD[c]] - 1], draft)
            and supports_claim(c, lines[c], title, place, research)
        ]
        unproven = [c for c in SCREEN_CLAIMS if lines[c] and c not in claims]
        if unproven or not claims:
            logger.info("place_story_claim_dropped", title=title, unproven=unproven, kept=claims)
        if not claims:
            continue
        year = draft.get("year")
        if year is not None and not (MIN_WORK_YEAR <= year <= MAX_WORK_YEAR and str(year) in words):
            year = None
        creator = (draft.get("creator") or "").strip()
        if _NO_AUTHOR.search(creator) or not is_title_grounded(_fold(creator), words):
            creator = ""
        maps_to = (draft.get("maps_to") or "").strip() or None
        if maps_to and (_repeats_place(maps_to, place) or not set(_words(maps_to)) <= set(_words(lines[claims[0]]))):
            maps_to = None
        why = (draft.get("why_it_fits") or "").strip()
        evidence = set(_words(why)) - set(_words(place)) - _FUNCTION_WORDS
        if (
            not evidence
            or len(evidence & words) < WHY_MIN_SHARE * len(evidence)
            or claims_about(why, place) - set(claims)
        ):
            why = ""
        story = PlaceStoryCandidate(
            kind=draft["kind"], title=title, creator=creator, year=year,
            screen_claims=claims, why_it_fits=why, maps_to=maps_to,
        )
        key = (story.kind, _title_key(title), year)
        first = kept.get(key)
        if first is not None:
            # The formatter listed the title once per line: one title, both claims.
            both = [c for c in SCREEN_CLAIMS if c in first.screen_claims or c in claims]
            base = story if claims[0] == both[0] and first.screen_claims[0] != both[0] else first
            story = base.model_copy(update={"screen_claims": both})
        kept[key] = story
    return list(kept.values())[:MAX_STORIES]


def _drafts(value: Any) -> Optional[List[dict]]:
    """The formatter's list, or None when its answer is missing or malformed."""
    try:
        value = json.loads(value) if isinstance(value, str) else value
        return [s.model_dump() for s in PlaceStories.model_validate(value).stories]
    except Exception:  # noqa: BLE001 - an unreadable answer is "couldn't check"
        return None


class PlaceStoryResolver(PlaceToBookResolver):
    """The books of a place, and its films and series.

    ``with_variant`` returns the parent class: the Wikidata comparison is about books.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The eval raises this, so that it scores every film search that ends.
        self.stories_wait_seconds = STORIES_WAIT_SECONDS
        # Film searches under way, by cache key: two requests for one place share one.
        self._searches: Dict[str, asyncio.Task] = {}

    def close(self) -> None:
        for search in self._searches.values():
            search.cancel()
        super().close()

    async def resolve(
        self, place: str, cache_only: bool = False, place_qid: Optional[str] = None
    ) -> PlaceToBookResult:
        key = story_cache_key(place)
        usable = bool(normalize_place(place) and place_for_prompt(place))
        saved, stories = await self._read_stories(key) if usable else (True, None)
        search = None if saved or cache_only else self._start_search(key, place)
        result = await super().resolve(place, cache_only=cache_only, place_qid=place_qid)
        if result.names_invented_place:
            # The book researchers found that nobody can travel there.
            if search is not None:
                search.cancel()
                await asyncio.wait({search})
            stories = []
            await self._write_stories(key, stories)
        elif search is not None:
            # ``wait`` never cancels it: a search that needs longer is saved when it ends.
            done, _ = await asyncio.wait({search}, timeout=self.stories_wait_seconds)
            if done and not search.cancelled():
                stories = search.result()
            else:
                logger.info("place_stories_not_ready", place=normalize_place(place))
        if cache_only and not result.cached:
            stories = None  # a miss says nothing, about films either
        return result.model_copy(update={"stories": stories})

    def _start_search(self, key: str, place: str) -> asyncio.Task:
        search = self._searches.get(key)
        if search is None:
            search = asyncio.create_task(self._search_and_save(key, place))
            self._searches[key] = search
            search.add_done_callback(lambda _: self._searches.pop(key, None))
        return search

    async def _search_and_save(self, key: str, place: str) -> Optional[List[PlaceStoryCandidate]]:
        """One bounded film search. Never raises: a failure is None, "couldn't check"."""
        stories = None
        try:
            stories = await asyncio.wait_for(self._find_stories(place), STORIES_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - the reader still gets the books
            logger.warning("place_stories_failed", place=normalize_place(place), error=type(exc).__name__)
        await self._write_stories(key, stories)
        return stories

    async def _find_stories(self, place: str) -> Optional[List[PlaceStoryCandidate]]:
        """None = couldn't check. A run whose researcher never searched is no evidence
        either way, so it is repeated, and told why. Each try asks the researcher twice at
        most (``with_search_retry``)."""
        for attempt in range(1, _SEARCH_TRIES + 1):
            drafts, research = await self._run_stories(place, again=attempt > 1)
            if research:
                break
            logger.warning("place_stories_no_search", place=normalize_place(place), attempt=attempt)
        if drafts is None or not research:
            return None
        stories = clean_stories(drafts, research, place)
        # For the eval, which reads what the claim check dropped. Never read by the API.
        self.last_run["stories_trace"] = {"research": research, "drafts": drafts, "cited": self.last_run.get("stories_cited")}
        logger.info("place_stories_resolved", place=normalize_place(place), found=len(drafts), kept=len(stories))
        return stories

    async def _run_stories(self, place: str, again: bool = False) -> Tuple[Optional[List[dict]], str]:
        """One run: the formatter's drafts, and the research when it was really searched."""
        workflow = create_place_to_story_workflow(self._model, google_search, place=place)
        session_id, user_id = str(uuid.uuid4()), "place2story"
        await self._session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id, state={}
        )
        plugin = self._create_langfuse_plugin()
        capture = RunCapture()
        try:
            async for _ in pump_events(
                self._build_runner(workflow, plugin),
                user_id=user_id,
                session_id=session_id,
                message=types.Content(role="user", parts=[types.Part(text=prompt_message("place_to_story_again" if again else "place_to_story"))]),
                agent_steps={},
                capture=capture,
                capture_authors=(STORY_RESEARCHER,),
            ):
                pass
        finally:
            usage = await collect_token_usage(plugin)
            # Apart from the books' own numbers, which the variant table compares.
            self.last_run["stories_token_usage"] = add_token_usage(self.last_run.get("stories_token_usage"), usage)
        session = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )
        drafts = _drafts(session.state.get(PLACE_TO_STORY_OUTPUT_KEY)) if session is not None else None
        self.last_run["stories_search_queries"] = (
            self.last_run.get("stories_search_queries", 0) + len(capture.queries_for(STORY_RESEARCHER))
        )
        self.last_run["stories_cited"] = capture.cited_texts.get(STORY_RESEARCHER, [])
        research = capture.text_for(STORY_RESEARCHER) if capture.searched(STORY_RESEARCHER) else ""
        return drafts, research.strip()

    async def _read_stories(self, key: str) -> Tuple[bool, Optional[List[PlaceStoryCandidate]]]:
        """(whether an entry is saved, its films). A saved None is a search that failed
        moments ago. An entry that cannot be read counts as not saved."""
        try:
            entry = await self._cache.get(key)
            if entry is None:
                return False, None
            films = entry["stories"]
            return True, None if films is None else [PlaceStoryCandidate.model_validate(s) for s in films]
        except Exception as exc:  # noqa: BLE001 - a bad entry must never fail the request
            logger.warning("place_stories_cache_unreadable", error=str(exc))
            return False, None

    async def _write_stories(self, key: str, stories: Optional[List[PlaceStoryCandidate]]) -> None:
        ttl = PLACE_TO_BOOK_TTL_SECONDS if stories else _NOT_FOUND_TTL_SECONDS
        if stories is None:
            ttl = _FAILED_TTL_SECONDS
        films = None if stories is None else [s.model_dump() for s in stories]
        try:
            await self._cache.set(key, {"stories": films}, ttl_seconds=ttl)
        except Exception as exc:  # noqa: BLE001 - the reader still gets this answer
            logger.warning("place_stories_cache_write_failed", error=str(exc))

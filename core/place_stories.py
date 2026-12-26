"""Films and series for a place, beside its books (storyland-team-os#78).

``PlaceStoryResolver`` is the ``PlaceToBookResolver`` the API serves. It answers the
books exactly as its parent does and adds ``stories``: films and series, each marked
``set_here``, ``filmed_here`` or both.

The two searches run side by side, each with its own agents, session and cache entry:

* a film search that fails or finds nothing changes nothing about the books, and a slow one
  holds them for ``STORIES_WAIT_SECONDS`` at most, then goes on and is saved;
* the films' key is ``place2story:v2:<prompt version>:<normalized place>``, in the
  same store and with the same lifetimes as the books' key.

``stories`` is None when nobody looked, or when the search could not be completed. An
empty list means that the search ran and found no film. The two are never mixed.

The claim is the risk here. "Set in" and "filmed in" read alike to a model, so a title
stays only when the researcher's own line for it, word for word in the grounded research,
makes that very claim about this place (``supports_claim``). Both claims can be true of one
title; each then needs a line of its own. A claim without one is left out, never read out
of the other, and a title with neither is dropped. Whether the title exists is checked by
the gateway, against TMDB.

That line is the researcher's own, so it cannot prove itself: in the eval of 2026-12-22 it was
wrong for 10 of 117 labels. A claim therefore also needs a sentence of the title's Wikipedia
article that says the same (``article_evidence``, storyland-ai-private#185). When Wikipedia
cannot be read, the whole film answer is "couldn't check".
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
from agents.prompts import prompt_message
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
from .cache_version import flow_prompt_label
from .run_harness import RunCapture, collect_token_usage, pump_events
from .wikipedia import Article, ScreenTitle, WikipediaClient

logger = get_logger("storyland.core.place_stories")

# v2: every label is confirmed by Wikipedia. An answer saved under v1 is not, so it is never read.
_CACHE_KEY_PREFIX = "place2story:v2:"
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
    return f"{_CACHE_KEY_PREFIX}{flow_prompt_label('place_to_story')}:{normalize_place(place)}"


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


# --- the claim in the title's Wikipedia article ----------------------------------------------
#
# These rules name what is accepted, and everything else is no evidence. A list of what to refuse was
# tried first: on 327 articles that it had not been written for it let about 20 false labels through
# (*The Queen's Gambit* "filmed in Moscow", for which Berlin stood in).

_STORY_SECTION = re.compile(r"plot|premise|synopsis|\bstory(?!board)|summary|\bsetting|overview|episodes|series elements", re.IGNORECASE)
_FILMING_SECTION = re.compile(r"production|filming|photography|locations?\b|shooting|development|making", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"”’']?\s+(?=[\"“‘*⟦]?\w)|\n+")
# "Production > Setting" and "Themes" weigh drafts, source novels and real events.
_NOT_THE_STORY = re.compile(
    r"production|development|conception|writing|background|release|reception|legacy|themes|analysis|accuracy|inaccurac|histor|adaptation"
    r"|differences|spin-?off|sequel|remake|cast|characters|crossover|soundtrack|music|other media|franchise", re.IGNORECASE)
# An article's first section tells of the story, the shoot and the release in turn. A sentence there
# is about the story when it says so and speaks of neither of the others.
_TELLS_STORY = re.compile(
    r"\b(?:follow|focus|cent(?:er|r)|revolv|tell|star(?:s|ring)\b|chronicl|depict|portray|concern|deals?\b)\w*"
    r"|\b(?:about|story|plot)\b|^in the (?:film|movie|series|show)\b", re.IGNORECASE)
_TELLS_MAKING = re.compile(
    r"\bfilm(?:ed|ing)\b|\bshot\b|\bshoot|photograph|premier|festival|releas|screened|screening|theat(?:er|re)|broadcast"
    r"|\bair(?:ed|s)\b|box office|studio|adapted|production", re.IGNORECASE)
# The same for a part about the story, where people do get shot and go to the theater.
_ABOUT_THE_SHOOT = re.compile(r"\bfilming\b|\bfilmed\b|photography|reshoots|\bproduction\b|premiered|episodes? (?:was|were)\b", re.IGNORECASE)
# What was planned or weighed is not what was done.
_NOT_DONE = re.compile(
    r"\b(?:plan(?:s|ned|ning)?|intend\w*|consider\w*|hope[ds]?|hoping|want(?:s|ed)?|scouted|would have|propos\w+|instead|scheduled|slated"
    r"|initially|originally|projected|expected|supposed|due to (?:begin|start|be)|rumou?red|reportedly|allegedly|will|could|might|cancel\w*"
    r"|believ\w*|think|thought|myth|assum\w*|contrary|mistaken\w*|claim\w*|cut from|deleted|not used|unused|scrapped|abandoned)\b",
    re.IGNORECASE)
_LOCATED = _WHERE - {"during", "against", "between", "along"}
_LISTS = frozenset("including include includes included".split())
_PREPOSITIONS = _WHERE | _LISTS | frozenset("to of from into for with by about toward towards through via near outside".split())
_AREAS = frozenset(
    "streets alleys city town outskirts heart center centre suburbs suburb district districts neighborhood neighbourhood "
    "northside southside side end hometown capital part parts port area areas region island islands coast".split())
_STORY_WORDS = frozenset(
    "story stories plot film movie series show action events narrative it episode episodes season drama comedy thriller sitcom "
    "romance musical miniseries programme program script".split())
_ALSO_STATES = frozenset({"new york", "washington"})
_NEW_YORK_BOROUGHS = frozenset("manhattan brooklyn queens bronx harlem island".split())
_LIVES = frozenset("live lives living lived resides residing".split())
_ARRIVALS = frozenset(
    "travel travels traveling travelling traveled travelled move moves moving moved go goes going went come comes came arrive "
    "arrives arrived return returns returning returned relocate relocates relocated fly flies flew flown head heads journey "
    "journeys sent flee flees fled ride migrates".split())
# Before a place in the story: it lies in the past, in a wish or in another work.
_NOT_NOW = frozenset(
    "after since before following until had having born plan plans planned planning want wants wanted dream dreams dreaming will "
    "dreamed hope hopes hoping hoped refuse refuses refused invited offered prepares preparing decides considers considering "
    "inspired based would could might if like death died originally initially supposed about veteran instead rather than without avoid".split())
_MADE = frozenset(
    "taken made painted written bought stolen built printed published produced invented recorded filmed shot found sold manufactured "
    "composed discovered buried hidden".split())
_PARTICLES = frozenset("de di da do du del della des".split())
# Small words inside a list of names or one long name.
_IN_NAMES = frozenset("and the of de do da das dos del della di la le les".split())
# "In post-war Rome", "in a dystopian future Los Angeles": the words between "in" and the place that change nothing.
_DESCRIBES = _AREAS | frozenset(
    "a an s post pre war modern day present contemporary future dystopian fictional fictionalized alternative alternate real occupied "
    "downtown central inner north south east west northern southern eastern western greater nearby suburban rural late early mid "
    "medieval ancient victorian colonial wartime communist deprived poor working class neighboring neighbouring studios studio cities towns".split())
# "Where Barker's story revolved around Liverpool, Rose chose …", "Niccol's original spec script was set in …".
_ANOTHER_STORY = re.compile(r"^\W*(?:where|whereas|while|unlike)\b[^,]*\b(?:story|novel|book|original)\b|\boriginal (?:\w+ )?(?:script|screenplay|story|draft|idea|concept)|\bdrafts?\b", re.IGNORECASE)
# Another work, or a thing that is not the film itself. "otherwork" is a title in italics (_other_works).
_OTHER_WORK = frozenset(
    "otherwork successor sequel sequels prequel prequels remake remakes spin spinoff spinoffs spins crossover video videos trailer trailers teaser "
    "novel novels novella book books memoir comic comics play original previous previously earlier documentary featurette commercial "
    "soundtrack score album concert game parody another".split())
_ORDINALS = frozenset("first second third fourth fifth next new last later".split())
_WHOLE_WORKS = frozenset("film films movie movies".split())
# Before the words of the shoot: nobody shot there, or nobody was let to.
_UNDONE = _NEGATIONS | frozenset(
    "nothing without rather than avoid avoids avoided avoiding ban banned prevented refused refuse denied deny permission permissions "
    "permit permits unable impossible if whether would could might discouraged stopped lieu".split())
_WHAT_IS_SHOT = frozenset(
    "film films movie series season seasons show pilot episode episodes scene scenes sequence sequences exteriors exterior "
    "interiors interior production crew photography filming it parts portions segments shots reshoots footage".split())
_BE = frozenset("is are was were been being".split())
_BEGINS = frozenset("began begin begins started starts commenced took takes occurred occurs continued continues resumed wrapped concluded ended finished lasted".split())
_GOES_ON = _BEGINS | frozenset("taking taken place moved happened was were being conducted completed done carried".split())
_MONTHS = frozenset("january february march april may june july august september october november december spring summer autumn fall winter".split())
# The only other words that may stand between the shoot and the place. "To look like", "standing in for",
# "as", "with a cast from" and any verb that is not here end the claim.
_BETWEEN = _GOES_ON | _WHERE | _LISTS | _IN_NAMES | _MONTHS | _AREAS | frozenset(
    "a an s out also both either then again once back primarily mainly mostly largely partly partially principally entirely exclusively "
    "extensively completely chiefly predominantly almost solely simultaneously later first location locations various several "
    "different many numerous other places sites studio studios soundstage soundstages stage stages lot mid early late end "
    "beginning middle following year years month months week weeks day days nine ten two three four five six seven eight from to until "
    "till by over such well surrounding greater nearby downtown central northern southern eastern western north south east west "
    "historic former actual real suburban residential black white university hotel church street".split())
# The same before the first "in" or "at": "filming for the first season began in".
_BEFORE_WHERE = frozenset(
    "for this it its season seasons series pilot episode episodes film scene scenes sequence sequences second third fourth fifth sixth seventh eighth ninth "
    "live action segments majority most some".split())
# What may follow a place name. "New York con man" and "the Tokyo office" are no places.
_AFTER_PLACE = _PREPOSITIONS | _IN_NAMES | _BE | _BEGINS | _MONTHS | frozenset(
    "or but where when while who whose whom as that which has have had s until till before after between under over he she they his her "
    "their its a an then also without because so if since using starting beginning along against upon only next this both during not "
    "despite although though whereas just once again alone together starring".split())
_US_AND_CANADA = frozenset(
    "alabama alaska arizona arkansas california colorado connecticut delaware florida georgia idaho illinois indiana iowa kansas kentucky "
    "louisiana maine maryland massachusetts michigan minnesota mississippi missouri montana nebraska nevada ohio oklahoma oregon "
    "pennsylvania tennessee texas utah vermont virginia wisconsin wyoming ontario".split()) | frozenset(
    {"new york", "new mexico", "new hampshire", "new jersey", "north carolina", "south carolina", "west virginia", "north dakota", "south dakota"})
_HAS_NAMESAKES = frozenset("ontario texas georgia ohio kentucky tennessee alabama massachusetts hampshire mississippi idaho maine".split())
# World cities with a namesake in America: typed alone, they are never the namesake.
_FAR_FROM_AMERICA = frozenset(
    "paris london rome athens berlin vienna dublin moscow naples venice florence milan madrid lisbon cairo manchester birmingham oxford "
    "cambridge bath edinburgh glasgow belfast amsterdam warsaw prague odessa geneva cordoba toledo seville valencia lima delhi melbourne "
    "sydney hamburg dresden frankfurt stockholm oslo copenhagen budapest bristol york liverpool plymouth alexandria".split())


def _place_in(read: List[_Word], name: List[str], region: List[str], start: int, end: int) -> List[int]:
    """Where the place itself stands between two words: not "New York Yankees", "South Dublin", "a Tokyo
    detective" or the Portland of another region. New York City is New York; Kansas City is not Kansas."""
    words, out = [w.text for w in read], []
    at = _find(name, words[:end], start)
    while at >= 0:
        before, after = read[at - 1] if at else None, read[at + len(name):]
        city = len(name) > 1 and bool(after) and after[0].joined and after[0].text == "city"
        if city:
            after = after[1:]
        # "Lake George, New York" is the state; "Brooklyn, New York" is the city.
        state = (
            " ".join(name) in _ALSO_STATES and not city
            and before is not None and before.name and not read[at].joined and before.text not in _NEW_YORK_BOROUGHS
            and before.text not in _MONTHS
            and not (after and after[0].text == "d")  # Washington, D.C.
        )
        # "The Olympic Peninsula of Washington": without "D.C." it may always be the state.
        state = state or (name == ["washington"] and not (after and after[0].text == "d"))
        longer = (
            before is not None and read[at].joined
            # "The Café de Paris" is in London.
            and (before.text in ("a", "an") or (before.text in _PARTICLES and at > 1 and read[at - 2].name) or (
                # "post-World War II Rome" is Rome.
                before.name and before.text not in _PREPOSITIONS | {"the", "and"} and not re.fullmatch("[ivx]+", before.text)
            ))
        ) or (bool(after) and after[0].joined and (after[0].name or not (after[0].text in _AFTER_PLACE or after[0].text.isdigit())))
        # "Las Vegas, New Mexico" and "Paris, Texas".
        said = next((s for n in (2, 1) if (s := " ".join(w.text for w in after[:n])) in _US_AND_CANADA), None)
        own = " ".join(name)
        namesake = not region and said is not None and not after[0].joined and (
            own in _FAR_FROM_AMERICA or (own == "las vegas" and said != "nevada"))
        # "In Ontario, primarily in Toronto, but also in Hamilton and Cambridge".
        namesake = namesake or (own == "las vegas" and not region and _find(["new", "mexico"], words) >= 0) or (not region and own in _FAR_FROM_AMERICA and any(w.text in _HAS_NAMESAKES and w.name for w in read))
        if not longer and not state and not namesake and not _other_region(region, after):
            out.append(at)
        at = _find(name, words[:end], at + 1)
    return out


def _governed_by(read: List[_Word], start: int, at: int) -> Optional[int]:
    """The preposition that the name at ``at`` hangs on, when only names stand between them: "in Kyoto, Himeji and
    Rome" and "at the Castle of Monsanto, Portugal". None for "in a flashback, Berlin"."""
    for k in range(at - 1, start - 1, -1):
        word = read[k]
        if word.text == "of" and k and not read[k - 1].name and read[k - 1].text not in _AREAS:
            return k  # "a map of London"
        if word.text == "of" and k and read[k - 1].text in _AREAS:
            return k
        if word.text in _PREPOSITIONS and word.text != "of" and not (word.name and k):
            return k
        if not (word.name or word.text in _IN_NAMES or word.text in _DESCRIBES or re.fullmatch(r"\d+(?:s|th|st|nd|rd)?", word.text)):
            return None  # "in Forbes, which dubs Jordan …"
        if not word.name and not read[k + 1].joined and word.text not in _IN_NAMES and word.text != "s":
            return None  # "in a flashback, Berlin …", "in 1996, Jordan …"
    return None


def _says_where(words: List[str], i: int) -> bool:
    """True when the preposition at ``i`` puts something in the name that follows it."""
    return words[i] in _LOCATED or (words[i] == "of" and i > 0 and words[i - 1] in _AREAS)


def _of_another_work(words: List[str]) -> bool:
    return bool(_OTHER_WORK & set(words)) or any(
        (a in _ORDINALS and b in _WHOLE_WORKS) or (a, b) == ("stage", "production") for a, b in zip(words, words[1:]))


def _rest_of_clause(read: List[_Word], start: int) -> List[str]:
    """The words from ``start`` to the next comma: "in Rome for the sequel", but not "in Dublin, and the score …"."""
    end = next((k for k in range(start, len(read)) if not read[k].joined and read[k].text != "s"), len(read))
    return [w.text for w in read[start:end]]


def _some_film(words: List[str]) -> bool:
    """True when the last work these words name is "a film": one that a character watches or a director once saw,
    not "the film", "it" or "the second season". In the opening section "is a 2003 film set in" is the work itself."""
    at = next((k for k in range(len(words) - 1, -1, -1) if words[k] in _WORK_NOUNS), None)
    if at is None or words[at] == "it":
        return False
    before = next((w for w in reversed(words[max(0, at - 4):at]) if w in _DETERMINERS), None)
    return before in ("a", "an", "some", "any", "his", "her", "their") or (before is None and words[at] in _WHOLE_WORKS)


_WORK_NOUNS = frozenset("it film films movie movies series show shows drama comedy thriller sitcom musical miniseries programme program episode story stories script".split())
_DETERMINERS = frozenset("a an some any his her their the this its each".split())


def _shoot_ends(read: List[_Word], start: int) -> int:
    """Where a statement about the shoot, whose location starts after ``start``, stops being one."""
    located = False
    for k in range(start, len(read)):
        word = read[k]
        if word.text in _LOCATED or word.text in _LISTS:
            located = True
        elif word.text == "as":
            around = (read[k - 1].text, read[k + 1].text if k + 1 < len(read) else "")
            if around[0] not in ("such", "well") and around[1] != "well":
                return k
        elif word.name and word.text not in _MONTHS and word.text != "it":
            if not located:
                return k  # "while shooting The Girl with the Dragon Tattoo in Stockholm"
        elif not (word.text in _BETWEEN or re.fullmatch(r"\d+(?:st|nd|rd|th|s)?", word.text) or (not located and word.text in _BEFORE_WHERE)):
            return k
    return len(read)


def _is_shoot(read: List[_Word], i: int) -> bool:
    """True when the word at ``i`` speaks of the shoot of this very work."""
    words = [w.text for w in read]
    word = words[i]
    if word in ("filmed", "shot"):
        j = i - 1
        while j >= 0 and ((words[j].endswith("ly") and words[j] not in ("nearly", "only")) or words[j] in ("also", "both", "then", "all", "almost", "mostly", "often")):
            j -= 1
        if j >= 1 and words[j] == "and" and words[j - 1] in ("set", "filmed", "shot", "produced", "written"):
            j -= 2
        if j < 0:
            return True  # "Filmed in Rome, …", "Set and filmed in Rome, …"
        if words[j] in _BE:
            return bool(_WHAT_IS_SHOT & set(words[max(0, j - 12):j]))
        if words[max(0, j - 2):j] == ["with", "a"]:
            return False  # "back to back with a film shot in Rome"
        return words[j] in _WHAT_IS_SHOT or (not read[j + 1].joined and bool(_WHAT_IS_SHOT & set(words[max(0, j - 8):j + 1])))
    if word in ("filming", "photography", "shooting"):
        return True
    return word == "locations" and bool({"filming", "shooting", "photography"} & set(words[max(0, i - 14):i]))


def _shoot_happened(words: List[str], i: int, at: int, after: int) -> bool:
    """"Filming in Rome" alone may be a wish: it takes "began", "took place" or "with filming in"."""
    if words[i] in ("filmed", "shot"):
        return True
    if words[i] == "locations":
        return bool((_LISTS | {"were", "are"}) & set(words[i + 1:i + 2]))
    return bool(_GOES_ON & set(words[i + 1:at]) or _LISTS & set(words[i + 1:at]) or "with" in words[max(0, i - 3):i] or _BEGINS & set(words[after:after + 1]))


# A semicolon begins a new statement, or goes on with a list: "in McLean, Virginia; and Istanbul".
_PARTS = re.compile(r";\s+(?!(?:(?:and|in|at)\s+)*[A-Z])")


def _filmed_there(sentence: str, name: List[str], region: List[str], lead: bool) -> Optional[bool]:
    """True when the sentence says that scenes were shot in the place, False when it says that none
    were, None when it says neither."""
    said: Optional[bool] = None
    for part in _PARTS.split(sentence):
        read = _read(part)
        words = [w.text for w in read]
        # "Seville was used to represent Cairo": the place, or a list with the place in it, comes first.
        used = next((i for i in range(1, len(words) - 2) if words[i] in ("was", "were") and words[i + 1] == "used" and _used_to_shoot(words[i + 2:i + 9])), 0)
        if used and not _NOT_DONE.search(part) and not (_OTHER_WORK | _UNDONE | _NOT_THE_PLACE) & set(words[:used]):
            first = used
            while first and (read[first - 1].name or words[first - 1] in _IN_NAMES or words[first - 1] in _LOCATED):
                first -= 1
            if _place_in(read, name, region, first, used) and not _of_another_work(_rest_of_clause(read, used)):
                said = True
        for i in range(len(words)):
            if words[i] not in ("filmed", "shot", "filming", "photography", "shooting", "locations"):
                continue
            before = words[max(0, i - 12):i]
            denied = _NEGATIONS & set(words[max(0, i - 7):i]) and "only" not in words[max(0, i - 7):i]
            if denied and _place_in(read, name, region, i + 1, len(words)):
                return False
            if words[i + 1:i + 2] == ["did"] and "not" in words[i + 2:i + 3] and _place_in(read, name, region, i + 1, len(words)):
                return False
            if not _is_shoot(read, i) or _of_another_work(before) or _UNDONE & set(before) or words[i - 1:i] in (["almost"], ["nearly"]) or _NOT_DONE.search(part):
                continue
            if words[i] in ("filmed", "shot") and not lead and _some_film(before):
                continue
            for at in _place_in(read, name, region, i + 1, _shoot_ends(read, i + 1)):
                if _of_another_work(words[i + 1:at] + _rest_of_clause(read, at + len(name))):
                    continue  # "filming for the first film took place in Rome", "was filmed in Rome for the sequel"
                by = _governed_by(read, i + 1, at)
                if by is not None and (_says_where(words, by) or words[by] in _LISTS) and _shoot_happened(words, i, at, at + len(name)):
                    said = True
    return said


# "Footage of London was used": the place itself was not.
_NOT_THE_PLACE = frozenset("footage model models miniature miniatures photograph photographs picture pictures name music map maps image images set sets replica".split())
_SHOT_PARTS = frozenset("scene scenes exterior exteriors interior interiors shot shots sequence sequences filming location".split())


def _used_to_shoot(words: List[str]) -> bool:
    """"used to represent Cairo", "used for a key scene", "used as a stand-in": not "used as the setting" or "for inspiration"."""
    if words[:1] == ["to"]:
        return words[1:2] in (["represent"], ["depict"], ["portray"], ["film"], ["shoot"])
    return words[:1] in (["for"], ["as"]) and bool(_SHOT_PARTS & set(words) or words[1:3] in (["a", "stand"], ["a", "double"]))


def _set_there(read: List[_Word], name: List[str], region: List[str], lead: bool) -> bool:
    """True when the sentence says that the story is set, or takes place, in the place."""
    words = [w.text for w in read]
    for i in range(len(words)):
        claim, start = _claim_at(words, i)
        window = words[max(0, i - 8):i]
        if claim != "set_here" or _of_another_work(window) or set(window) & (_NEGATIONS | {"filming", "photography", "shooting", "production", "originally", "initially", "would", "reshoots"}):
            continue
        j = i - 1
        while j >= 0 and (words[j].endswith("ly") or words[j] == "also"):
            j -= 1
        if j >= 0 and not lead and _some_film(words[max(0, j - 10):j + 1]):
            continue  # "She watches a film set in Rome"
        told = j < 0 or words[j] in _STORY_WORDS or (words[j] in _BE and _STORY_WORDS & set(words[max(0, j - 10):j]))
        # "Portlandia is a sketch comedy series starring …, set in and around Portland"
        if not told and not (words[i] == "set" and lead and not read[i].joined) and not (words[i] != "set" and _STORY_WORDS & set(window)):
            continue
        end = next((k for k in range(start, len(words)) if (
            words[k] in _CLAIM_ENDS or _claim_at(words, k)[0]
            # A comma ends it, unless a list of names goes on: "Set in Ohio, the film follows a man from Rome".
            or (k > start and not read[k].joined and not read[k].name and words[k] not in _LOCATED | {"and", "the"} | _MONTHS and not words[k].isdigit() and "s" != words[k])
            or (k > start and not read[k].joined and words[k] == "the" and not (k + 1 < len(read) and read[k + 1].name))
            or (words[k] == "and" and k + 1 < len(read) and not read[k + 1].name and words[k + 1] not in _LOCATED | {"the", "around"})
        )), len(words))
        for at in _place_in(read, name, region, start, end):
            by = _governed_by(read, start - 1, at)
            if _of_another_work(_rest_of_clause(read, at + len(name))):
                continue
            if by is not None and _says_where(words, by) or by == start - 1:
                return True
    return False


def _happens_there(read: List[_Word], name: List[str], region: List[str], lead: bool) -> Tuple[int, bool]:
    """How surely the sentence puts the story in the place: 2 when it opens there ("In Rome, …") or somebody
    lives there, 1 when somebody is or arrives there, 0 when it does neither. And whether it is an arrival."""
    words = [w.text for w in read]
    for at in _place_in(read, name, region, 0, len(words)):
        i = _governed_by(read, 0, at)
        if i is None:
            continue
        # "A smuggler based in Lisbon" is there now.
        window = set(words[max(0, i - 8):i - (words[i - 1:i] == ["based"])])
        if "stars" in words[:i] and read[words.index("stars") + 1].name and not {"as", "play", "playing", "portray"} & set(words[:i]):
            continue  # an actor's own life: "It stars Anna Smith, who lives in London"
        if {"dream", "dreams", "imagination"} & set(_rest_of_clause(read, at + len(name))):
            continue
        if window & (_NEGATIONS | _NOT_NOW | _OTHER_WORK) - ({"about"} if "is" in window or "story" in window else set()):
            continue
        possessive = words[at + len(name):at + len(name) + 1] == ["s"]
        if words[i] == "on" and at == i + 1 and not possessive:
            continue  # "to spy on Sydney", but "on Manhattan's Upper West Side"
        if next((w for w in reversed(words[max(0, i - 8):i]) if w in _PREPOSITIONS and w != "of"), "") == "from":
            continue  # "back from their honeymoon in Greece"
        if i and words[i - 1] in _MADE:
            continue  # "a photograph taken in Rome"
        if {"set", "place", "unfold", "unfolds"} & set(words[max(0, i - 3):i]):
            continue  # something "set in Rome" is for _set_there to judge
        if words[i - 1:i] in (["life"], ["lives"]) and "new" in window:
            continue  # "on their way to start new lives in New York"
        if _says_where(words, i):
            # "His ex-wife, who resides in Boston" is somebody else's home.
            near = words[max(0, i - 5):i]
            if "living" in near and not lead:
                return 0, False  # "a photographer living in New York" may spend the whole film elsewhere
            tail = read[at + len(name):at + len(name) + 2]
            opens = i == 0 and not (possessive and len(tail) > 1 and not tail[1].name)  # not "In Rome's history"
            return (2 if opens or (_LIVES & set(near) and "who" not in near) else 1), False
        if words[i] == "to" and _ARRIVALS & set(words[max(0, i - 9):i]) and (lead or "who" not in words[max(0, i - 4):i]):
            return 1, True
    return 0, False


# What somebody does who is in the place himself.
_PRESENCE = frozenset(
    "arrives arrive arriving travels travel moves move goes migrates returns works work owns runs stays stay studies teaches joins performs serves".split())


def _present_in(read: List[_Word], name: List[str], region: List[str]) -> bool:
    """True for "Rick owns a nightclub in Casablanca" and "she travels to Venice": the verb stands close before the place."""
    words = [w.text for w in read]
    return any(
        (by := _governed_by(read, 0, at)) is not None and _PRESENCE & set(words[max(0, by - 8):by])
        # "He works for a firm with an office in Rome"
        and "with" not in words[max(0, by - 4):by] and words[by - 1] not in _MADE and not (_NOT_NOW & set(words[max(0, by - 8):by]))
        for at in _place_in(read, name, region, 0, len(words)))


# The marks that core.wikipedia leaves around italics: a title, of this work or of another one.
_ITALIC = re.compile(r"⟦([^⟦⟧]*)(?:⟧|$)|^[^⟦⟧]*⟧")


def _without_titles(sentence: str, own: re.Pattern, same_as_place: bool) -> str:
    """The sentence with this work's title as "It" and every other title in italics as "otherwork": a
    place in a title says nothing ("Night Train to Lisbon premiered in Berlin", "on NCIS: Los Angeles")."""
    def named(match: re.Match) -> str:
        return "It" if match[1] and own.fullmatch(match[1].strip(" .!?…\"“”")) else "otherwork"

    sentence = re.sub(r"\b(post|pre|mid|early|late|modern)[-–](?=\w)|(?<=\w)[-–](?=(?:occupied|day|era|class|held)\b)", r"\1 ", sentence, flags=re.IGNORECASE)
    # Two words run together by a dash are one name: "Detroit–Superior Bridge", "London-based".
    text = re.sub(r"\b([A-Z]\w*)[-–](?=[A-Z]|based\b|born\b|style\b|set\b)", r"\1x", _ITALIC.sub(named, sentence))
    return text if same_as_place else own.sub("It", text)


def article_evidence(article: Article, title: str, place: str) -> Dict[ScreenClaim, str]:
    """For each claim that the title's own Wikipedia article makes about the place, its sentence.

    "Filmed here" is read only in the parts about the making and "set here" only in the parts about the
    story; the opening section has both. Evidence for one never counts for the other. A
    sentence that names another town or only the country is no evidence for a city.

    A mention in a plot is no setting: somebody "moved to London", or looks at a photograph of Rome. A part about the
    story needs a sentence that says "set in" or opens there ("In Rome, …"), a first sentence in which somebody lives, works or
    arrives there, or two sentences that put somebody there. The opening section tells the whole story in a line or two, so one is enough.
    """
    name, region = _place_name(place)
    found: Dict[ScreenClaim, str] = {}
    if not name:
        return found
    if re.search(r"washington state|state of washington", place, re.IGNORECASE):
        return found  # its name alone never says that the state is meant
    # Its Manchester is Manchester-by-the-Sea, Massachusetts, whatever a single sentence says.
    if not region and " ".join(name) in _FAR_FROM_AMERICA:
        namesake = re.compile(rf"\b{re.escape(' '.join(name))}(?:[- ]by[- ]the[- ]sea|,\s+(?:{'|'.join(sorted(_US_AND_CANADA - _ALSO_STATES))}))\b", re.IGNORECASE)
        if any(namesake.search(section.text) for section in article.sections):
            return found
    never_filmed = False
    mentioned = ""
    own_title = _words(title)
    # The first letter as it is: "In Bruges" is the title, and "filmed in Bruges" is not.
    spelled = [re.escape(w) for w in re.findall(r"\w+", title)]
    whole = r"[\W_]+".join(spelled)
    own = re.compile(rf"\b(?-i:{whole[0]}){whole[1:]}\b" if whole else r"(?!)", re.IGNORECASE)
    for section in article.sections:
        lead = not section.heading
        story = lead or bool(_STORY_SECTION.search(section.heading) and not _NOT_THE_STORY.search(section.heading))
        making = lead or bool(_FILMING_SECTION.search(section.heading))
        if not story and not making:
            continue
        if _find(name, _words(section.text)) < 0:
            continue  # most sections never name the place
        for position, sentence in enumerate(_SENTENCE_END.split(section.text)):
            text = _without_titles(sentence, own, own_title == name)
            if _find(name, _words(text)) < 0:
                continue
            shown = re.sub(r"[⟦⟧]", "", sentence).strip()
            if making:
                filmed = _filmed_there(text, name, region, lead)
                never_filmed = never_filmed or filmed is False
                if filmed:
                    found.setdefault("filmed_here", shown)
            if story and "set_here" not in found:
                read = _read(text)
                if _ANOTHER_STORY.search(text):
                    continue
                about_story = _TELLS_STORY.search(text) and not _TELLS_MAKING.search(text) if lead else not _ABOUT_THE_SHOOT.search(text)
                sure, arrives = _happens_there(read, name, region, lead) if about_story else (0, False)
                if sure == 2 and _LIVES & {w.text for w in read} and position > 0:
                    sure = 1  # far into the plot it may be anybody's home: "Sherry is married and lives in Chicago"
                if _set_there(read, name, region, lead) or sure == 2 or (sure and (lead or (mentioned and not arrives) or (
                    position == 0 and _present_in(read, name, region)))):
                    found["set_here"] = " / ".join(filter(None, [mentioned, shown]))
                elif sure and (position == 0 or not arrives):
                    mentioned = shown
    if never_filmed:
        found.pop("filmed_here", None)
    return found


def confirm_stories(
    stories: List[PlaceStoryCandidate], articles: Dict[ScreenTitle, Article], place: str
) -> Tuple[List[PlaceStoryCandidate], List[dict]]:
    """The stories with only the claims that their Wikipedia articles make too, and what each article
    said, for the eval. A title without an article, or without a claim left, is dropped."""
    kept, trace = [], []
    for story in stories:
        article = articles.get(_screen_title(story)) if story.year is not None else None
        evidence = article_evidence(article, story.title, place) if article is not None else {}
        claims = [c for c in story.screen_claims if c in evidence]
        trace.append({
            "title": story.title, "year": story.year, "page": article.page if article else None,
            "asked": story.screen_claims, "kept": claims, "evidence": evidence,
        })
        if claims != story.screen_claims:
            logger.info("place_story_claim_unconfirmed", title=story.title, page=article.page if article else None,
                        dropped=[c for c in story.screen_claims if c not in claims], kept=claims)
        if not claims:
            continue
        update: Dict[str, Any] = {"screen_claims": claims}
        if claims[0] != story.screen_claims[0]:
            update["maps_to"] = None  # it was read from the line of the claim that is gone
        if claims_about(story.why_it_fits, place) - set(claims):
            update["why_it_fits"] = ""
        kept.append(story.model_copy(update=update))
    return kept, trace


def _screen_title(story: PlaceStoryCandidate) -> ScreenTitle:
    return ScreenTitle(story.kind, story.title, story.year or 0)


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
        self.wikipedia = WikipediaClient()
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
        # For the eval, which reads what the claim checks dropped. Never read by the API.
        trace = {"research": research, "drafts": drafts, "cited": self.last_run.get("stories_cited")}
        self.last_run["stories_trace"] = trace
        # A WikipediaError ends the search as "couldn't check": unread is not "no film here".
        articles = await self.wikipedia.fetch_articles(_screen_title(s) for s in stories if s.year is not None)
        stories, trace["wikipedia"] = confirm_stories(stories, articles, place)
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

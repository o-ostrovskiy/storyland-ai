"""
Place→book reverse-routing capability (AI layer).

Resolves a destination to grounded, literal/vibe-labelled book candidates by
running the place_to_book pipeline, then applying an output-side grounding
filter and label invariants. Results are cached under the key
``place2book:v3:<prompt version>:<normalized place>``, on disk in the deployed
app (see ``build_place_to_book_cache``), so they survive a restart.

What gets cached (engineering-standards §2): a ``found`` answer for 30 days, a
``not_found`` answer for 1h, and never a "couldn't check". A model error raises
before any write; an empty or malformed pipeline answer returns the not-found
envelope unwritten, because it says nothing about the place. So does an empty
answer from a researcher that never searched for a book (Luga, 2026-11-21: it
ran only "is Luga a real place" searches and gave up): that run is retried
once before any not-found is cached (see ``searched_for_books``). A second
empty answer with no book search is still inconclusive and is not cached, unless
the researchers that searched say that the place is invented
(``says_place_is_invented``): that is a verdict, cached as not-found.

HTTP surface: exposed as the internal ``POST /place-to-book`` endpoint
(``api/routes.py``, gateway secret enforced). The storyland-services gateway
calls it and then runs the authoritative Google Books *existence* check on
each candidate, decorating the user-facing grounding object. The grounding
filter here is a defensive AI-side complement, not the hard gate.

Grounding contract:
  * Every candidate's title must appear in the grounded researcher text
    (output-side guard against the formatter inventing a title).
  * ``literal`` matches must name a real ``maps_to`` location; a literal claim
    without one is dropped (it cannot be a grounded "set there" match).
  * ``mentioned`` matches (ai-private#86: the book names the place, the story happens
    elsewhere) need a ``MENTIONED:`` line of a researcher that searched. The line names
    the book, the place and a source, and it backs the ``mention`` sentence. Without it
    the book is dropped. ``maps_to`` stays only when that line names the location.
    They are found and saved always, and served only with PLACE_MENTIONS_ENABLED.
  * ``vibe`` matches always have ``maps_to=None``.
  * The order of an answer is literal, mentioned, vibe.
  * A candidate's ``description`` and ``why_it_fits`` must be backed by the
    research too (``ground_blurbs``). Unbacked text is removed; the book stays.
  * If nothing survives, the resolver returns a clean not-found result with an
    empty candidate list — never a fabricated list.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Any, List, Optional, Tuple

from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.adk.tools import google_search
from google.genai import types

from agents.orchestrator import PLACE_TO_BOOK_VARIANTS, create_place_to_book_workflow
from agents.place_to_book_agent import PLACE_TO_BOOK_RESEARCHERS
from core.prompts import build_place_to_book_prompt
from agents.wikidata_nodes import WIKIDATA_LOOKUP_KEY, lookup_from, records_grounding_text
from common.logging import get_logger
from common.place_text import place_for_prompt, place_words
from models.place_to_book import (
    MATCH_ORDER,
    PlaceBookCandidateWithReceipts,
    PlaceToBookCandidates,
    PlaceToBookResult,
)
from plugins.langfuse_plugin import LangfusePlugin
from services.session_service import create_session_service

from .cache import TTLCache
from .cache_version import flow_prompt_label
from .disk_cache import DiskTTLCache
from .extraction import grounding_token_set, is_title_grounded
from .run_harness import RunCapture, collect_token_usage, pump_events
from .session_state import SessionStateAccessor
from .wikidata import HttpWikidataSource, WikidataLookup, WikidataSource, is_qid

logger = get_logger("storyland.core.place_to_book")

# Same app name the executor uses, so sessions live in one namespace.
APP_NAME = "storyland"

# Cache key version; bump when the candidate shape or grounding rules change.
# The key also carries this flow's own prompt texts (flow_prompt_label, ai-private#187):
# a persistent store has no restart to wash out answers an older prompt gave. v2 (2026-11-22): the formatter gained
# READER_CLARITY_RULES (agents/prompts.py) without a prompt-version bump, so the
# prefix moves instead and no answer written under the old wording is served.
# v3 (ai-private#114): the key keeps the country ("saint petersburg|us"); a v2
# key had merged "Saint Petersburg, USA" with "Saint Petersburg, Russia".
_CACHE_KEY_PREFIX = "place2book:v3:"

# Cache sizing: place→book lookups are cheap to keep and repeat often for the
# seeded/landing destinations. A found answer is kept 30 days (Olga, 2026-12-10,
# same as journeys) and mirrors the BE place→book hit TTL; a change to this flow's
# prompt texts still empties it through the key.
PLACE_TO_BOOK_TTL_SECONDS = 30 * 24 * 60 * 60
# A found answer with fewer books than this gets one more run, and the two are
# merged (ai-private#142). Each run of a place with few well-known books finds a
# different few of them: Sochi gave 2 to 5 per run on 2026-12-15.
TOP_UP_BELOW = 6
# Mirrors the BE not-found TTL: a miss is worth re-checking sooner, so a place
# with no books can get results later.
_NOT_FOUND_TTL_SECONDS = 60 * 60
# Room for 30 days of places, so entries are not evicted before they expire.
PLACE_TO_BOOK_MAX_ENTRIES = 5000

# A trailing ", <country>" and the code the key keeps for it: the backend's
# map (storyland-services app/place_to_book/seed.py `_SUFFIX_COUNTRY`, ISO 3166,
# England and Scotland as GB subdivisions), plus Spain, which this list had.
_SUFFIX_COUNTRY = {
    "portugal": "pt", "france": "fr", "japan": "jp", "italy": "it", "spain": "es",
    "ireland": "ie", "russia": "ru",
    "scotland": "gb-sct", "england": "gb-eng", "uk": "gb", "united kingdom": "gb",
    "usa": "us", "united states": "us", "us": "us", "america": "us",
}


def normalize_place(place: object) -> str:
    """Normalize a free-text place into a stable cache key.

    Lowercases, strips surrounding punctuation/whitespace and collapses internal
    whitespace. A single trailing ", <country>" becomes "|<country code>", so
    "Saint Petersburg, USA" and "Saint Petersburg, United States" share a key and
    "Saint Petersburg, Russia" gets its own (ai-private#114). It is the backend's
    ``qualified_key`` rule (services#141): an unqualified place keys as before.
    Intentionally lighter than the BE normalizer (which owns the canonical alias
    map) — this only needs to be a consistent cache key on the AI side.

    Why the country stays: the answer depends on it. Dropping it let whichever
    of two same-named towns was asked first answer both, from the cache.
    """
    if not isinstance(place, str):
        return ""
    text = re.sub(r"\s+", " ", place).strip().lower()
    text = text.strip(" ,.;:'\"")
    if "," in text:
        head, _, tail = text.rpartition(",")
        head = head.strip()
        tail = tail.strip()
        if head and tail in _SUFFIX_COUNTRY:
            text = f"{head}|{_SUFFIX_COUNTRY[tail]}"
    return text


def cache_key(
    place: str, variant: str = "search", transport: str = "http", place_qid: Optional[str] = None
) -> str:
    """Return the versioned cache key for a (raw) place string.

    The ``search`` key is the production key and has no variant part, so
    answers cached before ai-private#81 keep being served. Any other variant
    gets its own segment: an eval run of ``wikidata`` must never fill the cache
    production reads. A Wikidata variant run through the MCP server gets the
    run label as its segment (``both-mcp``), so an MCP run never serves the
    HTTP run's cached answers (ai#329 round 1). ``search`` asks no Wikidata,
    so it has no transport. For the same reason ``place_qid`` counts only for a
    Wikidata variant: there it decides which same-named place was looked up.
    """
    if variant == "search":
        variant_part = ""
    elif transport == "http":
        variant_part = f"{variant}:"
    else:
        variant_part = f"{variant}-{transport}:"
    if variant != "search" and is_qid(place_qid):
        variant_part += f"{place_qid}:"
    label = flow_prompt_label("place_to_book" if variant == "search" else "place_to_book_wikidata")
    return f"{_CACHE_KEY_PREFIX}{label}:{variant_part}{normalize_place(place)}"


# The grounding-match primitive (grounding_token_set / is_title_grounded) is
# shared with core.extraction (imported above). The grounding FILTERS
# themselves stay separate on purpose: this module's filter treats an
# all-dropped result as a valid honest not-found, while the
# book-recommendation filter fails open on that outcome — different contracts,
# documented on each function.


def validate_place_to_book_candidates(value: object) -> Optional[List[dict]]:
    """Validate a PlaceToBookCandidates payload → list of candidate dicts.

    Returns the validated ``candidates`` list (possibly empty) or ``None`` if
    the payload is unparseable/invalid.
    """
    import json

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    try:
        validated = PlaceToBookCandidates.model_validate(value)
    except Exception:
        return None
    return [c.model_dump() for c in validated.candidates]


def extract_place_to_book_from_state(state_accessor) -> Optional[List[dict]]:
    """Extract and validate the formatter's candidate list from session state."""
    return validate_place_to_book_candidates(state_accessor.last_place_to_book)


def extract_guide_from_state(state_accessor) -> dict:
    """The formatter's ``pick``, ``moments`` and ``kind_lines`` (ai-private#142),
    or {} when its answer is missing or malformed."""
    import json

    value = state_accessor.last_place_to_book
    try:
        value = json.loads(value) if isinstance(value, str) else value
        validated = PlaceToBookCandidates.model_validate(value)
    except Exception:  # noqa: BLE001 - the candidates path already reports a bad answer
        return {}
    return validated.model_dump(include={"pick", "moments", "kind_lines"})


def _title_finder(candidates: List[dict]):
    """Title → the candidate's own spelling, or None. A title the formatter cut
    short ("The Sochi Project" for "The Sochi Project: An Atlas of …") still
    finds its book when exactly one title starts with it."""
    titles = {_title_key(c.get("title")): c.get("title") for c in candidates}

    def find(title: Optional[str]) -> Optional[str]:
        key = _title_key(title)
        if not key:
            return None
        if key in titles:
            return titles[key]
        longer = [own for own_key, own in titles.items() if own_key.startswith(f"{key} ")]
        return longer[0] if len(longer) == 1 else None

    return find


# A name, even with its region and country, has fewer words than this ("Truth or Consequences, Sierra County, New
# Mexico" has seven with "or"); a line that repeats this many typed words is repeating a sentence.
_TYPED_SENTENCE_WORDS = 7


def _repeats_place(text: Optional[str], place: str) -> bool:
    """True when a location or a guide line is mostly a sentence that the reader typed as the place (ai-private#8).
    These texts may name the place, and guide lines are too free for a research check (5% of recorded moments share
    under 0.3 of their words with it), so only a long repeat counts. The recorded lines and locations have none."""
    words = grounding_token_set(text) - _FUNCTION_WORDS
    typed = words & grounding_token_set(place_words(place))
    return len(typed) >= _TYPED_SENTENCE_WORDS and 2 * len(typed) >= len(words)


def _short_location(maps_to: str, place: str) -> Optional[str]:
    """What stays of a location that ``_repeats_place``: its first part, or None.

    A resolved name can be as long as a sentence ("Saint-Rémy-de-Provence, Provence-Alpes-Côte d'Azur, France"), so its
    length alone must not cost a real book its location. The first part stays when it is the first part of the typed
    place, or when it is not typed text at all (a spot inside the place). Neither can carry a typed sentence.
    """
    head = re.split(r"[,،、，(]", maps_to, maxsplit=1)[0].strip()
    words = grounding_token_set(head)
    named = words == grounding_token_set(re.split(r"[,،、，(]", place_words(place), maxsplit=1)[0])
    typed = words - _FUNCTION_WORDS <= grounding_token_set(place_words(place))
    return head if words and (named or not typed) and not _repeats_place(head, place) else None


def keep_guide_for(guide: dict, candidates: List[dict], place: str = "") -> dict:
    """Keep only what points at a book that survived the grounding filters.

    ``pick`` and ``moments`` name books by title. A title that was dropped (or
    that the formatter made up) must not come back through them, so each is
    matched by title key and rewritten to the candidate's own spelling. A moment
    and a book are used once each. A ``kind_lines`` entry needs a surviving book
    of that kind. A line made of the ``place`` text itself is dropped.
    """
    # A book that only names the place shows little of it (ai-private#86).
    candidates = [c for c in candidates if c.get("match_type") != "mentioned"]
    find = _title_finder(candidates)
    pick = guide.get("pick")
    if pick is not None and _repeats_place(pick.get("why"), place):
        pick = None
    if pick is not None:
        title = find(pick.get("title"))
        pick = {**pick, "title": title} if title and (pick.get("why") or "").strip() else None

    moments: List[dict] = []
    used_moments: set = set()
    used_titles: set = set()
    for m in guide.get("moments") or []:
        title = find(m.get("title"))
        if not title or not (m.get("why") or "").strip() or _repeats_place(m["why"], place):
            continue
        if m["moment"] in used_moments or title in used_titles:
            continue
        used_moments.add(m["moment"])
        used_titles.add(title)
        moments.append({**m, "title": title})

    kinds = {c.get("kind") for c in candidates}
    lines: dict = {}
    for entry in guide.get("kind_lines") or []:
        if entry["kind"] in kinds and (entry.get("line") or "").strip() and not _repeats_place(entry["line"], place):
            lines.setdefault(entry["kind"], entry)
    return {"pick": pick, "moments": moments, "kind_lines": list(lines.values())}


def filter_grounded_candidates(
    candidates: Optional[List[dict]], researcher_text: str
) -> List[dict]:
    """Drop candidates whose title is not grounded in the researcher text
    (per the shared ``is_title_grounded`` token-overlap rule).

    Output-side complement to the formatter's "never invent" instruction. Unlike
    the book-recommendation filter, dropping every candidate is a VALID outcome
    here (it produces the honest not-found state), so this does not fail open on
    a fully-ungrounded result. It DOES fail open when no researcher text was
    captured at all (a plumbing/capture miss is not proof of fabrication — and
    BE's Google Books existence check remains the hard gate downstream).
    """
    if not candidates:
        return []
    haystack = grounding_token_set(researcher_text)
    if not haystack:
        return list(candidates)
    grounded = [c for c in candidates if is_title_grounded(c.get("title"), haystack)]
    if len(grounded) != len(candidates):
        logger.info(
            "place_to_book_grounding_filtered",
            kept=len(grounded),
            dropped=len(candidates) - len(grounded),
        )
    return grounded


# Words with no evidence value in a sentence.
_FUNCTION_WORDS = grounding_token_set(
    "a about after an and are as at be been before between but by during for from has have he her his in into is it "
    "its of on or over she that the their them they this through to under was were when where which while who whose "
    "will with"
)
# Share of a ``why_it_fits`` line's words that the research must contain. The formatter copies ``description`` word
# for word (697 of 697 recorded ones pass the title rule) but writes this line itself: in 708 recorded lines
# (2026-12-15..21) the median share is 0.86 and 14 are under 0.5.
WHY_MIN_SHARE = 0.5


def ground_blurbs(candidates: List[dict], researcher_text: str, place: str) -> List[dict]:
    """Remove a ``description`` or ``why_it_fits`` that the research does not back (ai-private#8).

    ``researcher_text`` is everything the formatter was handed, also from a researcher that did not search. The title
    check is stricter and reads only ``searched_text``. About half the researchers answer without searching, and the
    formatter often takes a searched book's description from one of them: held to ``searched_text``, 40 of the 128
    books in the v17 eval lost their description (2026-12-21).

    The words of the place the reader typed are left out of the count: the researchers read that text, so finding
    it in their answer proves nothing, and a sentence made of it has no evidence at all. ``description`` follows
    ``is_title_grounded``; ``why_it_fits`` needs ``WHY_MIN_SHARE`` of its words. An unbacked description becomes None
    and an unbacked reason becomes the description, or "" without one. The book stays: its title already passed the
    title check. A ``maps_to`` that repeats a long typed text is cut to its first part; only when that part is
    typed text too, and not the place's own name, does the book lose its place in the list.

    Limit: this catches text the formatter adds or copies from the place. Text that a researcher was talked into
    writing in its own words is in the evidence, so only the prompt guards against it.
    """
    haystack = grounding_token_set(researcher_text)
    if not haystack:  # nothing was captured, which says nothing about the text; the title check decides
        return list(candidates)
    typed = grounding_token_set(place_words(place))
    grounded: List[dict] = []
    for c in candidates:
        entry = dict(c)
        described = grounding_token_set(entry.get("description")) - typed
        if entry.get("description") and not is_title_grounded(" ".join(described), haystack):
            logger.info("place_to_book_blurb_removed", field="description", title=c.get("title"))
            entry["description"] = None
        reason = grounding_token_set(entry.get("why_it_fits")) - typed - _FUNCTION_WORDS
        if not reason or len(reason & haystack) < WHY_MIN_SHARE * len(reason):
            logger.info("place_to_book_blurb_removed", field="why_it_fits", title=c.get("title"))
            entry["why_it_fits"] = entry.get("description") or ""
        if _repeats_place(entry.get("maps_to"), place):
            # Without a location left, ``enforce_label_invariants`` drops a literal book.
            entry["maps_to"] = _short_location(entry["maps_to"], place)
            logger.info(
                "place_to_book_blurb_removed", field="maps_to", title=c.get("title"), shortened=bool(entry["maps_to"])
            )
        grounded.append(entry)
    return grounded


# "MENTIONED: <title> by <author> | <what the book says> | <source>", also as a list item or in bold.
_MENTION_LINE = re.compile(r"^[\s>*_•\-\d.)]*MENTIONED[\s*_]*:(?P<rest>.+)$", re.MULTILINE)


_NO_SOURCE = re.compile(r"none|unknown|not |no |n/a|.*\b(?:memory|knowledge)\b", re.IGNORECASE)


def _mention_lines(researcher_text: str) -> List[Tuple[str, str]]:
    """``(book, what it says about the place)`` of every complete line. One without a
    source, or whose source is only "none" or "memory", is no evidence."""
    lines = []
    for match in _MENTION_LINE.finditer(researcher_text or ""):
        parts = [part.strip(" *_\t") for part in match.group("rest").split("|")]
        if len(parts) < 3:  # a heading, "none found", or another shape: no evidence
            continue
        book, *said, source = parts
        if re.search(r"\w{3}", source) and not _NO_SOURCE.match(source):
            lines.append((book, " ".join(said)))
    return lines


def keep_backed_mentions(candidates: List[dict], researcher_text: str, place: str) -> List[dict]:
    """Drop every ``mentioned`` book whose evidence is not in the searched research (ai-private#86).

    ``researcher_text`` is ``searched_text``: a mention that a researcher remembers is
    no evidence. The line has to name this book and the place, and the ``mention``
    sentence may say only what the line says (``WHY_MIN_SHARE`` of its words).
    """
    lines = _mention_lines(researcher_text)
    name = grounding_token_set(place_words(str(place).split(",")[0]))
    kept: List[dict] = []
    for c in candidates:
        if c.get("match_type") != "mentioned":
            kept.append(c)
            continue
        said = next(
            (text for book, text in lines
             if is_title_grounded(c.get("title"), grounding_token_set(book)) and name and name <= grounding_token_set(text)),
            None,
        )
        words = grounding_token_set(c.get("mention")) - name - _FUNCTION_WORDS
        backing = grounding_token_set(said)
        if not said or not words or len(words & backing) < WHY_MIN_SHARE * len(words) or _repeats_place(c.get("mention"), place):
            logger.info("place_to_book_mention_dropped", title=c.get("title"), reason="no_line" if not said else "not_backed")
            continue
        where = grounding_token_set(c.get("maps_to")) - name
        kept.append(c if where and where <= backing else {**c, "maps_to": None})
    return kept


def _only_backed_mentions(candidates: List[dict], researcher_text: str, place: str) -> List[dict]:
    """``keep_backed_mentions``. A fault in it costs the mentions, never the paid answer."""
    try:
        return keep_backed_mentions(candidates, researcher_text, place)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.error("place_to_book_mention_check_failed", error=str(exc), error_type=type(exc).__name__)
        return [c for c in candidates if c.get("match_type") != "mentioned"]


def in_match_order(candidates: List[dict]) -> List[dict]:
    """Literal, then mentioned, then vibe; the formatter's own order inside each."""
    return sorted(candidates, key=lambda c: MATCH_ORDER.index(c["match_type"]))


def enforce_label_invariants(candidates: List[dict]) -> List[dict]:
    """Enforce literal/vibe invariants; drop candidates that cannot be honest.
    A ``mentioned`` book passes here; ``keep_backed_mentions`` has checked it.

    * ``vibe`` → ``maps_to`` forced to None (it is not set in the place).
    * ``literal`` → kept only if it names a real ``maps_to`` location; a literal
      claim without a location is not a grounded "set there" match, so it is
      dropped rather than surfaced.
    * Any unknown ``match_type`` is dropped.
    """
    cleaned: List[dict] = []
    for c in candidates:
        match_type = c.get("match_type")
        if match_type == "vibe":
            cleaned.append({**c, "maps_to": None, "mention": None})
        elif match_type == "mentioned":
            cleaned.append(dict(c))
        elif match_type == "literal":
            if (c.get("maps_to") or "").strip():
                cleaned.append({**c, "mention": None})
            else:
                logger.info("place_to_book_dropped_literal_without_location", title=c.get("title"))
    return cleaned


# What a model writes when the results name no author, and publishers that
# self-published listings show in the author field.
_NO_AUTHOR = re.compile(
    r"^\W*$|\b(unspecified|unknown|anonymous author|not (given|listed|specified)|n/?a"
    r"|various( authors)?|createspace|independent(ly)? publish(ing|ed))\b",
    re.IGNORECASE,
)


def drop_unnamed_authors(candidates: List[dict]) -> List[dict]:
    """Drop a candidate whose author is missing or is not a person: the catalog
    check downstream cannot confirm such a book (Sochi, 2026-12-15)."""
    kept = [c for c in candidates if not _NO_AUTHOR.search(c.get("author") or "")]
    if len(kept) != len(candidates):
        logger.info("place_to_book_dropped_without_author", dropped=len(candidates) - len(kept))
    return kept


def _fold(text: Optional[str]) -> str:
    """Casefolded text with accents removed, so "José" and "Jose" (precomposed or
    combining) compare equal."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _title_key(title: Optional[str]) -> str:
    """Casefolded, accent-free title without punctuation or a leading article."""
    text = re.sub(r"[^\w\s]", " ", _fold(title))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(the|a|an) ", "", text)


def _author_key(author: Optional[str]) -> str:
    """Casefolded, accent-free author with every non-word character removed."""
    return re.sub(r"[^\w]", "", _fold(author))


def _book_key(candidate: dict) -> tuple:
    """A book's identity: normalized title + normalized author.

    Two different books can share a title ("Paris" by Edward Rutherfurd and
    "Paris" by Julien Green), so the title alone is not an identity. A
    candidate with no author gets an empty author part: it matches another
    author-less entry with the same title, but not a same-title entry that
    names an author (we can't tell whether they are the same book).
    """
    return (_title_key(candidate.get("title")), _author_key(candidate.get("author")))


# A query that asks for books, in the words the researcher prompt uses
# ("novels set in X", "X in literature", "best books about X") plus the
# Russian/Spanish/French/German stems a model may switch to for a local place.
_BOOK_QUERY = re.compile(
    r"\b(books?|novels?|fiction|literature|literary|memoirs?|stories|story|"
    r"authors?|writers?|poems?|poetry|reading list)\b"
    # Latin-script foreign words carry word boundaries: as bare stems they hit
    # English reality checks ("Roman ruins", "Romanesque"). French "roman(s)"
    # is left out because it is also English; French book searches say "livres".
    r"|\b(livres?|libros?|novelas?|bücher|romane)\b"
    r"|роман|книг|литератур|повест",
    re.IGNORECASE,
)


def searched_text(capture: RunCapture) -> str:
    """The text of the researchers that really searched.

    A model sometimes skips google_search and answers from memory (measured
    2026-12-15: 3 of 12 runs of the v13 prompt). Its answer reads the same, so the
    search receipts are the only way to tell. Text with no search behind it is
    not evidence for a book: a title that only such a researcher named is dropped
    by the grounding filter.
    """
    texts = []
    for name in PLACE_TO_BOOK_RESEARCHERS:
        text = capture.text_for(name)
        if not text:
            continue
        if capture.searched(name):
            texts.append(text)
        else:
            logger.warning("place_to_book_researcher_did_not_search", agent=name)
    return "\n\n".join(texts)


def searched_for_books(queries: List[str]) -> bool:
    """True if any researcher search was a book search.

    An empty place→book answer is only a verdict on the place once the
    researcher has looked for its books. The 2026-11-21 Luga trace
    (``22802024ae591d84ff203bb7cb4198a0``) ran only reality-check queries
    ("is Luga a real place", "where is Luga located") and then answered that
    it could not confirm five books, which was cached as not-found for a real
    town. No queries at all counts as no book search.
    """
    return any(_BOOK_QUERY.search(q or "") for q in queries)


_CALLS_IT_INVENTED = r" (?:is|was) (?:(?:an?|the|entirely|purely|completely) )*(?:invented|fictional|imaginary)\b"


def says_place_is_invented(researcher_text: str, place: str) -> bool:
    """True when the researchers that searched say, and say nothing else, that nobody can
    travel to ``place``: "Wakanda is an invented place."

    What a researcher did not do is no such statement. A real place whose lookup stopped
    after "is Luga a real place" comes back just as empty as Wakanda does. So every
    paragraph must open with the place's own name and call it invented; one that says
    anything else leaves the question open.
    """
    def words(text: str) -> str:
        return " ".join(re.findall(r"\w+", _fold(text).replace("_", " ")))

    names = {words(place_for_prompt(place)), words(place_for_prompt(place).split(",")[0])} - {""}
    paragraphs = [p for p in (words(p) for p in re.split(r"\n\s*\n", researcher_text or "")) if p]
    opening = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return bool(names and paragraphs) and all(
        re.match(f"(?:the )?(?:{opening}){_CALLS_IT_INVENTED}", p) for p in paragraphs
    )


def drop_repeated_titles(candidates: List[dict]) -> List[dict]:
    """Keep each book once (ai-private#71).

    The prompts say "each book once", but a model can still list the same
    book twice (another casing, a leading article, a subtitle punctuation
    change). A book is its title + author (``_book_key``), so same-title books
    by different authors are both kept. The first entry is kept in place; if
    a later repeat has a stronger label (``MATCH_ORDER``), it replaces the kept
    one, because the stronger grounded claim is the one the reader should see.
    """
    kept: List[dict] = []
    index: dict = {}
    for c in candidates:
        key = _book_key(c)
        if key not in index:
            index[key] = len(kept)
            kept.append(c)
            continue
        i = index[key]
        rank = {label: n for n, label in enumerate(MATCH_ORDER)}
        if rank.get(c.get("match_type"), 9) < rank.get(kept[i].get("match_type"), 9):
            kept[i] = c
        logger.info(
            "place_to_book_dropped_repeated_title",
            title=c.get("title"),
            author=c.get("author"),
        )
    return kept


def _work_matches(candidate: dict, work_title: str, work_authors: List[str]) -> bool:
    """Same book: the title key matches and, when both name authors, an author does."""
    if _title_key(candidate.get("title")) != _title_key(work_title):
        return False
    author = _author_key(candidate.get("author"))
    if not author or not work_authors:
        return True
    return any(_author_key(a) == author for a in work_authors)


def add_token_usage(total: Optional[dict], usage: Optional[dict]) -> Optional[dict]:
    """Sum two Langfuse session-stat dicts key by key. Numbers add, and
    ``cost_unknown`` is true if either run's cost was unknown. A run with no
    stats (Langfuse off) adds nothing."""
    if not usage:
        return total
    if not total:
        return dict(usage)
    summed = dict(total)
    for key, value in usage.items():
        prior = summed.get(key)
        if isinstance(value, bool):
            summed[key] = bool(prior) or value
        elif isinstance(value, (int, float)):
            numeric_prior = isinstance(prior, (int, float)) and not isinstance(prior, bool)
            summed[key] = (prior if numeric_prior else 0) + value
        else:
            summed[key] = value
    return summed


def attach_receipts(
    candidates: List[dict], researcher_text: str, lookup: Optional[WikidataLookup]
) -> List[dict]:
    """Say where each candidate came from (ai-private#81).

    ``search`` when the title is grounded in the researcher's text;
    ``wikidata`` with the work QID and the P840 place QID when a Wikidata
    record is the same book (``_work_matches``). A book both found becomes one
    candidate with both receipts (the formatter merged it; this only labels
    it). Only called when the resolver ran a Wikidata variant: production
    (``search``) answers carry no receipt fields.
    """
    works = list(lookup.works) if lookup is not None and lookup.status == "found" else []
    haystack = grounding_token_set(researcher_text)
    labelled: List[dict] = []
    for c in candidates:
        entry = dict(c)
        sources: List[str] = []
        if haystack and is_title_grounded(c.get("title"), haystack):
            sources.append("search")
        work = next((w for w in works if _work_matches(c, w.title, w.authors)), None)
        if work is not None:
            sources.append("wikidata")
            entry["work_qid"] = work.work_qid
            entry["place_qid"] = work.location_qid
        entry["sources"] = sources or None
        labelled.append(entry)
    return labelled


class PlaceToBookResolver:
    """Resolve a destination to grounded place→book candidates.

    Runs the place_to_book pipeline, applies grounding + label invariants, and
    caches the result. Designed to be driven directly (tests / EVAL / a future
    BE call), independent of the HITL discovery/compose session lifecycle.
    """

    def __init__(
        self,
        model,
        session_service=None,
        cache: Optional[TTLCache | DiskTTLCache] = None,
        ttl_seconds: int = PLACE_TO_BOOK_TTL_SECONDS,
        max_entries: int = PLACE_TO_BOOK_MAX_ENTRIES,
        langfuse_secret_key: Optional[str] = None,
        langfuse_public_key: Optional[str] = None,
        langfuse_host: Optional[str] = None,
        variant: str = "search",
        wikidata_source: Optional[WikidataSource] = None,
        mentions: bool = False,
    ) -> None:
        # ai-private#86: serve ``mentioned`` books. Off until the gateway knows the label:
        # it turns an unknown one into ``vibe``, "Read for the mood".
        self.mentions = mentions
        if variant not in PLACE_TO_BOOK_VARIANTS:
            raise ValueError(f"unknown place_to_book variant {variant!r}")
        self._model = model
        # ai-private#81: where candidates come from. Production stays "search";
        # "wikidata" / "both" exist for the eval comparison until Olga picks a
        # default from its numbers.
        self.variant = variant
        if variant != "search" and wikidata_source is None:
            wikidata_source = HttpWikidataSource()
        self._wikidata_source = wikidata_source
        # The cache key's transport part: "http" unless the source says
        # otherwise (McpWikidataSource says "mcp").
        self.transport = str(getattr(wikidata_source, "transport", "http"))
        # What the last resolve() did, for the eval: cache hit, search queries,
        # Wikidata status and works, token usage. Never read by the API.
        self.last_run: dict = {}
        self._session_service = session_service or create_session_service(
            use_database=False
        )
        # `is None`, not `or`: an empty cache has len 0 and is falsy.
        self._cache = cache if cache is not None else TTLCache(
            ttl_seconds=ttl_seconds, max_entries=max_entries
        )
        # Optional: direct construction (tests / EVAL / a future BE call, per
        # the class docstring) works with no Langfuse credentials at all —
        # LangfusePlugin(secret_key=None, ...) is the same credential-less,
        # enabled=False plugin this resolver always built before real tracing
        # was wired in.
        self._langfuse_secret_key = langfuse_secret_key
        self._langfuse_public_key = langfuse_public_key
        self._langfuse_host = langfuse_host

    def with_variant(
        self, variant: str, wikidata_source: Optional[WikidataSource] = None
    ) -> "PlaceToBookResolver":
        """A resolver that shares this one's model, sessions, cache and
        Langfuse config but runs ``variant``. The cache key carries the
        variant and the source's transport, so the copies never read each
        other's answers.
        ``wikidata_source`` swaps the Wikidata transport (the eval's
        ``--transport mcp``); by default the copy keeps this one's."""
        return PlaceToBookResolver(
            self._model,
            session_service=self._session_service,
            cache=self._cache,
            langfuse_secret_key=self._langfuse_secret_key,
            langfuse_public_key=self._langfuse_public_key,
            langfuse_host=self._langfuse_host,
            variant=variant,
            wikidata_source=wikidata_source or self._wikidata_source,
            mentions=self.mentions,
        )

    def close(self) -> None:
        """Release the cache's handle (the disk backend holds a SQLite one)."""
        self._cache.close()

    def _create_langfuse_plugin(self) -> LangfusePlugin:
        """Fresh observer per pipeline run. Mirrors
        ``WorkflowExecutor._create_langfuse_plugin`` — split out from
        ``_build_runner`` so the caller can hold a reference and flush it
        after the run, instead of it becoming unreachable the moment
        ``_build_runner`` returns.

        Credential-less (``enabled=False``, no client) when this resolver was
        constructed with no Langfuse config — the direct-construction path
        (tests / EVAL / a future BE call, per the class docstring). Search-
        receipt logging does not depend on credentials either way:
        ``_log_search_grounding`` runs BEFORE the ``enabled`` gate (see its
        docstring), so receipts are captured regardless.
        """
        return LangfusePlugin(
            secret_key=self._langfuse_secret_key,
            public_key=self._langfuse_public_key,
            host=self._langfuse_host,
        )

    def _build_runner(self, workflow, langfuse_plugin: LangfusePlugin) -> Runner:
        """Build a Runner for one pipeline run.

        Mirrors ``WorkflowExecutor._build_runner`` — references the
        module-level ``Runner`` name so tests keep monkeypatching
        ``core.place_to_book.Runner`` as the single fake seam.
        """
        # MYS-815 r2: the reverse-discovery researcher is configured with
        # google_search, so it belongs in the "did researchers actually
        # search?" measurement -- and with only LoggingPlugin registered it
        # emitted neither search_grounding_captured nor _absent, silently
        # excluding every /place-to-book cache miss from the numbers.
        langfuse_plugin.root_name = getattr(workflow, "name", None)
        return Runner(
            app=App(
                name=APP_NAME,
                root_agent=workflow,
                plugins=[LoggingPlugin(), langfuse_plugin],
            ),
            session_service=self._session_service,
        )

    async def resolve(
        self, place: str, cache_only: bool = False, place_qid: Optional[str] = None
    ) -> PlaceToBookResult:
        """Resolve ``place`` to a PlaceToBookResult (cached).

        ``cached`` on the result says whether it came from the cache. With
        ``cache_only`` a miss (an unreadable entry included) returns the
        not-found envelope with ``cached=False`` and runs nothing (ADR #56).

        ``place_qid`` is the place's Wikidata id when the caller already has it: a
        Wikidata variant then skips its own name search. ``search`` asks Wikidata
        nothing, so there the id changes neither the run nor the cache key.
        """
        normalized = normalize_place(place)
        if not normalized or not place_for_prompt(place):
            return self._not_found(place, normalized)

        key = cache_key(place, self.variant, self.transport, place_qid)
        # Token usage and search counts add up over every pipeline run this
        # call makes (the no-book-search retry runs it twice), so the eval's
        # cost matches its latency, which spans the whole call (ai#327).
        self.last_run = {
            "variant": self.variant,
            "cached": False,
            "token_usage": None,
            "search_queries": 0,
        }
        cached = await self._read_cache(key, normalized)
        if cached is not None:
            backend = "disk" if isinstance(self._cache, DiskTTLCache) else "memory"
            logger.info(f"place2book cache hit ({backend})", place=normalized)
            self.last_run["cached"] = True
            return self._served(cached)
        if cache_only:
            logger.info("place_to_book_not_cached", place=normalized)
            return self._not_found(place, normalized)

        raw_candidates, guide, researcher_text, queries, lookup = await self._run_pipeline(place, place_qid)
        evidence = self._evidence(researcher_text, lookup, place)
        cleaned = self._clean(raw_candidates, evidence, place)

        if raw_candidates is not None and not queries and not evidence.strip() and self.variant != "wikidata":
            # No researcher searched, so neither the books nor an empty answer says
            # anything about the place: run once more for real evidence.
            logger.warning("place_to_book_no_search", place=normalized, attempt=1)
            raw_candidates, guide, researcher_text, queries, lookup = await self._run_pipeline(place, place_qid)
            evidence = self._evidence(researcher_text, lookup, place)
            cleaned = self._clean(raw_candidates, evidence, place)

        # Under ``wikidata`` an empty answer is never a decided "no books":
        # either no record came back, or the formatter returned only titles no
        # record names. Neither says the place has no books, so it is not
        # cached (ai#327 review).
        if not cleaned and (
            raw_candidates is None or not evidence.strip() or self.variant == "wikidata"
        ):
            logger.warning("place_to_book_couldnt_check", place=normalized)
            return self._not_found(place, normalized)

        # The book-search retry is about the researcher; with no researcher
        # (variant "wikidata") there is nothing to retry.
        if not cleaned and self.variant != "wikidata" and not searched_for_books(queries):
            # An empty answer with no book search behind it says nothing about
            # the place: run the pipeline once more before believing it.
            logger.warning(
                "place_to_book_no_book_search", place=normalized, queries=queries, attempt=1
            )
            raw_candidates, guide, researcher_text, queries, lookup = await self._run_pipeline(place, place_qid)
            evidence = self._evidence(researcher_text, lookup, place)
            cleaned = self._clean(raw_candidates, evidence, place)
            if not cleaned and (raw_candidates is None or not evidence.strip()):
                logger.warning("place_to_book_couldnt_check", place=normalized)
                return self._not_found(place, normalized)
            if not cleaned and not searched_for_books(queries):
                # Two runs in a row stopped before any book search. Alone that is
                # inconclusive: a real place can end here too.
                logger.warning(
                    "place_to_book_no_book_search", place=normalized, queries=queries, attempt=2
                )
                if not says_place_is_invented(researcher_text, place):
                    # Not "no books here", so it is not remembered as that.
                    logger.warning("place_to_book_couldnt_check", place=normalized)
                    return self._not_found(place, normalized)

        if cleaned and len(cleaned) < TOP_UP_BELOW and self.variant == "search":
            cleaned, guide = await self._top_up(place, cleaned, guide)

        if cleaned and self.variant != "search":
            cleaned = attach_receipts(cleaned, researcher_text, lookup)

        cleaned = in_match_order(cleaned)
        if cleaned:
            result = PlaceToBookResult(
                place=place,
                query=normalized,
                found=True,
                message=None,
                candidates=[PlaceBookCandidateWithReceipts(**c) for c in cleaned],
                **keep_guide_for(guide, cleaned, place),
            )
        else:
            result = self._not_found(place, normalized)
            if says_place_is_invented(researcher_text, place):
                result = result.as_invented_place()

        ttl = PLACE_TO_BOOK_TTL_SECONDS if result.found else _NOT_FOUND_TTL_SECONDS
        await self._write_cache(key, result, ttl)
        logger.info(
            "place_to_book_resolved",
            place=normalized,
            found=result.found,
            count=len(result.candidates),
            mentioned=sum(c.match_type == "mentioned" for c in result.candidates),
        )
        return self._served(result)

    def _served(self, result: PlaceToBookResult) -> PlaceToBookResult:
        """The answer without ``mentioned`` books while they are off. The saved answer
        keeps them, so turning them on asks no model again."""
        if self.mentions or all(c.match_type != "mentioned" for c in result.candidates):
            return result
        kept = [c for c in result.candidates if c.match_type != "mentioned"]
        if kept:
            return result.model_copy(update={"candidates": kept})
        return self._not_found(result.place, result.query).model_copy(update={"cached": result.cached})

    async def _top_up(self, place: str, books: List[dict], guide: dict) -> Tuple[List[dict], dict]:
        """One more run for a short list: its new books go after ``books``. The
        first answer is good on its own, so a failed second run costs nothing.

        Each run's formatter writes its guide from its own books, so two short runs
        that reach 6 books together have no moments. That is accepted: the page
        leaves the section out below three moments, and another model call for
        every small town is not worth it (ai#377 review)."""
        try:
            raw, more, researcher_text, _queries, lookup = await self._run_pipeline(place)
        except Exception as exc:  # noqa: BLE001 - keep the answer we have
            logger.warning("place_to_book_top_up_failed", error=str(exc))
            return books, guide
        found = self._clean(raw, self._evidence(researcher_text, lookup, place), place)
        merged = drop_repeated_titles([*books, *found])
        logger.info("place_to_book_topped_up", before=len(books), after=len(merged))
        return merged, {
            "pick": guide.get("pick") or more.get("pick"),
            "moments": [*(guide.get("moments") or []), *(more.get("moments") or [])],
            "kind_lines": [*(guide.get("kind_lines") or []), *(more.get("kind_lines") or [])],
        }

    def _evidence(self, researcher_text: str, lookup: Optional[WikidataLookup], place: str) -> str:
        """What the grounding filter checks titles against: the researcher's
        text, plus the Wikidata records' titles and authors when this variant
        asked Wikidata. The formatter still reads the records inside ``_NOTE``;
        the note's fixed words are not evidence for any title (ai#327 review).
        A title from neither source is still dropped."""
        if self.variant == "search":
            return researcher_text
        return "\n\n".join(t for t in (researcher_text, records_grounding_text(lookup)) if t)

    def _clean(self, raw_candidates: Optional[List[dict]], evidence: str, place: str) -> List[dict]:
        # The grounding filter fails open on empty evidence. Under ``wikidata``
        # there is no researcher, so empty evidence means no record supports any
        # title: drop them all, and ``resolve`` answers "couldn't check" (ai#327).
        # The other variants drop them too: an empty evidence text means that no
        # researcher searched (``searched_text``).
        if not evidence.strip():
            if raw_candidates:
                logger.warning(
                    "place_to_book_unsupported", variant=self.variant, dropped=len(raw_candidates)
                )
            return []
        grounded = filter_grounded_candidates(raw_candidates, evidence)
        grounded = _only_backed_mentions(grounded, evidence, place)
        return drop_repeated_titles(enforce_label_invariants(drop_unnamed_authors(grounded)))

    async def _read_cache(self, key: str, normalized: str) -> Optional[PlaceToBookResult]:
        """The cached answer, or None. An entry that can't be read is a miss:
        the store outlives the code that wrote it."""
        try:
            cached: Any = await self._cache.get(key)
            if cached is None:
                return None
            return PlaceToBookResult.model_validate(cached).model_copy(update={"cached": True})
        except Exception as exc:  # noqa: BLE001 - a bad entry must never fail the request
            logger.warning("place_to_book_cache_unreadable", place=normalized, error=str(exc))
            return None

    async def _write_cache(self, key: str, result: PlaceToBookResult, ttl_seconds: int) -> None:
        """Store plain data, not a pickled model, so a model change can't break
        reading it back. A failed write only costs the next caller a fresh run."""
        try:
            await self._cache.set(key, result.model_dump(exclude={"cached", "stories"}), ttl_seconds=ttl_seconds)
        except Exception as exc:  # noqa: BLE001 - the reader still gets this answer
            logger.warning("place_to_book_cache_write_failed", place=result.query, error=str(exc))

    def _not_found(self, place: str, normalized: str) -> PlaceToBookResult:
        return PlaceToBookResult(
            place=place,
            query=normalized,
            found=False,
            message=f"We haven't mapped {place} yet.",
            candidates=[],
        )

    async def _run_pipeline(
        self, place: str, place_qid: Optional[str] = None
    ) -> Tuple[Optional[List[dict]], dict, str, List[str], Optional[WikidataLookup]]:
        """Run the pipeline once; return (candidate dicts, the formatter's
        guide (pick, moments, kind lines), researcher text, researcher search queries, Wikidata lookup). Candidates are None when
        the formatter's answer is missing or malformed; the lookup is None
        when this variant did not ask Wikidata."""
        job_id = str(uuid.uuid4())
        user_id = "place2book"

        await self._session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id, state={}
        )

        workflow = create_place_to_book_workflow(
            self._model,
            google_search,
            place=place,
            variant=self.variant,
            wikidata_source=self._wikidata_source,
            place_qid=place_qid,
        )
        langfuse_plugin = self._create_langfuse_plugin()
        runner = self._build_runner(workflow, langfuse_plugin)

        prompt = build_place_to_book_prompt(place)
        message = types.Content(role="user", parts=[types.Part(text=prompt)])

        # Drain via the shared harness pump; no agent_steps means no progress
        # events are produced — we only capture the grounded researcher text.
        capture = RunCapture()
        try:
            async for _ in pump_events(
                runner,
                user_id=user_id,
                session_id=job_id,
                message=message,
                agent_steps={},
                capture=capture,
                capture_authors=PLACE_TO_BOOK_RESEARCHERS,
            ):
                pass
        finally:
            # Codex review, PR #285: langfuse_plugin used to go unreachable
            # the moment this method returned, so a credentialed run's
            # buffered trace was never flushed and could be lost. Flush
            # unconditionally in the finally -- collect_token_usage() is
            # itself a no-op when the plugin is disabled (no credentials
            # configured), and this must still run if the pump raises.
            usage = await collect_token_usage(langfuse_plugin)
            self.last_run["token_usage"] = add_token_usage(self.last_run.get("token_usage"), usage)

        refreshed = await self._session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=job_id
        )
        candidates: Optional[List[dict]] = None
        guide: dict = {}
        lookup: Optional[WikidataLookup] = None
        if refreshed is not None:
            run_state = SessionStateAccessor(refreshed.state)
            candidates = extract_place_to_book_from_state(run_state)
            # Only for ``search``: a book that only a Wikidata record names has no research text to check against.
            if candidates and self.variant == "search":
                handed_over = "\n\n".join(capture.text_for(name) or "" for name in PLACE_TO_BOOK_RESEARCHERS)
                candidates = ground_blurbs(candidates, handed_over, place)
            guide = extract_guide_from_state(run_state)
            lookup = lookup_from(refreshed.state.get(WIKIDATA_LOOKUP_KEY))

        queries = [q for name in PLACE_TO_BOOK_RESEARCHERS for q in capture.queries_for(name)]
        # How many of the researchers that ran used google_search, over every run of this call.
        ran = [name for name in PLACE_TO_BOOK_RESEARCHERS if capture.text_for(name)]
        self.last_run["researchers_ran"] = self.last_run.get("researchers_ran", 0) + len(ran)
        self.last_run["researchers_searched"] = (
            self.last_run.get("researchers_searched", 0) + sum(capture.searched(name) for name in ran)
        )
        self.last_run["search_queries"] = self.last_run.get("search_queries", 0) + len(queries)
        self.last_run["wikidata_status"] = lookup.status if lookup is not None else None
        self.last_run["wikidata_works"] = len(lookup.works) if lookup is not None else 0
        return (
            candidates,
            guide,
            searched_text(capture),
            queries,
            lookup,
        )

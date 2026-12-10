"""Reading highlights for the itinerary page, picked in code (prompt v7).

The page bolds up to two phrases per paragraph (storyland-web
`HighlightedText`). Three live runs on 2026-11-25 showed that asking the
composer to pick them while it writes gives generic picks ("central hub",
"visual splendor") about half the time. So the choice is split:

* **Known names, by code.** The book's title, its author and its main
  characters (discovery's ``book_context.main_characters``) are bolded wherever
  they appear as whole words. Exact every time and free.
* **One specific fact, by the model.** The composer may add one phrase per
  field that is none of those (a named object, work or event, or a number).
  It is kept only if it appears verbatim and holds a name or number, the same
  rule the page applies.

Main places are deliberately NOT bolded: a city name sits in the heading right
above its own overview, so bolding it again guides the eye to nothing.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional, Tuple

MAX_HIGHLIGHTS_PER_FIELD = 2
MAX_MODEL_PICKS_PER_FIELD = 1

# A first or last name on its own is bolded too ("Theo" for "Theo Decker"),
# unless it is one of these, which read as ordinary words at a sentence start.
_NAME_PART_STOPWORDS = frozenset(
    {"the", "a", "an", "and", "of", "de", "la", "le", "van", "von", "der", "mr", "mrs", "ms", "dr", "sir", "lady", "lord"}
)


def phrase_has_name(phrase: str) -> bool:
    """A capital letter (a name, a title) or a digit. Mirrors the page's ``hasName``."""
    return any(ch.isupper() or ch.isdigit() for ch in phrase)


def known_names(title: Optional[str], author: Optional[str], characters: Iterable[Any]) -> List[str]:
    """The names code bolds: title, author (and surname), characters (and first/last name)."""
    names: List[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str):
            value = value.strip()
            if len(value) >= 3 and phrase_has_name(value) and value not in names:
                names.append(value)

    def add_parts(full: str) -> None:
        parts = [p for p in full.split() if p]
        if len(parts) < 2:
            return
        for part in (parts[0], parts[-1]):
            clean = part.strip(".,;:'\"")
            if len(clean) >= 4 and clean.lower() not in _NAME_PART_STOPWORDS:
                add(clean)

    add(title)
    if isinstance(author, str):
        add(author)
        parts = author.split()
        if len(parts) >= 2:
            add(parts[-1].strip(".,"))  # "Mayes", "Christie"
    for character in characters or []:
        if isinstance(character, str):
            add(character)
            add_parts(character)
    return names


def _find_whole(text: str, phrase: str) -> Optional[Tuple[int, int]]:
    match = re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text)
    return (match.start(), match.end()) if match else None


def pick_highlights(text: Any, model_picks: Any, names: List[str]) -> List[str]:
    """Phrases to bold in ``text``: the model's one fact, then known names, max two.

    Each returned phrase appears in ``text`` verbatim and none overlap, so the
    page's own checks keep all of them.
    """
    if not isinstance(text, str) or not text:
        return []
    chosen: List[Tuple[int, int, str]] = []

    def overlaps(span: Tuple[int, int]) -> bool:
        return any(span[0] < e and span[1] > s for s, e, _ in chosen)

    # The model's specific fact first: it is the one thing code cannot find.
    model_kept = 0
    for raw in model_picks if isinstance(model_picks, list) else []:
        if model_kept >= MAX_MODEL_PICKS_PER_FIELD:
            break
        phrase = strip_markdown_emphasis(raw).strip() if isinstance(raw, str) else ""
        if not phrase or not phrase_has_name(phrase):
            continue
        start = text.find(phrase)
        if start < 0 or overlaps((start, start + len(phrase))):
            continue
        chosen.append((start, start + len(phrase), phrase))
        model_kept += 1

    # Then known names, longest first so "Theo Decker" wins over "Theo",
    # each by its first whole-word occurrence.
    for name in sorted(names, key=len, reverse=True):
        if len(chosen) >= MAX_HIGHLIGHTS_PER_FIELD:
            break
        span = _find_whole(text, name)
        if span and not overlaps(span):
            chosen.append((span[0], span[1], name))

    return [phrase for _, _, phrase in sorted(chosen)][:MAX_HIGHLIGHTS_PER_FIELD]


_MD_BOLD_UNDERSCORE = re.compile(r"__(\S(?:.*?\S)?)__")
_MD_STARS = re.compile(r"\*+")
_SPACES = re.compile(r"[ \t]{2,}")

# Text fields of a TripItinerary dict the page shows (Olga, 2026-12-09).
_ITINERARY_TEXT_FIELDS = ("headline", "summary_text")
_CITY_TEXT_FIELDS = ("overview",)
_STOP_TEXT_FIELDS = ("reason", "book_hook", "notes", "filming_scene")


def strip_markdown_emphasis(text: Any) -> Any:
    """Drop markdown emphasis the model wrote anyway: ``**bold**``, ``*it*``, ``__b__``.

    The page bolds on its own (``*_highlights``), so every star in model text
    is printed literally ("the narrative of **Jay Gatsby*", 2026-12-09).
    Prompt v12 forbids markdown; this is the server-side net for when the model
    ignores that. Non-strings are returned unchanged.
    """
    if not isinstance(text, str) or ("*" not in text and "__" not in text):
        return text
    cleaned = _MD_STARS.sub("", _MD_BOLD_UNDERSCORE.sub(r"\1", text))
    return _SPACES.sub(" ", cleaned).strip()


def strip_itinerary_markdown(itinerary: Any) -> Any:
    """Apply ``strip_markdown_emphasis`` to every reader-facing text field, in place."""
    if not isinstance(itinerary, dict):
        return itinerary
    for key in _ITINERARY_TEXT_FIELDS:
        if key in itinerary:
            itinerary[key] = strip_markdown_emphasis(itinerary[key])
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        for key in _CITY_TEXT_FIELDS:
            if key in city:
                city[key] = strip_markdown_emphasis(city[key])
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                for key in _STOP_TEXT_FIELDS:
                    if key in stop:
                        stop[key] = strip_markdown_emphasis(stop[key])
    return itinerary


# A possessive the model wrote without its apostrophe: "William Thackers home",
# "Tonys restaurant" (QA, Notting Hill, 2026-12-09; the trip_composer output
# itself, Langfuse trace 93613ee6). Repaired only when all three hold, so a
# real name ending in s ("Dickens house", "Tennessee Williams house") is never
# touched:
# 1. the bare name is known: a book name, or a capitalized word that appears
#    elsewhere in this journey WITHOUT the s ("Tony"); after a first name the
#    whole name must be known that way ("William Thacker"), so "Tennessee
#    Williams house" stays even when a "William" appears elsewhere;
# 2. the next word is one of these nouns (a home, a place or a relation);
# 3. no "the" before it ("the Tonys", "the Buchanans house" stay as written).
_POSSESSED_NOUNS = (
    "home|house|flat|apartment|room|bedroom|door|garden|gardens|estate|mansion|"
    "cottage|farm|villa|castle|restaurant|cafe|café|bar|pub|shop|bookshop|"
    "bookstore|store|office|studio|workshop|school|church|grave|birthplace|"
    "hotel|boat|car|wedding|party|family|friend|friends|wife|husband|sister|"
    "brother|mother|father|daughter|son|favorite|first|last|own"
)
_MISSING_POSSESSIVE = re.compile(
    r"(?<![\w'’])(?P<the>(?:[Tt]he)\s+)?(?:(?P<first>[A-Z][a-z]+)\s+)?(?P<name>[A-Z][a-z]{2,})s\s+(?=(?:"
    + _POSSESSED_NOUNS
    + r")\b)"
)
_CAPITALIZED_WORD = re.compile(r"(?<![\w'’])([A-Z][a-z]{2,})(?![\w'’])")


def _itinerary_text_fields(itinerary: dict):
    """(container, key) for every reader-facing text field of a TripItinerary dict."""
    for key in _ITINERARY_TEXT_FIELDS:
        yield itinerary, key
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        for key in _CITY_TEXT_FIELDS:
            yield city, key
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                for key in _STOP_TEXT_FIELDS:
                    yield stop, key


def restore_possessive_apostrophes(text: Any, bare_names: Iterable[str], evidence: str = "") -> Any:
    """``"William Thackers home"`` -> ``"William Thacker's home"`` for a known bare name.

    See the rules above ``_POSSESSED_NOUNS``. ``evidence`` is the journey's
    other text, searched for the whole name after a first name. Non-strings are
    returned unchanged.
    """
    if not isinstance(text, str):
        return text
    known = set(bare_names)

    def fix(match: "re.Match[str]") -> str:
        name, first = match.group("name"), match.group("first")
        if match.group("the") or name not in known:
            return match.group(0)
        if first and not re.search(
            r"(?<![\w'’])" + re.escape(f"{first} {name}") + r"(?![\w'’])", evidence
        ):
            return match.group(0)
        return match.group(0).replace(match.group("name") + "s", match.group("name") + "'s", 1)

    return _MISSING_POSSESSIVE.sub(fix, text)


def restore_itinerary_possessives(itinerary: Any, names: Iterable[str] = ()) -> Any:
    """Apply ``restore_possessive_apostrophes`` to every text field, in place.

    The bare names are the known names' words plus every capitalized word the
    journey itself writes without a trailing s.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    fields = [(c, k) for c, k in _itinerary_text_fields(itinerary) if isinstance(c.get(k), str)]
    full_names = [name for name in names if isinstance(name, str)]
    bare = {word for name in full_names for word in name.split()}
    for container, key in fields:
        bare.update(_CAPITALIZED_WORD.findall(container[key]))
    evidence = "\n".join(full_names + [container[key] for container, key in fields])
    for container, key in fields:
        container[key] = restore_possessive_apostrophes(container[key], bare, evidence)
    return itinerary


def apply_reading_highlights(itinerary: Any, names: List[str]) -> Any:
    """Rewrite every highlights list in a TripItinerary dict in place; returns it.

    Fields: ``summary_highlights`` for ``summary_text``, ``overview_highlights``
    for each city's ``overview``, ``highlights`` for each stop's ``reason``.
    Markdown emphasis is stripped from the text fields first, so a highlight
    phrase is matched against the text the page actually shows.
    A non-dict input is returned unchanged.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    strip_itinerary_markdown(itinerary)
    restore_itinerary_possessives(itinerary, names)
    itinerary["summary_highlights"] = pick_highlights(
        itinerary.get("summary_text"), itinerary.get("summary_highlights"), names
    )
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        city["overview_highlights"] = pick_highlights(
            city.get("overview"), city.get("overview_highlights"), names
        )
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                stop["highlights"] = pick_highlights(stop.get("reason"), stop.get("highlights"), names)
    return itinerary


def names_from_state(state_accessor: Any) -> List[str]:
    """Known names from a SessionStateAccessor (book metadata + book_context)."""
    context = getattr(state_accessor, "book_context", None) or {}
    if hasattr(context, "model_dump"):
        context = context.model_dump()
    characters = context.get("main_characters") if isinstance(context, dict) else None
    return known_names(
        getattr(state_accessor, "book_title", None),
        getattr(state_accessor, "author", None),
        characters or [],
    )


# A place name the model wrote all in lowercase ("long island", QA 2026-12-10,
# The Great Gatsby 2013, Day 5). Only names of two or more words are restored:
# a one-word place can be an ordinary word too ("Nice", "Reading", "Bath").
def _place_names(itinerary: Any, book_context: Any) -> List[str]:
    found: List[str] = []

    def add(value: Any) -> None:
        if not isinstance(value, str):
            return
        for part in value.split(","):
            name = part.strip()
            words = name.split()
            if len(words) >= 2 and any(w[:1].isupper() for w in words) and name not in found:
                found.append(name)

    if isinstance(itinerary, dict):
        for city in itinerary.get("cities") or []:
            if isinstance(city, dict):
                add(city.get("name"))
                for stop in city.get("stops") or []:
                    if isinstance(stop, dict):
                        add(stop.get("name"))
    context = book_context.model_dump() if hasattr(book_context, "model_dump") else book_context
    if isinstance(context, dict):
        for key in ("story_locations", "filming_locations"):
            for value in context.get(key) or []:
                add(value)
    return sorted(found, key=len, reverse=True)


def restore_place_case(text: Any, names: List[str]) -> Any:
    """Write a known multi-word place back in its own case where the text has it all lowercase."""
    if not isinstance(text, str) or not names:
        return text
    for name in names:
        pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE)
        text = pattern.sub(lambda m: name if m.group(0).islower() else m.group(0), text)
    return text


def restore_itinerary_place_case(itinerary: Any, book_context: Any = None) -> Any:
    """Apply ``restore_place_case`` to every reader-facing text field, in place."""
    if not isinstance(itinerary, dict):
        return itinerary
    names = _place_names(itinerary, book_context)
    if not names:
        return itinerary
    for key in _ITINERARY_TEXT_FIELDS:
        if key in itinerary:
            itinerary[key] = restore_place_case(itinerary[key], names)
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict):
            continue
        for key in _CITY_TEXT_FIELDS:
            if key in city:
                city[key] = restore_place_case(city[key], names)
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                for key in _STOP_TEXT_FIELDS:
                    if key in stop:
                        stop[key] = restore_place_case(stop[key], names)
    return itinerary

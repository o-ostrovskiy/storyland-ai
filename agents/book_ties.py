"""Drop a suggested book that is tied to nothing (storyland-ai-private#167).

The prompt asks every reason to name a journey city or a theme of the reader's
book. In the evals of 2026-12-16 and 12-22 half of the bad reasons named neither
("the same introspective style of writing").

This module is not hashed into a cache version: the check runs again on every
cached answer, so an edit here must not empty the cache.
"""

import re
import unicodedata
from typing import List, Optional

from common.logging import get_logger

logger = get_logger("storyland.agents.book_ties")

#: A book without a tie is dropped only when this many others have one.
MIN_TIED_BOOKS = 3

# Letters that Unicode does not split into a base letter and an accent.
_BASE_LETTERS = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ð": "d", "ı": "i", "æ": "ae", "œ": "oe"})

# Say nothing about a book, in a theme or in a city's name.
_FUNCTION_WORDS = frozenset(
    "a about across after against amid among an and around as at before behind beyond between by de during for from how "
    "in into it its la le no not of on or over that the their this through to toward towards under until what when "
    "where who why with within without".split()
)
# Words that a theme shares with too many reasons to show a tie ("reinventing a life", "work and identity").
_WEAK_THEME_WORDS = frozenset(
    "book books city day fiction first life literary literature modern new novel novels old one single stories story "
    "time town two war work world".split()
)
# "St. Petersburg" and "Saint Petersburg", "New York" and "New York City".
_OPTIONAL_CITY_WORDS = _FUNCTION_WORDS | {"city", "town", "saint", "st", "ste"}


def _words(text: object) -> List[str]:
    """Casefolded words of ``text`` without accents."""
    folded = unicodedata.normalize("NFKD", str(text or "").casefold())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch)).translate(_BASE_LETTERS)
    return re.findall(r"\w+", folded)


def _stem(word: str) -> str:
    """The first 5 letters, so "satirical" matches "satire" and "expatriates" matches "expatriate"."""
    return word[:5]


def _named_city(words: List[str], city: str) -> bool:
    own = _words(city.split(",")[0])
    name = {w for w in own if w not in _OPTIONAL_CITY_WORDS} or set(own)
    return bool(name) and name <= set(words)


def _shared_theme(words: List[str], theme: str) -> bool:
    own = {w for w in _words(theme) if w not in _FUNCTION_WORDS}
    telling = {_stem(w) for w in own if w not in _WEAK_THEME_WORDS and len(w) > 2}
    stems = {_stem(w) for w in words}
    if telling:
        return bool(telling & stems)
    # "war", "World War II": with no telling word, all of the theme's words have to be there.
    return bool(own) and {_stem(w) for w in own} <= stems


def names_a_tie(reason: object, book_title: str, cities: List[str], themes: List[str]) -> bool:
    """True when ``reason`` names a journey city or shares a telling word with a theme.

    The reader's book title is taken out first: "Night Train to Lisbon" does not make a reason about Lisbon. A title
    that is itself a journey city ("Istanbul: Memories and the City") stays, because the reason may mean the city.
    This reads words, not meaning: it cannot tell a true tie from a false one, and a theme in other words is missed.
    """
    text = str(reason or "")
    short = re.split(r":\s", book_title, maxsplit=1)[0].strip()
    for title in (book_title.strip(), short):
        if title and not any(_words(title) == _words(city.split(",")[0]) for city in cities):
            text = re.sub(rf"(?<!\w){re.escape(title)}(?!\w)", " ", text, flags=re.IGNORECASE)
    words = _words(text)
    return any(_named_city(words, c) for c in cities) or any(_shared_theme(words, t) for t in themes)


def drop_untied_books(
    rec_dict: Optional[dict], book_title: str, cities: List[str], themes: List[str], floor: int = MIN_TIED_BOOKS
) -> Optional[dict]:
    """Drop the books whose reason names no tie, when enough others have one.

    Enough is ``MIN_TIED_BOOKS``, or ``floor`` (the configured minimum of an answer) when that is higher. Without
    saved themes nothing is dropped: the prompt then lets the model use a theme of its own, which this check cannot
    see. Anything that is not the expected shape is left as it was.
    """
    if not isinstance(rec_dict, dict) or not themes:
        return rec_dict
    recs = rec_dict.get("recommendations")
    if not isinstance(recs, list):
        return rec_dict
    tied = [r for r in recs if isinstance(r, dict) and names_a_tie(r.get("reason"), book_title, cities, themes)]
    if len(tied) == len(recs) or len(tied) < max(MIN_TIED_BOOKS, floor):
        return rec_dict
    logger.info("book_recommendations_untied_dropped", kept=len(tied), dropped=len(recs) - len(tied))
    return {**rec_dict, "recommendations": tied}

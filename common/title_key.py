"""One key for the spellings of one book's title (ADR #54).

Used only to compare and to key: the title of the request, cleaned by
``common.label_text``, is what the reader and the researchers see. Always used next to the author's key
(``common.author_key``), never alone.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# What may follow ":" or " - " without naming another work. Anything else stays:
# "Mistborn: The Final Empire" and "Mistborn: The Well of Ascension" are two
# books. "Stories", "Poems" and "A Play" are left out on purpose, because an
# author can publish both "The Lottery" and "The Lottery: Stories".
_FORMAT_SUBTITLES = frozenset({"a novel", "novel", "the novel", "a novella", "a memoir"})

_SUBTITLE = re.compile(r"^(?P<head>.*\S)\s*(?::|\s[-–—]\s)(?P<tail>[^:]*)$", re.DOTALL)

# Marks that are only an accent, by the script of the letter before them.
# Elsewhere a mark can be a vowel or change the letter (Hindi, Thai, Japanese,
# the Russian "\u0439"), so dropping it could merge two titles.
_ANY_MARK = None
_STRESS = frozenset("\u0300\u0301")
_ACCENTS = {"LATIN": _ANY_MARK, "GREEK": _ANY_MARK, "CYRILLIC": _STRESS}


def _drop_accents(text: str) -> str:
    kept = []
    accents = frozenset()
    # Russian prints "\u0451" as plain "\u0435" about as often as not.
    for ch in unicodedata.normalize("NFKD", text).replace("\u0435\u0308", "\u0435"):
        if unicodedata.combining(ch):
            if accents is _ANY_MARK or ch in accents:
                continue
        else:
            accents = _ACCENTS.get(unicodedata.name(ch, "").partition(" ")[0], frozenset())
        kept.append(ch)
    return unicodedata.normalize("NFC", "".join(kept))


def _fold(text: str) -> str:
    """Lower case, no accents, every run of punctuation and spaces one space.

    Symbols stay ("C++" is not "C"), and so does "#" ("C#").
    """
    plain = _drop_accents(text.lower().replace("&", " and "))
    spaced = "".join(" " if ch != "#" and unicodedata.category(ch)[0] in "PZC" else ch for ch in plain)
    return " ".join(spaced.split())


def title_key(title: Optional[str]) -> str:
    """``title`` without case, accents, punctuation, extra spaces, or a
    subtitle that only names the format: ``"Rebecca: A Novel"`` -> ``"rebecca"``.

    A leading article stays, because it can be the difference between two books
    by one author. A title of plain lower-case words is its own key, so it
    keeps the cache entry it had before this rule.
    """
    raw = (title or "").strip()
    match = _SUBTITLE.match(raw)
    if match and _fold(match["tail"]) in _FORMAT_SUBTITLES and _fold(match["head"]):
        return _fold(match["head"])
    # A title with no letters or digits ("...") must not turn into "no title".
    return _fold(raw) or raw.lower()

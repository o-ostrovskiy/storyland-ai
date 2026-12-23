"""A title or an author's name as one clean line (ADR #60).

A request's title and author are cleaned once, when the request is read, the way
a place already is (``common.place_text``), so every later step works with the
same text.

A title is freer than a place: letters, digits, accents, symbols and punctuation
of every script stay. What goes: characters that draw nothing, line breaks,
curly braces, small letters written as marks above another letter, long piles of
accents and long runs of punctuation. An author's name also loses symbols
outside ASCII, like its key (``common.author_key``).
"""

from __future__ import annotations

import re
import unicodedata

from common.place_text import _INVISIBLE, _JOINERS, _joins

MAX_ACCENTS = 4
MAX_PUNCTUATION_RUN = 4

# Letters written as marks: medieval, phonetic and liturgical, never in a printed title.
_LETTER_MARKS = re.compile(
    "[\u0363-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\u2de0-\u2dff\ua66f-\ua67d\ua69e\ua69f"
    "\ua8e0-\ua8ff\ufe20-\ufe2f\U0001e000-\U0001e08f]"
)
_BLANK_BRAILLE = "\u2800"
_DROPPED = _INVISIBLE | {"{", "}", _BLANK_BRAILLE}


def _drawn(text: str) -> str:
    """``text`` without the characters that draw nothing. A joiner stays where a script is spelled with it."""
    return "".join(
        ch
        for i, ch in enumerate(text)
        if (ch in _JOINERS and _joins(text, i))
        or (ch not in _DROPPED and unicodedata.category(ch)[0] != "C")
    )


def _few_accents(text: str) -> str:
    out, pile = [], 0
    for ch in text:
        pile = pile + 1 if unicodedata.category(ch)[0] == "M" else 0
        if pile <= MAX_ACCENTS:
            out.append(ch)
    return "".join(out)


def _short_runs(text: str, marks_are: str) -> str:
    """Each run of ``marks_are`` characters (Unicode categories, "P" is punctuation) longer than ``MAX_PUNCTUATION_RUN``,
    spaces between included, as its first one."""
    out: list[str] = []
    run: list[str] = []
    for ch in text + "\0":
        if ch == " " or unicodedata.category(ch)[0] in marks_are:
            run.append(ch)
            continue
        marks = [m for m in run if m != " "]
        out += [marks[0], " "] if len(marks) > MAX_PUNCTUATION_RUN else run
        out.append(ch)
        run = []
    return "".join(out[:-1])


def _clean(text: str, marks_are: str) -> str:
    text = _LETTER_MARKS.sub("", " ".join(text.split()))
    return " ".join(_short_runs(_few_accents(_drawn(text)), marks_are).split())


def clean_title(title: str) -> str:
    """``title`` as one clean line; "" when nothing readable is left."""
    return _clean(title, "P")


def clean_author(author: str) -> str:
    """``author`` cleaned like a title, without symbols outside ASCII."""
    kept = "".join(ch for ch in author if ch.isascii() or unicodedata.category(ch)[0] != "S")
    return _clean(kept, "PS")

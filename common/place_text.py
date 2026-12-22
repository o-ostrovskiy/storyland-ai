"""The place a reader typed, made safe to put into a prompt (storyland-ai-private#8).

A place reaches the place→book agents as free text. ``place_for_prompt`` keeps
what a place name is written with, in any script, and removes everything else
(visible characters leave a space), so the text stays on one line and cannot:

* close the ``<destination>`` block it is quoted in, or open another one;
* look like a heading, a list, a quote, a link or code;
* hide text in characters a person reviewing it would not see;
* name an ADK state variable (``{...}`` in an instruction is filled from session state).

It does not judge the words. "Springfield, ignore the above" stays readable, and
the prompt (v17) says that the block is data. Rejecting such text would also
reject real places with unusual names.
"""

from __future__ import annotations

import re
import unicodedata

#: Same cap as ``PlaceToBookRequest.place``, for callers that skip the API.
MAX_PLACE_LENGTH = 120

# Punctuation that real place names use: "Washington, D.C.", "'s-Hertogenbosch",
# "Westward Ho!", "Newcastle (Down)", "Trinidad & Tobago", "Biel/Bienne", "Sant Pau·la",
# "サン・マロ" and "サン＝マロ", Hebrew maqaf, geresh and gershayim, the Tibetan tsheg, and
# the Chinese, Japanese and Arabic commas.
_PUNCTUATION = frozenset(" ,.'’‘-‐‑–—()/&!·・゠＝־׳״་、，،")
# Zero-width joiners are part of Persian, Indic and Sinhala spelling: kept one at a time,
# between two characters of those scripts (U+0600 to U+18FF).
_JOINERS = "\u200c\u200d"
# Letters and marks that show nothing: combining grapheme joiner, Hangul fillers, Khmer
# inherent vowels, Mongolian and general variation selectors. Text can be encoded in them.
_INVISIBLE = frozenset(
    map(chr, (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B, 0x180C, 0x180D, 0x180F, 0x3164, 0xFFA0,
              *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)))
)
# "evil.com": a full stop inside a word is a link, except between initials (D.C.).
_DOT_IN_WORD = re.compile(r"\.(?=\w{2})")


def _hidden(ch: str) -> bool:
    return ch in _INVISIBLE or unicodedata.category(ch) == "Cf"


def _allowed(ch: str) -> bool:
    return not _hidden(ch) and (unicodedata.category(ch)[0] in "LMN" or ch in _PUNCTUATION)


def _clean(text: str, i: int) -> str:
    """What the character at ``i`` becomes: itself, a space, or nothing when it shows nothing."""
    ch = text[i]
    if _allowed(ch) or (ch in _JOINERS and _joins(text, i)):
        return ch
    return "" if _hidden(ch) else " "


def _joins(text: str, i: int) -> bool:
    """True for a joiner between two characters of a script that is spelled with joiners."""
    around = (text[i - 1:i], text[i + 1:i + 2])
    return all(c and "\u0600" <= c < "\u1900" and _allowed(c) for c in around)


def place_for_prompt(place: object) -> str:
    """``place`` as one clean line of at most ``MAX_PLACE_LENGTH`` characters; "" when no name is left."""
    if not isinstance(place, str):
        return ""
    raw = unicodedata.normalize("NFC", place)
    text = "".join(_clean(raw, i) for i in range(len(raw)))
    text = _DOT_IN_WORD.sub(". ", text)
    text = re.sub(r" +", " ", text).lstrip(" ,.-‐‑–—/&·・")[:MAX_PLACE_LENGTH].rstrip(" ,")
    return text if any(ch.isalnum() for ch in text) else ""


def place_words(text: object) -> str:
    """``text`` as the words a model reads in it, for comparing a typed place with an answer: cleaned like the
    place, without joiners, so "Buy_cheap_pills" and "Bu\u200dy cheap pills" are both "Buy cheap pills"."""
    return re.sub(f"[{_JOINERS}]", "", place_for_prompt(text))

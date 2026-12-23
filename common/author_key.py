"""One key for the spellings of one author's name (ADR #53).

Used only to compare and to key: the name in the request, cleaned by
``common.label_text``, is what the reader and the researchers see.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# Anything but a letter or digit, in any script.
_NOT_ALNUM = re.compile(r"[\W_]+")

# Titles that library catalogs put before a name they also list without it.
# Short on purpose: "Lord", "Dr." or "Jr." can be what tells two names apart.
_HONORIFICS = frozenset({"dame", "sir"})


def author_key(name: Optional[str]) -> str:
    """``name`` without case, accents, punctuation, extra spaces or a leading
    "Dame" or "Sir": ``"Dame Daphne Du Maurier"`` -> ``"daphne du maurier"``.

    The fold is the backend's ``journey_key`` (``app/saved_destinations/keys.py``
    in storyland-services); the honorific is ours. Nothing else is guessed:
    "J. Austen" and "Jane Austen", or "Dumas" and "Dumas fils", stay apart. An
    honorific goes only when at least two words follow it, so "Sir Gawain"
    keeps his.
    """
    raw = (name or "").strip().lower()
    decomposed = unicodedata.normalize("NFKD", (name or "").replace("&", " and "))
    plain = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    folded = _NOT_ALNUM.sub(" ", plain.lower()).strip()
    head, _, rest = folded.partition(" ")
    if head in _HONORIFICS and " " in rest:
        folded = rest
    # A name with no letters or digits must not turn into "no author".
    return folded or raw

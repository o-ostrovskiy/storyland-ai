"""Flag a stop text that moves somebody from or to a town only one researcher knows (ai-private#170).

A journey through Unaccustomed Earth said "Usha lives in this neighborhood after moving
from Berlin". Nobody in the book does. The sentence was no invention of the composer: the
landmark researcher had written it about that very place. So "is it in the research?"
cannot catch it. What gives it away is that no other step of the research knows Berlin:
it is not among the book's locations, the researched cities, the author's places or the
towns where the researched places stand.

``unconfirmed_moves`` returns such sentences. It changes nothing: a true detail can be
missing from the other steps too, so the log line ``moves_unconfirmed`` is for a person
to read. Countries are not checked, and with no city list there is nothing to compare.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

from core.guardrails.region_cities import _entries, holds, strings, words
from core.guardrails.written_here import split_sentences
from models.place_key import resolve_country_name

_NAME = r"[A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+){0,2}"
_MOVE = re.compile(
    r"\b(?:mov(?:e|es|ed|ing)|relocat(?:e|es|ed|ing)|(?:em|im)migrat(?:e|es|ed|ing)|arriv(?:e|es|ed|ing)|"
    rf"fle(?:e|es|d|eing)|com(?:e|es|ing)|came)\s+(?:(?:here|there|away|back|over)\s+)?(?:from|to)\s+(?P<town>{_NAME})"
)
_FIELDS = ("reason", "book_hook", "notes")


def _known(payloads: List[object], itinerary: dict) -> List[List[str]]:
    """Every text that can confirm a town. A landmark's ``connection`` cannot: it is the
    line that the stop's own text was written from."""
    texts: List[object] = []
    for payload in payloads:
        landmarks = _entries(payload, "landmarks")
        if landmarks:
            texts += [m.get(k) for m in landmarks for k in ("name", "city", "region", "address")]
        else:
            texts += strings(payload)
    for city in itinerary.get("cities") or []:
        if isinstance(city, dict):
            texts.append(city.get("name"))
            texts += [s.get("name") for s in city.get("stops") or [] if isinstance(s, dict)]
    return [w for t in texts if (w := words(t))]


def unconfirmed_moves(itinerary: Optional[dict], payloads: Iterable[object]) -> List[Tuple[str, str, str]]:
    """``(stop, town, sentence)`` for each move whose town nothing else in the research names."""
    payloads = [p for p in payloads if p]
    if not isinstance(itinerary, dict) or not any(_entries(p, "cities") for p in payloads):
        return []
    known: Optional[List[List[str]]] = None
    found = []
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            for text in (stop.get(f) for f in _FIELDS) if isinstance(stop, dict) else ():
                for sentence in split_sentences(text) if isinstance(text, str) else ():
                    for match in _MOVE.finditer(sentence):
                        town = match["town"]
                        if resolve_country_name(town) is not None:
                            continue
                        if known is None:  # most journeys move nobody: read the research only then
                            known = _known(payloads, itinerary)
                        if not any(holds(t, words(town)) for t in known):
                            found.append((str(stop.get("name")), town, sentence))
    return found

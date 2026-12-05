"""A deterministic check for an invented reason (storyland-ai-private#75).

Our Porto page once said: "The author's descriptions of Porto's historic
riverside are so evocative that the city awarded him its Medal of Honour."
The award is real; the reason is ours. None of the six judge dimensions looks
for this, so this check does, with no model call and no running cost.

It flags a sentence that joins a real-world event (an award, a medal, a
statue, a street named after someone) to a literary judgement (evocative
descriptions, vivid prose, a loving portrait) with a causal connective
("because", "so ... that", "which is why", "earned"), with the connective
between the two. A connective that opens the sentence ("Because his
descriptions are so evocative, the city awarded him ...") counts when the
judgement is in its clause, before the first comma, and the event comes after
that comma. The same fact without the causal clause passes, and so does an
ordinary causal sentence about a book's plot, which has no real-world event
in it.

It is a tripwire, not a fact-checker: it finds the shape of the Porto
sentence, not every unsupported claim. It reads word lists and word order, not
grammar, so it also flags two shapes that make no causal claim about the
writing (known limits; the flag is a report line, never a gate):
- the judgement describes the event's subject, not its cause: "Porto's
  riverside, so vividly described by Zimler, earned UNESCO status in 1996."
- the "so ... that" clause has another result, and the event follows in a
  separate clause: "His descriptions of Porto are so evocative that readers
  flock there, and he won a prize." It runs in the unit suite over recorded
place->book blurbs and as a report line in the scheduled eval. It is not an
always-on check over production output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

# A real-world event that happens to an author or a book outside its pages.
_EVENT = re.compile(
    r"\b(?:"
    r"award(?:ed|s)?|medals?|prizes?|laureate|knighted|"
    r"honou?r(?:ary|ed|s)?(?!\s+of\b)|"  # "in honour of" is not an award
    r"citizenship|freedom of the city|keys? to the city|"
    r"statues?|plaques?|named (?:\w+ ){0,3}after|renamed|"
    r"commemorat\w*|declared|unesco"
    r")\b",
    re.IGNORECASE,
)

# A judgement of the writing itself.
_JUDGEMENT = re.compile(
    r"\b(?:"
    r"evocative\w*|vivid\w*|descriptions?|described|prose|portraits?|portrayals?|"
    r"depict\w*|captur\w*|lyrical\w*|beautiful\w*|loving\w*|love letter|"
    r"brought (?:\w+ ){0,3}to life|immortali[sz]\w*|rendering|writing"
    r")\b",
    re.IGNORECASE,
)

# A causal connective that turns the judgement into the event's reason.
_CAUSAL = re.compile(
    r"\b(?:"
    r"because|which is why|that is why|that's why|thanks to|in recognition of|"
    r"as a result|earn(?:ed|s|ing)?|"
    r"(?:so|such)(?:\s+[\w'’-]+){1,4}?\s+that"
    r")\b",
    re.IGNORECASE,
)

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")

# What may come before a connective that still opens its sentence.
_OPENING_PUNCTUATION = " \t\"'“‘("


@dataclass(frozen=True)
class InventedReason:
    """One flagged sentence and the three words that flagged it."""

    sentence: str
    event: str
    judgement: str
    connective: str


def split_sentences(text: str) -> List[str]:
    """Sentences of a short blurb; good enough for one- to three-sentence fields."""
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def check_sentence(sentence: str) -> Optional[InventedReason]:
    """The flag for one sentence, or None.

    Flagged when a causal connective sits between an event and a judgement
    (either order): the judgement is then given as the event's cause. A
    connective inside "so evocative that" counts its own adjective as the
    judgement. A connective that opens the sentence is flagged when the
    judgement is in its own clause (before the first comma) and the event
    comes after that comma; an opening clause with no judgement in it
    ("Because it rained all week, ...") is not.
    """
    events = list(_EVENT.finditer(sentence))
    judgements = list(_JUDGEMENT.finditer(sentence))
    if not events or not judgements:
        return None
    for causal in _CAUSAL.finditer(sentence):
        cs, ce = causal.start(), causal.end()
        opens = not sentence[:cs].strip(_OPENING_PUNCTUATION)
        comma = sentence.find(",", ce) if opens else -1
        for e in events:
            for j in judgements:
                judgement_then_event = j.start() < ce and e.start() >= ce
                event_then_judgement = e.end() <= cs and j.start() >= cs
                opening_clause = comma > 0 and ce <= j.start() < comma < e.start()
                if judgement_then_event or event_then_judgement or opening_clause:
                    return InventedReason(sentence, e.group(0), j.group(0), causal.group(0))
    return None


def find_invented_reasons(text: Any) -> List[InventedReason]:
    """Every flagged sentence in one text field (non-strings give none)."""
    if not isinstance(text, str) or not text.strip():
        return []
    return [flag for s in split_sentences(text) if (flag := check_sentence(s))]


def scan_texts(texts: Iterable[Any]) -> Dict[str, Any]:
    """Count over many text fields: sentences checked, and the flagged ones."""
    checked = 0
    flagged: List[str] = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            continue
        sentences = split_sentences(text)
        checked += len(sentences)
        flagged.extend(f.sentence for s in sentences if (f := check_sentence(s)))
    return {"sentences_checked": checked, "flagged": flagged}


# Itinerary fields a reader reads as prose (the composer's own words): the
# string fields of TripItinerary, CityPlan and CityStop in models/itinerary.py.
_ITINERARY_FIELDS = ("summary_text", "headline")
_CITY_FIELDS = ("overview",)
_STOP_FIELDS = ("reason", "notes", "book_hook")


def itinerary_texts(itinerary_data: Any) -> List[str]:
    """The prose fields of one itinerary (a ComposerEnvelope is unwrapped)."""
    if not isinstance(itinerary_data, dict):
        return []
    inner = itinerary_data.get("itinerary")
    if isinstance(inner, dict) and "cities" not in itinerary_data:
        itinerary_data = inner
    texts: List[str] = [itinerary_data.get(k) for k in _ITINERARY_FIELDS]
    for city in itinerary_data.get("cities") or []:
        if not isinstance(city, dict):
            continue
        texts.extend(city.get(k) for k in _CITY_FIELDS)
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                texts.extend(stop.get(k) for k in _STOP_FIELDS)
    return [t for t in texts if isinstance(t, str)]


def summarize_invented_reasons(itinerary_data: Any) -> Optional[Dict[str, Any]]:
    """Per-case facts for the scheduled eval; None when there is no itinerary."""
    texts = itinerary_texts(itinerary_data)
    if not texts:
        return None
    return scan_texts(texts)


def aggregate_invented_reasons(case_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Roll per-case facts up to the dataset. None when no case had an itinerary."""
    present = [c["invented_reasons"] for c in case_results if c.get("invented_reasons")]
    if not present:
        return None
    flagged = [s for e in present for s in e["flagged"]]
    return {
        "cases": len(present),
        "cases_flagged": sum(1 for e in present if e["flagged"]),
        "sentences_checked": sum(e["sentences_checked"] for e in present),
        "flagged": flagged,
    }

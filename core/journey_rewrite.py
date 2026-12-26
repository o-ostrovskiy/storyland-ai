"""Rewrite a saved journey's text and keep its stops (services#378, 2026-12-10).

Olga: «Мы все пересчитываем… И текст тоже переписываем.» Every Library journey
goes to prod with current text. For some journeys the old stops are better
than a fresh composition (Harry Potter's Glenfinnan Viaduct, The Raven's
Richmond and Charlottesville), so this rewrites only the words a reader reads:
the headline, the opening, each town's overview, each stop's reason, hook and
tip (``notes``), and the travel note. Towns, stops, order, days, addresses, labels and screen
claims are kept exactly; code checks that, and refuses an answer that changed
them or still writes the old language ("This itinerary", "Tailored for",
"your preference", a budget or pace line) anywhere in the journey's text, the
tips included (QA 155), or opens with the stock "This journey…" (QA 156).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Optional

from common.logging import get_logger
from core.reading_highlights import (
    apply_reading_highlights,
    known_names,
    restore_itinerary_place_case,
    strip_itinerary_markdown,
)

logger = get_logger("storyland.core.journey_rewrite")

#: The rewrite prompt's version: agents/prompts/<version>.json holds every fixed
#: word of it (2026-12-13, "every prompt we use must be versioned"). A wording
#: change is a new file and a bump here, with an entry in
#: evaluation/PROMPT_CHANGELOG.md and a run of ``make eval-journey-rewrite``.
JOURNEY_REWRITE_PROMPT_VERSION = "journey_rewrite_v3"
_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "agents" / "prompts"


@lru_cache(maxsize=None)
def rewrite_prompt_text(version: str = JOURNEY_REWRITE_PROMPT_VERSION) -> dict:
    """The fixed text of a rewrite prompt version. Raises FileNotFoundError for an unknown version."""
    return json.loads((_PROMPTS_DIR / f"{version}.json").read_text(encoding="utf-8"))


def journey_rewrite_prompt_hash(version: str = JOURNEY_REWRITE_PROMPT_VERSION) -> str:
    """Short hash of the version file's content; '' if unreadable, never raises."""
    try:
        return hashlib.sha1((_PROMPTS_DIR / f"{version}.json").read_bytes()).hexdigest()[:12]
    except OSError:
        return ""

#: The old prompts' language, which no rewritten text may keep.
OLD_LANGUAGE = re.compile(
    r"\bthis itinerary\b|\btailored (?:for|to)\b|\byour preferences?\b|\bbudget\b|\bmoderate pace\b|"
    r"\brelaxed pace\b|\bfast-paced\b|\bbudget-conscious\b|\bpace\b|\bpreferences?\b|\btravel style\b|"
    # QA 162 (Olga, 2026-12-10: "journey", never "trip", everywhere on the site).
    r"\btrips?\b",
    re.IGNORECASE,
)
#: QA 156 and 161: a sentence that talks about the journey instead of the
#: story. Any sentence of the opening, the headline, a town's overview or the
#: travel note, not only the first: after QA 156, eight of nine openings moved
#: "This journey follows…" to their second sentence.
STOCK_OPENING = re.compile(
    r"(?:^|[.!?:;]\s+)(?:this|the|our|your)\s+(?:journey|trip|route|itinerary|tour)\b|\byou will (?:see|visit|walk|follow)\b",
    re.IGNORECASE,
)
#: QA 161: the opening is about the story, so it does not name the journey at
#: all. Told only "no sentence starts with This journey", the model wrote it in
#: the second sentence eight times out of nine, three tries each.
FRAME_WORD = re.compile(r"\b(?:journey|journeys|trip|trips|route|routes|itinerary|tour)\b", re.IGNORECASE)
#: ai-private#183 (Olga's rule): no text says that a story is "set in" a place. "Prague
#: serves as the location for the scenes set in Zurich" was on prod. The story has to be
#: what is set: "Lines from the book are set in the pavement", "a series of plaques is set
#: in the wall", "Emma is set on finding a husband", "a film set in Malta" and "the fog sets
#: the scene" are ordinary sentences, and each false hit costs a paid rewrite
#: (``_story_set_in``).
_STORY = (
    r"(?:scenes?|stor(?:y|ies)|novels?|novellas?|books?|films?|movies?|series(?!\s+of\b)|chapters?|episodes?|plots?|"
    r"memoirs?|plays?|poems?|tales?|sagas?|sequences?|finale|adaptation)"
)
_NAME = r"(?-i:(?:(?:the|a|an|early|late)\s+)*[A-Z0-9])"
#: Not a place of a story: "set in motion", "set in the pavement", "set in her ways".
_NO_PLACE = (
    r"(?!\s+(?:(?:the|a|its|this)\s+)?(?:motion|stone|type|fire|place|gold|silver|bronze|marble|glass|concrete|brick|course|"
    r"pavement|sidewalk|walls?|floor|ground|window|frame|sand)\b|\s+(?:his|her|their|its|my|your)\b)"
)
_WHERE = rf"(?:in\b{_NO_PLACE}|(?:on|at)\s+{_NAME})"
#: Before the story's word: then something else is set ("Lines from the book are set").
_PART_OF_IT = re.compile(r"\b(?P<of>from|of|in|to|by|with|on|about)\s+(?:(?:the|this|that|his|her|its|their|a|an)\s+)?$", re.IGNORECASE)
_SHARE = re.compile(r"\b(?:much|most|half|parts?|all|some|rest|bulk|third|quarter|end|beginning|opening|start)\s+$", re.IGNORECASE)
#: QA 167 (design review round 8): stock travel words and the AI fingerprints
#: from storyland_marketing's ANTI-AI-WRITING-GUIDE §1, §1b ("real" and its
#: family) and §1c (travel-copy clichés). "Towering peaks echo the isolation and
#: grandeur…" on Atlas Shrugged read as generated.
#: Each pattern with the word that the prompts print for it: ``refused_words`` gives the
#: composer the same list that the check reads (ai-private#190).
_STOCK = (
    ("hidden gem", r"hidden gems?"), ("off the beaten path", "off the beaten path"), ("tucked away", "tucked away"),
    ("treasure trove", "treasure trove"), ("nestled", "nestled"), ("bustling", "bustling"), ("sprawling", "sprawling"),
    ("lush", "lush"), ("serene", "serene"), ("picturesque", "picturesque"), ("quaint", "quaint"), ("charming", "charming"),
    ("breathtaking", "breathtaking"), ("stunning", "stunning"), ("unforgettable", "unforgettable"),
    ("magical", r"magical(?! realism)"), ("enchanting", "enchanting"), ("iconic", "iconic"), ("timeless", "timeless"),
    ("storied", "storied"), ("boasts", r"boasts?"), ("steeped in", "steeped in"),
    ("rich history", r"rich (?:history|heritage)"), ("must-see", r"must-(?:see|visit)"), ("tapestry", "tapestry"),
    ("testament to", "testament to"), ("intricate", "intricate"), ("pivotal", "pivotal"), ("curated", "curated"),
    ("immersive", "immersive"), ("step into", "step into"), ("transports you", r"transports? you"),
    ("comes alive", r"comes? alive"), ("immerse yourself", "immerse yourself"),
    ("in the footsteps of", "in the footsteps of"), ("literary pilgrimage", "literary pilgrimage"),
    ("at the heart of", r"(?:in|at) the heart of"), ("delve", "delve"), ("embark", "embark"), ("vibrant", "vibrant"),
    ("towering", "towering"), ("rugged", "rugged"), ("grandeur", "grandeur"), ("majestic", "majestic"),
    ("awe-inspiring", "awe-inspiring"), ("evocative", "evocative"), ("atmospheric", "atmospheric"), ("eerie", "eerie"),
    ("sinister", "sinister"), ("haunting", "haunting"), ("brooding", "brooding"), ("ominous", "ominous"),
    ("real", r"real(?! estate)"), ("actual", r"actual(?:ly)?"), ("genuine", r"genuine(?:ly)?"),
    ("authentic", r"authentic(?:ally)?"), ("truly", "truly"),
)
STOCK_WORDS = re.compile(r"\b(?:" + "|".join(pattern for _, pattern in _STOCK) + r")\b", re.IGNORECASE)
#: QA 167: "the rugged beauty of the region reflects the independence…": a
#: place said to stand for a theme instead of what happens there.
_MIRROR = (
    ("reflects", r"reflects?|reflecting"), ("echoes", r"echo(?:es|ing)?"), ("mirrors", r"mirrors?|mirroring"),
    ("evokes", r"evokes?|evoking"), ("embodies", r"embod(?:y|ies|ying)"),
    ("captures the spirit", r"captures? the (?:spirit|essence|mood|feeling)"), ("speaks to", r"speaks? to"),
    ("represents", r"(?<!\bto )represents?|representing"), ("symbolizes", r"symboli[sz](?:es|e|ing)"),
    ("stands for", r"stands? for"),
)
MIRROR = re.compile(r"\b(?:" + "|".join(pattern for _, pattern in _MIRROR) + r")\b", re.IGNORECASE)


def refused_words() -> tuple[str, ...]:
    """The words that the check refuses in every text, as the prompts print them."""
    return tuple(word for word, _ in _STOCK + _MIRROR)


#: QA 168: a claim of proof needs a source a reader can open.
PROOF_CLAIM = re.compile(
    r"\b(?:documented|well-documented|historically recorded|confirmed|proven|records show|it is known)\b",
    re.IGNORECASE,
)
#: QA 168: a source line that names no work, chapter or page ("Documented
#: local history regarding Ayn Rand's research trips…") cites nothing.
VAGUE_SOURCE = re.compile(
    r"\b(?:documented|local history|historical records?|research|records show|sources? (?:say|indicate|suggest)|"
    r"according to (?:local|historians|tradition))\b",
    re.IGNORECASE,
)
#: QA 169: an opening made of commands to the reader ("Follow the film
#: production… See the sites…") instead of the story. Headlines may still
#: start with a plain verb. "Start in the Dublin suburb…" (ai-private#186).
IMPERATIVE = re.compile(
    r"(?:^|[.!?]\s+)(follow|see|visit|walk|explore|discover|ride|take|stroll|head|tour|trace|step|stop|"
    r"(?:start|begin)(?=\s+(?:in|at|on|with|from|by|near|here|where|outside|inside|along|your|the)\b))\b",
    re.IGNORECASE,
)
#: QA 169 point 5: "These locations served as the physical model for Galt's
#: Gulch" states as fact what the journey's own stop only attributes to
#: readers. When a stop attributes a model, a model claim in the opening,
#: headline, an overview or the travel note needs an attribution too. A model
#: the stops state plainly (Cowan Bridge for Lowood) is left alone.
MODEL_CLAIM = re.compile(r"\b(?:served as|serves as|was|were|is|are)\s+(?:the|a)\s+(?:\w+\s+)?(?:model|inspiration)\b", re.IGNORECASE)
ATTRIBUTED = re.compile(r"\b(?:readers|often|said|believed|thought|named|likely|may|might|according)\b", re.IGNORECASE)
#: ai-private#143: a film's "story happens here" stop whose text says the film
#: was shot there ("The film used these spaces…" at Sands Point, while The
#: Great Gatsby 2013 was shot in Sydney). Deliberately not ``_FILMING_TEXT`` in
#: core/guardrails/screen_claims.py: that one DEMOTES the stop to filmed_here,
#: which then drops it for having no scene, and the story place is lost. Here
#: the stop stays and only its text is rewritten.
FILMED_CLAIM = re.compile(
    r"\b(?:the\s+)?(?:film|movie|production|filmmakers?|crew|director)\s+(?:used|uses|shot|filmed|showed|shows|recreated|captured)\b"
    r"|\b(?:location|locations|set|spaces?)\s+used\s+(?:for|as|to)\b"
    r"|\bused\s+(?:as|for)\s+(?:the\s+|a\s+)?(?:filming\s+)?(?:location|set|backdrop|stand-?in)\b"
    r"|\b(?:was|were)\s+filmed\b"  # not "shot": "Gatsby was shot in his pool" is the story
    r"|\bfilming\s+location\b"
    r"|\b(?:stood|stands)\s+in\s+for\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def new_years(old: dict, old_note: str, new: dict, new_note: str) -> list[str]:
    """Years the rewrite added. QA 169: "Ayn Rand visited Ouray in 1951" came
    from the prompt's own example, and 1816 and 1985 arrived with no source;
    a text-only rewrite adds no new fact, so no new year either."""
    before = set(_YEAR.findall(" ".join(_texts(old) + [old_note or ""])))
    return sorted(set(_YEAR.findall(" ".join(_texts(new) + [new_note or ""]))) - before)


#: Stop fields that hold a place's identity, not prose: never checked for old language.
_NOT_PROSE = {"name", "address", "country", "type", "source", "match_type", "grounding_source",
              "time_of_day", "screen_claim", "url", "image_url", "place_id"}
#: Prose that the rewrite sends along and never changes (``merge``). A word in it is no
#: reason to ask for a rewrite: the answer would be refused three times for a text it may
#: not touch, and the reader would lose the good new texts too (Codex on ai#401).
_KEPT_AS_IS = {"filming_scene", "world_name"}
_BROKEN = re.compile(r"%[0-9a-fA-F]{2}|�|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


#: "St. James's Park" and "J. K. Rowling" do not end a sentence.
_SENTENCE_END = re.compile(r"(?<!\bSt\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMt\.)(?<!\bMrs\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence in ``text``."""
    spans, start = [], 0
    for gap in _SENTENCE_END.finditer(text):
        spans.append((start, gap.start()))
        start = gap.end()
    return spans + [(start, len(text))] if start < len(text) else spans


class RewriteError(Exception):
    """The model's answer could not be used (shape changed, old language, broken text)."""


Generate = Callable[[str], Awaitable[str]]


def _shape(itinerary: dict) -> list:
    """What must not change: the towns, their days and their stops in order."""
    return [
        (c.get("name"), c.get("days_suggested"), [s.get("name") for s in c.get("stops") or [] if isinstance(s, dict)])
        for c in itinerary.get("cities") or []
        if isinstance(c, dict)
    ]


@lru_cache(maxsize=64)
def _set_in(title: str) -> tuple[re.Pattern, re.Pattern]:
    story = rf"(?:{_STORY}|{re.escape(title)})" if title else _STORY
    is_ = r"(?:is|are|was|were|be|been)\s+(?:\w+ly\s+)?"
    # "the novel is set in", "the story of the two sisters is mostly set in"
    being = re.compile(rf"\b{story}\b(?:,?\s+(?:that|which))?(?:\s+(?:of|about|in|from)\s[^.!?;,]{{1,30}}?)?\s+{is_}set\s+{_WHERE}", re.IGNORECASE)
    other = re.compile(
        # "scenes set in", "the novel, set in"
        rf"\b(?!(?:films?|movies?|series)\s+set\b){story}\b(?:,\s+|\s+)(?:\w+ly\s+)?set\s+{_WHERE}"
        # "Set in Paris, the novel follows"
        rf"|(?:^|(?<=[.!?]\s))set\s+{_WHERE}(?=[^.!?]*\b{story}\b)"
        # "sets her novel in Naples"
        rf"|\bset(?:s|ting)?\s+(?:his|her|its|their|the|this|that|most of the|much of the)\s+(?:\w+\s+)?(?!scenes?\b){story}\s+(?:in|on|at)\s+{_NAME}",
        re.IGNORECASE,
    )
    return being, other


def _story_set_ins(text: str, title: str = "") -> Iterator[re.Match]:
    """Every place where ``text`` says "set in" for the place of a story."""
    being, other = _set_in(title.strip())
    for hit in being.finditer(text):
        before = text[: hit.start()]
        part = _PART_OF_IT.search(before)
        if part is None or (part.group("of").lower() == "of" and _SHARE.search(before[: part.start()])):
            yield hit
    yield from other.finditer(text)


def _story_set_in(text: str, title: str = "") -> Optional[re.Match]:
    return next(_story_set_ins(text, title), None)


def old_phrases(itinerary: dict, travel_note: str = "", title: str = "") -> list[str]:
    """The banned phrases the old text itself uses, so the prompt can name them.
    Told only the rules, the model copied "the real places that inspired…" and a
    town overview's "You will see…" from the old text three tries in a row (7 of
    24 Library journeys, 2026-12-11)."""
    titled = re.compile(rf"\b{re.escape(title.strip())}\b", re.IGNORECASE) if title.strip() else None
    found: list[str] = []
    for text in _texts(itinerary) + _texts(travel_note):
        plain = titled.sub(" ", text) if titled else text
        for pattern in (STOCK_WORDS, MIRROR, OLD_LANGUAGE, STOCK_OPENING):
            for hit in pattern.finditer(plain):
                phrase = hit.group(0).strip(" .!?:;").lower()
                if phrase and phrase not in found:
                    found.append(phrase)
        if (hit := _story_set_in(text, title)) and (phrase := hit.group(0).strip().lower()) not in found:
            found.append(phrase)
    return found


def build_prompt(
    itinerary: dict,
    title: str,
    creator: str,
    kind: str,
    travel_note: Optional[str] = "",
    version: str = JOURNEY_REWRITE_PROMPT_VERSION,
    near_me: bool = False,
) -> str:
    """``travel_note=None``: the journey has no travel note of its own (a fresh
    composition), so the prompt neither shows nor asks for one. The words come
    from the ``version`` file; this function only assembles them.

    ``near_me``: the stops are places near the reader that only resemble the work
    (ai-private#172). The other rules ask which scene belongs to a place, and an
    answer to that would be made up here."""
    text = rewrite_prompt_text(version)
    work = "film" if kind == "film" else "series" if kind == "series" else "book"
    by = text["creator_word"][work]
    skeleton = {
        **({} if travel_note is None else {"travel_note": travel_note or ""}),
        "headline": itinerary.get("headline") or "",
        "summary_text": itinerary.get("summary_text") or "",
        "cities": [
            {
                "name": c.get("name"),
                "days": c.get("days_suggested"),
                "overview": c.get("overview") or "",
                "stops": [
                    {
                        "name": s.get("name"),
                        "address": s.get("address"),
                        "reason": s.get("reason") or "",
                        "book_hook": s.get("book_hook") or "",
                        "notes": s.get("notes") or "",
                        "filming_scene": s.get("filming_scene"),
                        "screen_claim": s.get("screen_claim"),
                    }
                    for s in c.get("stops") or []
                    if isinstance(s, dict)
                ],
            }
            for c in itinerary.get("cities") or []
            if isinstance(c, dict)
        ],
    }
    avoid = old_phrases(itinerary, travel_note or "", title)
    return (
        text["intro"].format(work=work, title=title, by=by, creator=creator)
        + text["keep_before_fields"]
        + ("" if travel_note is None else text["travel_note_field"])
        + text["keep_after_fields"]
        + text["rules"].format(work=work)
        + (text["near_me"].format(work=work) if near_me else "")
        + (text["avoid"].format(phrases=", ".join(repr(p) for p in avoid)) if avoid else "")
        + text["clarity_block"]
        + text["return_shape"]
        + json.dumps(skeleton, ensure_ascii=False)
    )


def retry_prompt(prompt: str, last: Exception | str, version: str = JOURNEY_REWRITE_PROMPT_VERSION) -> str:
    """The prompt again, with why the last answer was refused."""
    return rewrite_prompt_text(version)["retry"].format(prompt=prompt, reason=str(last)[:200])


def merge(itinerary: dict, answer: dict) -> tuple[dict, str]:
    """The itinerary with the answer's texts in place; raises if the answer changed its shape."""
    cities = itinerary.get("cities") or []
    got = answer.get("cities") if isinstance(answer, dict) else None
    if not isinstance(got, list) or len(got) != len(cities):
        raise RewriteError("the answer has a different number of towns")
    out = copy.deepcopy(itinerary)
    for city, new_city in zip(out["cities"], got):
        stops = city.get("stops") or []
        new_stops = new_city.get("stops") if isinstance(new_city, dict) else None
        if not isinstance(new_stops, list) or len(new_stops) != len(stops):
            raise RewriteError(f"the answer has a different number of stops in {city.get('name')!r}")
        if isinstance(new_city.get("overview"), str) and new_city["overview"].strip():
            city["overview"] = new_city["overview"].strip()
        for stop, new_stop in zip(stops, new_stops):
            if not isinstance(new_stop, dict):
                raise RewriteError("a stop in the answer is not an object")
            reason = new_stop.get("reason")
            if isinstance(reason, str) and reason.strip():
                stop["reason"] = reason.strip()
            hook = new_stop.get("book_hook")
            if "book_hook" in stop or (isinstance(hook, str) and hook.strip()):
                stop["book_hook"] = hook.strip() if isinstance(hook, str) and hook.strip() else None
            # The tip is rewritten too (QA 155); an empty answer drops an old tip
            # rather than keep its budget line.
            if "notes" in stop or (isinstance(new_stop.get("notes"), str) and new_stop["notes"].strip()):
                tip = new_stop.get("notes")
                stop["notes"] = tip.strip() if isinstance(tip, str) and tip.strip() else None
    for key in ("headline", "summary_text"):
        if isinstance(answer.get(key), str) and answer[key].strip():
            out[key] = answer[key].strip()
    # Highlights picked by the old text no longer match the new one; code picks them again.
    for key in ("summary_highlights",):
        out.pop(key, None)
    for city in out.get("cities") or []:
        city.pop("overview_highlights", None)
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                stop.pop("highlights", None)
    if _shape(out) != _shape(itinerary):
        raise RewriteError("the answer changed a town, a stop or the days")
    travel_note = answer.get("travel_note") if isinstance(answer.get("travel_note"), str) else ""
    return out, travel_note.strip()


def _texts(value: Any, key: str = "") -> list[str]:
    """Every prose string in the journey, at any depth: tips, highlights and
    fields added later included (QA 155). Names and addresses are not prose."""
    if isinstance(value, str):
        return [value] if value and key not in _NOT_PROSE else []
    if isinstance(value, dict):
        return [t for k, v in value.items() for t in _texts(v, k)]
    if isinstance(value, list):
        return [t for v in value for t in _texts(v, key)]
    return []


def _paths(value: Any, path: tuple = ()) -> list[tuple[tuple, str]]:
    """Every prose string that the rewrite can change, with its place in the journey."""
    key = next((p for p in reversed(path) if isinstance(p, str)), "")
    if isinstance(value, str):
        return [(path, value)] if value and key not in _NOT_PROSE and key not in _KEPT_AS_IS else []
    if isinstance(value, dict):
        return [found for k, v in value.items() for found in _paths(v, (*path, k))]
    if isinstance(value, list):
        return [found for i, v in enumerate(value) for found in _paths(v, (*path, i))]
    return []


def _checked_texts(itinerary: dict) -> list[str]:
    """The texts that the rewrite can change, which are the ones that ``check`` reads."""
    return [text for _, text in _paths(itinerary)]


def _linked(stop: dict) -> bool:
    return isinstance(stop.get("grounding_source"), str) and stop["grounding_source"].strip().lower().startswith("http")


def _story_only(stop: dict) -> bool:
    """A film's "story happens here" stop with no filmed scene (ai-private#143)."""
    scene = stop.get("filming_scene")
    return stop.get("screen_claim") == "set_here" and not (isinstance(scene, str) and scene.strip())


def clear_vague_sources(itinerary: dict) -> None:
    """Drop a source line that cites nothing a reader can find (QA 168); a
    chapter reference or a link stays."""
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            source = stop.get("grounding_source") if isinstance(stop, dict) else None
            if isinstance(source, str) and not _linked(stop) and VAGUE_SOURCE.search(source):
                stop["grounding_source"] = None


@dataclass(frozen=True)
class Fault:
    """One broken rule: the text it is in, a position inside the sentence, and why."""

    path: tuple
    at: int
    message: str


def faults(itinerary: dict, travel_note: str = "", title: str = "") -> Iterator[Fault]:
    """Every rule that the journey's texts break."""
    titled = re.compile(rf"\b{re.escape(title.strip())}\b", re.IGNORECASE) if title.strip() else None
    note = ("travel_note",)
    for path, text in _paths(itinerary) + ([(note, travel_note)] if travel_note else []):
        # "The Enchanted April" is a title, not a cliché. Same length, so a position stays true.
        plain = titled.sub(lambda m: " " * len(m.group(0)), text) if titled else text
        for pattern in (STOCK_WORDS, MIRROR):
            for stock in pattern.finditer(plain):
                yield Fault(path, stock.start(),
                            f"stock wording: {stock.group(0)!r} in {text[:80]!r}; say what is there or what happens there")
        for old in OLD_LANGUAGE.finditer(text):
            yield Fault(path, old.start(), f"old language left: {old.group(0)!r}")
        for hit in _story_set_ins(text, title):
            yield Fault(path, hit.end() - 1,
                        f"old language left: {hit.group(0).strip()[:60]!r}; for where the story happens write "
                        "\"happens in\" or \"takes place in\"")
        for broken in _BROKEN.finditer(text):
            yield Fault(path, broken.start(), "broken characters in the text")
    cities = [(i, c) for i, c in enumerate(itinerary.get("cities") or []) if isinstance(c, dict)]
    stops = [(("cities", i, "stops", k), s) for i, c in cities for k, s in enumerate(c.get("stops") or []) if isinstance(s, dict)]
    framing = [("summary_text", ("summary_text",), itinerary.get("summary_text")),
               ("headline", ("headline",), itinerary.get("headline")), ("travel_note", note, travel_note)]
    framing += [(f"the overview of {c.get('name')}", ("cities", i, "overview"), c.get("overview")) for i, c in cities]
    hedged = any(
        ATTRIBUTED.search(stop.get("reason") or "") and re.search(r"\b(?:model|inspiration)\b", stop.get("reason") or "", re.I)
        for _, stop in stops
    )
    for where, path, text in framing if hedged else []:
        for start, end in sentence_spans(text or ""):
            claim = MODEL_CLAIM.search(text[start:end])
            if claim and not ATTRIBUTED.search(text[start:end]):
                yield Fault(path, start,
                            f"unsourced claim: {claim.group(0)!r} in {where} states a model as fact; "
                            "attribute it the way the stops do (\"readers often name…\")")
    opening = itinerary.get("summary_text") or ""
    for command in IMPERATIVE.finditer(opening):
        yield Fault(("summary_text",), command.start(1),
                    f"stock opening: summary_text tells the reader to {command.group(1)!r}; write statements about the story")
    for word in FRAME_WORD.finditer(opening):
        yield Fault(("summary_text",), word.start(),
                    f"stock opening: the word {word.group(0)!r} in summary_text; write it about the characters and places only")
    for where, path, text in framing:
        for hit in STOCK_OPENING.finditer(text or ""):
            # Named, so the retry can say which text to change: the model kept a
            # travel note's "This journey…" three times when told only the phrase.
            yield Fault(path, hit.end() - 1,
                        f"stock opening: {hit.group(0).strip(' .!?:;')!r} in {where}; "
                        "rewrite that sentence about the story and its places")
    for path, stop in stops:
        for field, text in stop.items() if _story_only(stop) else ():
            if field in _NOT_PROSE or field == "filming_scene" or not isinstance(text, str):
                continue
            for claim in FILMED_CLAIM.finditer(text):
                yield Fault((*path, field), claim.start(),
                            f"filming claim: {claim.group(0)!r} in the {field} of {stop.get('name')!r}, a place where "
                            "the story happens but nothing was filmed; say what happens there in the story, not how the "
                            "film used it")
    for path, stop in stops:
        for field in ("reason", "book_hook", "notes") if not _linked(stop) else ():
            for claim in PROOF_CLAIM.finditer(stop.get(field) or ""):
                yield Fault((*path, field), claim.start(),
                            f"unsourced claim: {claim.group(0)!r} in the {field} of {stop.get('name')!r} has no linked "
                            "source; say only what is known, without calling it documented or confirmed")


def check(itinerary: dict, travel_note: str, title: str = "") -> None:
    fault = next(faults(itinerary, travel_note, title), None)
    if fault:
        raise RewriteError(fault.message)


def text_problem(itinerary: dict, travel_note: str = "", title: str = "") -> Optional[str]:
    """The first rule a journey's text breaks, or None. Clears vague source
    lines first, as the rewrite does. Used on fresh compositions (QA 186)."""
    clear_vague_sources(itinerary)
    try:
        check(itinerary, travel_note, title)
    except RewriteError as exc:
        return str(exc)
    return None


def _json_of(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise RewriteError("the answer is not a JSON object")
    return data


async def rewrite_journey_text(
    itinerary: dict,
    *,
    title: str,
    creator: str,
    kind: str,
    generate: Generate,
    travel_note: Optional[str] = "",
    attempts: int = 3,
    version: str = JOURNEY_REWRITE_PROMPT_VERSION,
    near_me: bool = False,
) -> dict:
    """``{"itinerary", "travel_note"}`` with new text and the same stops.

    ``generate(prompt) -> str`` is the model call (``gemini_generate`` in
    production). An unusable answer is tried again, up to ``attempts`` calls in
    all, and each retry tells the model why the last answer was refused (a
    "You will see" opening came back three times out of nine without it); then
    RewriteError.

    ``travel_note=None`` is a journey with no travel note (a fresh composition,
    QA 186): none is asked for, and any the model writes anyway is dropped
    unchecked. On staging, three tries of a fresh Jamaica Inn composition were
    each refused for a "This journey…" travel note that nothing would show.
    """
    if not isinstance(itinerary, dict) or not itinerary.get("cities"):
        raise RewriteError("no journey to rewrite")
    prompt = build_prompt(itinerary, title, creator, kind, travel_note, version=version, near_me=near_me)
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            ask = prompt if last is None else retry_prompt(prompt, last, version)
            new, note = merge(itinerary, _json_of(await generate(ask)))
            if travel_note is None:
                note = ""
            strip_itinerary_markdown(new)
            note = re.sub(r"\*+|__", "", note)
            restore_itinerary_place_case(new, None)
            apply_reading_highlights(new, known_names(title, creator, []))
            clear_vague_sources(new)
            check(new, note, title)
            added = new_years(itinerary, travel_note or "", new, note)
            if added:
                raise RewriteError(f"new fact: the year {added[0]} is not in the old text; leave it out")
            logger.info("journey_text_rewritten", attempt=attempt + 1, prompt_version=version)
            return {"itinerary": new, "travel_note": note}
        except (RewriteError, json.JSONDecodeError, ValueError) as exc:
            last = exc
            logger.info("journey_text_rewrite_retry", attempt=attempt + 1, error=str(exc)[:200])
    raise RewriteError(str(last))


def gemini_generate(api_key: str, model: str) -> Generate:
    """The production model call: one Gemini request that answers JSON."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    async def generate(prompt: str) -> str:
        response = await client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4),
        )
        return response.text or ""

    return generate

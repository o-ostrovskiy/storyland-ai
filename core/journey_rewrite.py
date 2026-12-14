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
import json
import re
from typing import Any, Awaitable, Callable, Optional

from agents.prompts import JOURNEY_CLARITY_BLOCK
from common.logging import get_logger
from core.reading_highlights import (
    apply_reading_highlights,
    known_names,
    restore_itinerary_place_case,
    strip_itinerary_markdown,
)

logger = get_logger("storyland.core.journey_rewrite")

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
#: QA 167 (design review round 8): stock travel words and the AI fingerprints
#: from storyland_marketing's ANTI-AI-WRITING-GUIDE §1, §1b ("real" and its
#: family) and §1c (travel-copy clichés). "Towering peaks echo the isolation and
#: grandeur…" on Atlas Shrugged read as generated.
STOCK_WORDS = re.compile(
    r"\b(?:hidden gems?|off the beaten path|tucked away|treasure trove|nestled|bustling|sprawling|lush|serene|"
    r"picturesque|quaint|charming|breathtaking|stunning|unforgettable|magical(?! realism)|enchanting|iconic|"
    r"timeless|storied|boasts?|steeped in|rich (?:history|heritage)|must-(?:see|visit)|tapestry|testament to|"
    r"intricate|pivotal|curated|immersive|step into|transports? you|comes? alive|immerse yourself|"
    r"in the footsteps of|literary pilgrimage|(?:in|at) the heart of|delve|embark|vibrant|towering|rugged|grandeur|majestic|"
    r"awe-inspiring|evocative|atmospheric|eerie|sinister|haunting|brooding|ominous|real(?! estate)|actual(?:ly)?|genuine(?:ly)?|authentic(?:ally)?|truly)\b",
    re.IGNORECASE,
)
#: QA 167: "the rugged beauty of the region reflects the independence…": a
#: place said to stand for a theme instead of what happens there.
MIRROR = re.compile(
    r"\b(?:reflects?|reflecting|echo(?:es|ing)?|mirrors?|mirroring|evokes?|evoking|embod(?:y|ies|ying)|"
    r"captures? the (?:spirit|essence|mood|feeling)|speaks? to|(?<!\bto )represents?|representing|symboli[sz](?:es|e|ing)|"
    r"stands? for)\b",
    re.IGNORECASE,
)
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
#: start with a plain verb.
IMPERATIVE = re.compile(
    r"(?:^|[.!?]\s+)(follow|see|visit|walk|explore|discover|ride|take|stroll|head|tour|trace|step|stop)\b",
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
_BROKEN = re.compile(r"%[0-9a-fA-F]{2}|�|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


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
    return found


def build_prompt(
    itinerary: dict, title: str, creator: str, kind: str, travel_note: Optional[str] = ""
) -> str:
    """``travel_note=None``: the journey has no travel note of its own (a fresh
    composition), so the prompt neither shows nor asks for one."""
    work = "film" if kind == "film" else "series" if kind == "series" else "book"
    by = "directed by" if work == "film" else "created by" if work == "series" else "by"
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
    return (
        f'You rewrite the reader-facing text of a saved travel journey for the {work} "{title}" {by} {creator}.\n\n'
        "Keep every town, every stop, their order, their names and the days exactly as given: do not add, "
        "drop, rename or move anything. Rewrite only these texts: "
        + ("" if travel_note is None else "travel_note, ")
        + "headline, summary_text, each "
        "town's overview, and each stop's reason, book_hook and notes.\n"
        f"- Each stop's reason says, in one or two sentences, which scene, character or moment of the {work} "
        "belongs to this place, or for a real model what it stands for. Concrete names, not mood words.\n"
        "- book_hook is one short line that names that tie; leave it empty if the stop had none.\n"
        "- notes is one practical tip for the visit (opening hours, tickets, how to get there, what to look "
        "for); leave it empty if the stop had none. Never mention budget, price level or pace in it.\n"
        "- The headline starts with a plain verb (Follow, See, Walk, Visit) and is under 90 characters.\n"
        f"- summary_text is 2 or 3 sentences about the {work} itself, with its characters or its author as the "
        "subjects. Sentence 1 is the first move: who goes where, or what happens in the first place (\"Gregorius "
        "walks out of his Bern classroom…\"). Sentences 2 and 3 name the places that follow and what happens there "
        "(\"Nick then crosses the bay to…\"). summary_text never uses the words journey, trip, route, itinerary "
        "or tour. In the other texts, no sentence starts with \"This journey\" or \"The route\". Never write "
        "\"You will see\".\n"
        "- Never write \"This itinerary\", \"Tailored for\", \"your preference\", budget, pace or travel style, "
        "in any field. Say \"journey\", never \"trip\".\n"
        "- Plain, concrete words: say what is physically there or what happens in the story. Never use stock "
        "travel words (rugged, towering, grandeur, lush, bustling, stunning, iconic, charming, nestled, vibrant, "
        "hidden gem, rich history) or real, actual, genuine, authentic, truly. Never say a place reflects, echoes, "
        "mirrors, evokes, represents, symbolizes or embodies a theme; say which scene happens there.\n"
        "- Never call a tie \"documented\", \"confirmed\" or \"proven\" unless that stop's grounding_source is "
        "a link. Otherwise say only what is known, the way the old text says it (\"readers often name it as the "
        "model for…\").\n"
        "- Add no date, year or event the old text does not give.\n"
        "- summary_text is made of statements about the story, never commands to the reader (not \"Follow…\", "
        "\"See…\", \"Visit…\").\n"
        "- Keep every fact the old text states about a place; add no fact you are not sure of.\n"
        "- A stop whose screen_claim is \"set_here\" and whose filming_scene is empty is a place where the story "
        "happens, not where the film was shot: never say the film used, shot, filmed or showed it, even if the old "
        "text did. Say which scene of the story happens there.\n"
        + (
            "- The old text below uses these banned words; none of them may appear in your answer, in any "
            f"field: {', '.join(repr(p) for p in avoid)}.\n"
            if (avoid := old_phrases(itinerary, travel_note or "", title))
            else ""
        )
        + JOURNEY_CLARITY_BLOCK
        + "\n\nReturn only JSON with exactly the same structure and the same number of towns and stops:\n"
        + json.dumps(skeleton, ensure_ascii=False)
    )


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


def check(itinerary: dict, travel_note: str, title: str = "") -> None:
    titled = re.compile(rf"\b{re.escape(title.strip())}\b", re.IGNORECASE) if title.strip() else None
    for text in _texts(itinerary) + _texts(travel_note):
        plain = titled.sub(" ", text) if titled else text  # "The Enchanted April" is a title, not a cliché
        stock = STOCK_WORDS.search(plain) or MIRROR.search(plain)
        if stock:
            raise RewriteError(
                f"stock wording: {stock.group(0)!r} in {text[:80]!r}; say what is there or what happens there"
            )
        if OLD_LANGUAGE.search(text):
            raise RewriteError(f"old language left: {OLD_LANGUAGE.search(text).group(0)!r}")
        if _BROKEN.search(text):
            raise RewriteError("broken characters in the text")
    framing = [("summary_text", itinerary.get("summary_text")), ("headline", itinerary.get("headline")),
               ("travel_note", travel_note)]
    framing += [(f"the overview of {c.get('name')}", c.get("overview"))
                for c in itinerary.get("cities") or [] if isinstance(c, dict)]
    hedged = any(
        ATTRIBUTED.search(stop.get("reason") or "") and re.search(r"\b(?:model|inspiration)\b", stop.get("reason") or "", re.I)
        for city in itinerary.get("cities") or [] if isinstance(city, dict)
        for stop in city.get("stops") or [] if isinstance(stop, dict)
    )
    for where, text in framing if hedged else []:
        for sentence in re.split(r"(?<=[.!?])\s+", text or ""):
            claim = MODEL_CLAIM.search(sentence)
            if claim and not ATTRIBUTED.search(sentence):
                raise RewriteError(
                    f"unsourced claim: {claim.group(0)!r} in {where} states a model as fact; "
                    "attribute it the way the stops do (\"readers often name…\")"
                )
    command = IMPERATIVE.search(itinerary.get("summary_text") or "")
    if command:
        raise RewriteError(
            f"stock opening: summary_text tells the reader to {command.group(1)!r}; write statements about the story"
        )
    word = FRAME_WORD.search(opening := itinerary.get("summary_text") or "")
    if word:
        raise RewriteError(
            f"stock opening: the word {word.group(0)!r} in summary_text; write it about the characters and places only"
        )
    for where, text in framing:
        hit = STOCK_OPENING.search(text or "")
        if hit:
            # Named, so the retry can say which text to change: the model kept a
            # travel note's "This journey…" three times when told only the phrase.
            raise RewriteError(
                f"stock opening: {hit.group(0).strip(' .!?:;')!r} in {where}; "
                "rewrite that sentence about the story and its places"
            )
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if not isinstance(stop, dict) or not _story_only(stop):
                continue
            for field, text in stop.items():
                if field in _NOT_PROSE or field == "filming_scene" or not isinstance(text, str):
                    continue
                claim = FILMED_CLAIM.search(text)
                if claim:
                    raise RewriteError(
                        f"filming claim: {claim.group(0)!r} in the {field} of {stop.get('name')!r}, a place where "
                        "the story happens but nothing was filmed; say what happens there in the story, not how the "
                        "film used it"
                    )
    for city in itinerary.get("cities") or []:
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if not isinstance(stop, dict) or _linked(stop):
                continue
            for field in ("reason", "book_hook", "notes"):
                claim = PROOF_CLAIM.search(stop.get(field) or "")
                if claim:
                    raise RewriteError(
                        f"unsourced claim: {claim.group(0)!r} in the {field} of {stop.get('name')!r} has no linked "
                        "source; say only what is known, without calling it documented or confirmed"
                    )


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
    prompt = build_prompt(itinerary, title, creator, kind, travel_note)
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            ask = prompt if last is None else (
                f"{prompt}\n\nYour previous answer was refused: {str(last)[:200]}. Write it again without that."
            )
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
            logger.info("journey_text_rewritten", attempt=attempt + 1)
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

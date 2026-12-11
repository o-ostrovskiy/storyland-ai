"""Rewrite a saved journey's text and keep its stops (services#378, 2026-12-10).

Olga: «Мы все пересчитываем… И текст тоже переписываем.» Every Library journey
goes to prod with current text. For some journeys the old stops are better
than a fresh composition (Harry Potter's Glenfinnan Viaduct, The Raven's
Richmond and Charlottesville), so this rewrites only the words a reader reads:
the headline, the opening, each town's overview, each stop's reason and hook,
and the travel note. Towns, stops, order, days, addresses, labels and screen
claims are kept exactly; code checks that, and refuses an answer that changed
them or still writes the old language ("This itinerary", "Tailored for",
"your preference", a budget line).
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
    r"\brelaxed pace\b|\bfast-paced\b|\bbudget-conscious\b",
    re.IGNORECASE,
)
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


def build_prompt(itinerary: dict, title: str, creator: str, kind: str, travel_note: str = "") -> str:
    work = "film" if kind == "film" else "series" if kind == "series" else "book"
    by = "directed by" if work == "film" else "created by" if work == "series" else "by"
    skeleton = {
        "travel_note": travel_note or "",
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
        "drop, rename or move anything. Rewrite only these texts: travel_note, headline, summary_text, each "
        "town's overview, and each stop's reason and book_hook.\n"
        f"- Each stop's reason says, in one or two sentences, which scene, character or moment of the {work} "
        "belongs to this place, or for a real model what it stands for. Concrete names, not mood words.\n"
        "- book_hook is one short line that names that tie; leave it empty if the stop had none.\n"
        "- The headline starts with a plain verb (Follow, See, Walk, Visit) and is under 90 characters.\n"
        "- summary_text is 2 or 3 sentences that name the work's places and moments.\n"
        "- Never write \"This itinerary\", \"Tailored for\", \"your preference\", budget, pace or travel style.\n"
        "- Keep every fact the old text states about a place; add no fact you are not sure of.\n"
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


def _texts(itinerary: dict, travel_note: str) -> list[str]:
    texts = [travel_note, itinerary.get("headline") or "", itinerary.get("summary_text") or ""]
    for city in itinerary.get("cities") or []:
        texts.append(city.get("overview") or "")
        for stop in city.get("stops") or []:
            if isinstance(stop, dict):
                texts += [stop.get("reason") or "", stop.get("book_hook") or ""]
    return [t for t in texts if t]


def check(itinerary: dict, travel_note: str) -> None:
    for text in _texts(itinerary, travel_note):
        if OLD_LANGUAGE.search(text):
            raise RewriteError(f"old language left: {OLD_LANGUAGE.search(text).group(0)!r}")
        if _BROKEN.search(text):
            raise RewriteError("broken characters in the text")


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
    travel_note: str = "",
    attempts: int = 2,
) -> dict:
    """``{"itinerary", "travel_note"}`` with new text and the same stops.

    ``generate(prompt) -> str`` is the model call (``gemini_generate`` in
    production). An unusable answer is tried again once; then RewriteError.
    """
    if not isinstance(itinerary, dict) or not itinerary.get("cities"):
        raise RewriteError("no journey to rewrite")
    prompt = build_prompt(itinerary, title, creator, kind, travel_note)
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            new, note = merge(itinerary, _json_of(await generate(prompt)))
            strip_itinerary_markdown(new)
            note = re.sub(r"\*+|__", "", note)
            restore_itinerary_place_case(new, None)
            apply_reading_highlights(new, known_names(title, creator, []))
            check(new, note)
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

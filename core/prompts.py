"""
Prompt builders for workflow phases.

Extracted from api/streaming.py to eliminate duplication across
delivery mechanisms (API, CLI, Streamlit).

The words are the prompt version's ``messages`` (agents/prompts/vN.json, from
v15; see ``agents.prompts.prompt_text``), so a change to a user message is a
prompt-version change. Only the assembly (which parts, in which order, with
which values) lives here. Every builder takes ``version`` (default: the current
one), so an eval run with ``--prompt-version`` sends that version's messages,
not the current version's (Codex on ai#373).
"""

import json
from typing import List

from agents.prompts import CURRENT_PROMPT_VERSION
from agents.prompts import prompt_message as _message
from common.place_text import place_for_prompt

#: What the expansion researcher is told when the journey has no places yet.
NO_EXISTING_PLACES = _message("expansion_no_existing_places")


def build_discovery_prompt(
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
    *,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """Build the user prompt for the discovery phase (phase 2).

    When ``vibe`` is provided it is appended as an explicit atmosphere
    preference that re-weights *already-valid* candidates toward that mood and
    asks the connection note to name it. It deliberately does NOT relax the
    grounding requirement: places must still be genuinely connected to the book,
    so the vibe can only tilt selection among honest candidates, never invent a
    link. When ``vibe`` is None the returned prompt is byte-identical to before.

    When ``taste_context`` (an optional, already-bounded
    ``{"titles": [...], "moods": [...]}`` block derived from a reader's
    imported reading history) is provided, it is appended as a second,
    independent bias clause that prefers grounded places whose atmosphere
    resonates with that demonstrated taste and lets the connection note
    name the resonance. Like ``vibe`` it NEVER relaxes grounding. ``vibe``
    and ``taste_context`` compose independently; absent/empty
    ``taste_context`` leaves the prompt byte-identical to a no-taste
    request.
    """
    prompt = _message("discovery", version).format(book_title=book_title, author=author)
    if vibe:
        prompt += _message("discovery_vibe", version).format(vibe=vibe)
    if taste_context:
        titles = [t for t in (taste_context.get("titles") or []) if t]
        moods = [m for m in (taste_context.get("moods") or []) if m]
        descriptors = []
        if titles:
            descriptors.append(_message("discovery_taste_books", version).format(titles=", ".join(titles)))
        if moods:
            descriptors.append(_message("discovery_taste_moods", version).format(moods=", ".join(moods)))
        if descriptors:
            prompt += _message("discovery_taste", version).format(taste_desc="; ".join(descriptors))
    return prompt


def _as_json(value: object) -> str:
    """JSON with every letter as it is written (ai-private#184).

    With the default escapes the model read "Bjerkeb\\u00e6k", copied the escape
    wrongly, and the journey said "Bjerkebk". A lone surrogate, which UTF-8 cannot
    carry, becomes "?" here so that it cannot stop the request.
    """
    return json.dumps(value, ensure_ascii=False).encode("utf-8", "replace").decode("utf-8")


def build_composition_prompt(
    book_title: str,
    author: str,
    selected_regions: List[dict],
    book_context: dict | None = None,
    city_discovery: object | None = None,
    landmark_discovery: object | None = None,
    author_sites: object | None = None,
    preferences: dict | None = None,
    *,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """Build the user prompt for the composition phase (phase 3).

    Under the ADK 2 graph runtime an invocation's conversation is scoped to
    its trigger chain — the composer (a separate invocation from discovery)
    sees NOTHING of the discovery conversation. On the 1.x template runtime
    it implicitly saw all of it. The grounded research the composer needs is
    therefore passed EXPLICITLY here, read from session state (where the
    discovery formatters put it via output_key): book context for
    theme/setting fit, and the three discovery payloads so stops come from
    researched places instead of the model's unaided world knowledge.
    Explicit-and-bounded beats the old implicit-and-unbounded history: the
    composer gets exactly the validated payloads, not every intermediate
    researcher turn.
    """
    sections = [
        _message("composition_header", version).format(book_title=book_title, author=author),
        _message("composition_regions", version).format(regions_json=_as_json(selected_regions)),
    ]
    if book_context:
        sections.append(
            _message("composition_book_context", version).format(book_context_json=_as_json(book_context))
        )
    grounded = {
        "cities": city_discovery,
        "landmarks": landmark_discovery,
        "author_sites": author_sites,
    }
    grounded = {k: v for k, v in grounded.items() if v}
    # Parked (Olga, 2026-12-08): `preferences` (budget, pace, mood, travel
    # style) is accepted but NOT put in the prompt. The model echoed it back
    # as stock lines ("moderate pace", "moderate budget"), and the site does
    # not let readers set it. Bring it back here when that changes.
    del preferences
    if grounded:
        sections.append(_message("composition_grounded", version).format(grounded_json=_as_json(grounded)))
    sections.append(_message("composition_footer", version))
    return "\n".join(sections)


def build_local_atmosphere_prompt(
    book_title: str,
    author: str,
    location_label: str,
    radius_km: int,
    preferences: dict | None = None,
    *,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """Build the user prompt for the local-atmosphere flow.

    The detailed instructions live on the agent (see
    ``local_atmosphere_researcher`` / ``local_atmosphere_formatter`` in
    ``agents/prompts/v2.json``); this prompt just frames the task. Up to v18
    it also pinned the user's location into the conversation history; from
    v19 the location is only in the two agents' instructions, quoted as data
    (ai-private#174), and the v19 message has no ``{location_label}``.

    ``preferences`` is parked (Olga, 2026-12-08): accepted, never put in the
    prompt. See ``build_composition_prompt``.
    """
    del preferences
    return _message("local_atmosphere", version).format(
        book_title=book_title, author=author, location_label=location_label, radius_km=radius_km
    )


def build_expansion_prompt(
    book_title: str,
    author: str,
    parent_city: str,
    action_prompt: str,
    *,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """The user message of the expansion flow (a suggestion chip's action)."""
    return _message("expansion", version).format(
        book_title=book_title, author=author, parent_city=parent_city, action_prompt=action_prompt
    )


def build_book_recommendation_prompt(
    book_title: str,
    author: str,
    destinations: str,
    *,
    version: str = CURRENT_PROMPT_VERSION,
) -> str:
    """The user message of the "find books like this" flow."""
    return _message("book_recommendation", version).format(
        book_title=book_title, author=author, destinations=destinations
    )


def build_place_to_book_prompt(place: str, *, version: str = CURRENT_PROMPT_VERSION) -> str:
    """The user message of the place→book flow."""
    return _message("place_to_book", version).format(place=place_for_prompt(place))

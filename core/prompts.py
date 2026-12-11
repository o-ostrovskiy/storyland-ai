"""
Prompt builders for workflow phases.

Extracted from api/streaming.py to eliminate duplication across
delivery mechanisms (API, CLI, Streamlit).
"""

import json
from typing import List


def build_discovery_prompt(
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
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
    prompt = (
        f'Discover travel locations for "{book_title}" by {author}.\n\n'
        f"Find cities, landmarks, and author-related sites, "
        f"then group them into practical travel regions."
    )
    if vibe:
        prompt += (
            f"\n\nThe reader has chosen a \"{vibe}\" mood. Among places that are "
            f"genuinely and verifiably connected to the book, prefer those whose "
            f"atmosphere best fits a {vibe} feeling, and name that {vibe} "
            f"atmosphere in each place's connection note. Do NOT include or "
            f"invent any place that is not truly tied to the book just to match "
            f"the mood — factual grounding always wins over vibe."
        )
    if taste_context:
        titles = [t for t in (taste_context.get("titles") or []) if t]
        moods = [m for m in (taste_context.get("moods") or []) if m]
        descriptors = []
        if titles:
            descriptors.append("books such as " + ", ".join(titles))
        if moods:
            descriptors.append("moods like " + ", ".join(moods))
        if descriptors:
            taste_desc = "; ".join(descriptors)
            prompt += (
                f"\n\nThe reader's own reading history leans toward {taste_desc}. "
                f"Among places that are genuinely and verifiably connected to the "
                f"book, prefer those whose atmosphere resonates with that taste, and "
                f"you may name that resonance in the place's connection note. Do NOT "
                f"include or invent any place that is not truly tied to the book just "
                f"to match the reader's taste — factual grounding always wins over "
                f"taste."
            )
    return prompt


def build_composition_prompt(
    book_title: str,
    author: str,
    selected_regions: List[dict],
    book_context: dict | None = None,
    city_discovery: object | None = None,
    landmark_discovery: object | None = None,
    author_sites: object | None = None,
    preferences: dict | None = None,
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
        f'Create a travel itinerary for "{book_title}" by {author}.\n',
        (
            "Use ONLY the cities from the selected region(s): "
            f"{json.dumps(selected_regions)}\n"
        ),
    ]
    if book_context:
        sections.append(
            "Book context (setting, time period, themes) from research:\n"
            f"{json.dumps(book_context)}\n"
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
        sections.append(
            "Researched places from web search — prefer these real places "
            "(within the selected regions) when composing stops, and label "
            "match_type/grounding_source from this evidence. A "
            "grounding_source names where the fact comes from, in words a "
            "reader can check: a chapter or passage, the author's letters or "
            "notebooks, a museum's or a tour's own site, a named article. "
            "Never write \"discovery research\", \"the research\" or "
            "\"research notes\" (readers never see our research), and do not "
            "repeat the stop's reason in it. A visitor centre, museum or tour "
            "about the author is \"historical\", never \"literal\":"
            " the book does not name it. "
            "A stop is a specific place a visitor can go to inside its town "
            "(a house, a square, a harbour, a church, a museum), never the town "
            "itself: when the book's place is a whole town, pick the spot "
            "there that its scene names.\n"
            f"{json.dumps(grounded)}\n"
        )
    sections.append(
        "Create an itinerary for the selected region(s).\n"
        "Include ALL cities from the selected regions in your itinerary. A "
        "suburb, district or neighbourhood of a bigger city in the list (Manly, "
        "Bronte and Parramatta are parts of Sydney; Montmartre is part of Paris) "
        "is not a city of its own: put its stops under that bigger city and give "
        "the city enough days for all of them, with several stops a day. A town "
        "that is its own place (Fowey, not a part of any bigger city) stays a city."
    )
    return "\n".join(sections)


def build_local_atmosphere_prompt(
    book_title: str,
    author: str,
    location_label: str,
    radius_km: int,
    preferences: dict | None = None,
) -> str:
    """Build the user prompt for the local-atmosphere flow.

    The detailed instructions live on the agent (see
    ``local_atmosphere_researcher`` / ``local_atmosphere_formatter`` in
    ``agents/prompts/v2.json``); this prompt just frames the task and pins
    the user's location and radius into the conversation history.

    ``preferences`` is parked (Olga, 2026-12-08): accepted, never put in the
    prompt. See ``build_composition_prompt``.
    """
    del preferences
    return (
        f'The reader cannot travel to the actual setting of "{book_title}" by '
        f'{author}. Build an atmospheric local outing instead.\n\n'
        f"User location: {location_label}\n"
        f"Search radius: ~{radius_km} km from that location (≈ 1 hour drive).\n\n"
        f"Find real places near the user whose mood, era, and sensory feel "
        f"evoke the book. Group them into 1-3 nearby towns and return a "
        f"TripItinerary."
    )

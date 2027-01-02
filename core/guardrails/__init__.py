"""Output-tone / safety guardrails for reader-facing explanation text.

Exposes the tone guardrail for recommendation explanations: the
system-instruction clause that keeps every "why it fits" explanation on the
fit between book and place, and the deterministic output checker (no model
call) that strips any judgement of the reader that slips through.
"""

from .tone_guardrail import (
    READER_TONE_GUARDRAIL,
    flag_reader_directed,
    sanitize_explanation,
    sanitize_itinerary_explanations,
    sanitize_expansion_explanations,
    sanitize_book_recommendations,
)

__all__ = [
    "READER_TONE_GUARDRAIL",
    "flag_reader_directed",
    "sanitize_explanation",
    "sanitize_itinerary_explanations",
    "sanitize_expansion_explanations",
    "sanitize_book_recommendations",
]

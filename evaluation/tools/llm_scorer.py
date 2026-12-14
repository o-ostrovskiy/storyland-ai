"""
LLM-as-judge scorer for itinerary evaluation.

This module provides automated scoring of travel itineraries with structured
output, across 6 quality dimensions aligned with the scoring functions defined
in langfuse_eval.py. The judge model is ``_DEFAULT_JUDGE_MODEL`` below — read
its comment before changing it; the choice is load-bearing, not incidental.

Issue: #96 - Add LLM-as-judge scoring to evaluation pipeline
"""

import json
from datetime import datetime
from typing import Dict, Any, Optional

from langfuse import get_client, observe
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from common.logging import get_logger
from evaluation.tools.judge_prompts import (
    COVERAGE_JUDGE_VERSION,
    ITINERARY_JUDGE_VERSION,
    load_judge,
)

logger = get_logger("storyland.llm_scorer")

# The judge model. Three constraints, learned the hard way (MYS-825).
#
# 1. AVAILABILITY. This was `gemini-2.5-flash-lite` until 2026-08-09, when the
#    API began answering it — and the whole 2.5 line on this key — with 404
#    "no longer available to new users". The failure was per-case and caught,
#    so `make eval-run` still exited 0 and printed "All evaluations completed
#    successfully" while every case recorded `scores: None`. A dead judge that
#    reports success is worse than no judge at all.
# 2. INDEPENDENCE. The agents under test run `gemini-3.1-flash-lite`
#    (common/config.py). Scoring their output with the same model has the
#    family grade its own work — backwards for the book_relevance /
#    geographical_accuracy fabrication watch. Keep judge and generator apart.
# 3. PINNED, NOT ALIASED. `gemini-flash-latest` / `gemini-pro-latest` resolve
#    to whatever is current, so the instrument would drift under the
#    measurements without anything in the diff — the same silent-change class
#    as (1). A pinned id fails loudly when it is retired, which is what we
#    want. Re-pin here when it 404s; that is the only place to change it.
_DEFAULT_JUDGE_MODEL = "gemini-3.1-pro-preview"


# The judge's words are versioned files (evaluation/judges/, 2026-12-13); the
# runners stamp ITINERARY_JUDGE_VERSION / COVERAGE_JUDGE_VERSION into their
# results. SCORING_CRITERIA keeps its name for the callers that read it
# (judge_calibration.py, langfuse_eval.py).
_ITINERARY_JUDGE = load_judge(ITINERARY_JUDGE_VERSION)
_COVERAGE_JUDGE = load_judge(COVERAGE_JUDGE_VERSION)
SCORING_CRITERIA: Dict[str, str] = _ITINERARY_JUDGE["criteria"]


def json_instruction(score_preferences: bool) -> str:
    """The answer-format line appended to the itinerary judge prompt."""
    key = "json_with_preferences" if score_preferences else "json_without_preferences"
    return _ITINERARY_JUDGE[key]


class ItineraryScores(BaseModel):
    """Structured output model for LLM-as-judge scoring."""

    book_relevance: int = Field(..., ge=1, le=5, description="Connection to book's settings, themes, or author")
    # Optional: not scored when the case supplies no preferences (prod-shape
    # cases post-MYS-392) — a judge grading adherence to nothing is noise.
    preference_adherence: Optional[int] = Field(None, ge=1, le=5, description="Respect for user preferences")
    completeness: int = Field(..., ge=1, le=5, description="Comprehensive details included")
    actionability: int = Field(..., ge=1, le=5, description="Practical and actionable information")
    geographical_accuracy: int = Field(..., ge=1, le=5, description="Accuracy of locations")
    engagement: int = Field(..., ge=1, le=5, description="Engaging descriptions that evoke book's spirit")

    def average_score(self) -> float:
        """Average across the dimensions that were actually scored.

        preference_adherence is None for no-preference (prod-shape) cases and
        is excluded — a 5-dimension average — so the two shapes are each
        internally consistent and are compared per-shape, never blended
        silently (see run_scheduled_eval's by_shape summary).
        """
        dims = [
            self.book_relevance,
            self.preference_adherence,
            self.completeness,
            self.actionability,
            self.geographical_accuracy,
            self.engagement,
        ]
        present = [d for d in dims if d is not None]
        return sum(present) / len(present)


def _build_scoring_prompt(
    book_title: str,
    author: str,
    input_text: str,
    itinerary: Dict[str, Any],
    preferences: Optional[Dict[str, Any]] = None,
    quality_criteria: Optional[Dict[str, str]] = None,
    expected_output: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build the scoring prompt for LLM-as-judge evaluation.

    Args:
        book_title: Title of the book
        author: Author of the book
        input_text: Original user input/prompt
        itinerary: Generated itinerary data
        preferences: User preferences (optional)

    Returns:
        Formatted prompt string with all scoring criteria
    """
    judge = _ITINERARY_JUDGE
    if preferences:
        preferences_json = json.dumps(preferences, indent=2)
    else:
        preferences_json = judge["no_preferences"]

    itinerary_json = json.dumps(itinerary, indent=2)

    if expected_output:
        # Calibration finding (MYS-586): "use as benchmark" turned the judge
        # into a reference-similarity metric on books_v1 (divergence ~1.2 vs
        # a second model's read; ~0.2 on reference-free storyland_eval).
        reference_section = judge["reference_section"].format(
            expected_json=json.dumps(expected_output, indent=2)
        )
    else:
        reference_section = ""

    def _criterion_block(key: str, number: int, label: str) -> str:
        # Calibration ablation (MYS-586): injecting per-book requirements here
        # is the DOMINANT similarity mechanism — the judge grades compliance
        # with expected specifics, not quality (books_v1 divergence −0.95 with
        # them, +0.07 without, vs a second model's read). The itinerary runner
        # therefore no longer passes quality_criteria to the quality judge;
        # compliance is scored separately (score_criteria_coverage). The
        # injection remains for callers that WANT a compliance-inflected judge
        # (local-atmosphere asserts radius adherence through it, by design).
        block = judge["criterion_block"].format(number=number, label=label, criterion=SCORING_CRITERIA[key])
        if quality_criteria and quality_criteria.get(key):
            block += judge["book_specific_requirement"].format(requirement=quality_criteria[key])
        return block

    criteria = "\n\n".join(
        _criterion_block(key, number, label)
        for number, (key, label) in enumerate(judge["dimensions"], start=1)
    )
    prompt = judge["prompt"].format(
        book_title=book_title,
        author=author,
        criteria=criteria,
        input_text=input_text,
        preferences_json=preferences_json,
        reference_section=reference_section,
        itinerary_json=itinerary_json,
    )

    return prompt


@observe(name="llm_score_itinerary", as_type="generation")
async def score_itinerary(
    api_key: str,
    book_title: str,
    author: str,
    input_text: str,
    itinerary: Dict[str, Any],
    preferences: Optional[Dict[str, Any]] = None,
    quality_criteria: Optional[Dict[str, str]] = None,
    expected_output: Optional[Dict[str, Any]] = None,
    model_name: str = _DEFAULT_JUDGE_MODEL,
) -> ItineraryScores:
    """Score an itinerary using LLM-as-judge with structured output (6 dimensions, 1-5 scale)."""
    logger.info(
        "llm_scoring_start",
        book_title=book_title,
        author=author,
        model=model_name,
    )

    prompt = _build_scoring_prompt(
        book_title=book_title,
        author=author,
        input_text=input_text,
        itinerary=itinerary,
        preferences=preferences,
        quality_criteria=quality_criteria,
        expected_output=expected_output,
    )

    logger.debug(
        "llm_scoring_prompt_built",
        prompt_length=len(prompt),
        has_preferences=preferences is not None,
        has_quality_criteria=quality_criteria is not None,
        quality_criteria_keys=list(quality_criteria.keys()) if quality_criteria else [],
        has_expected_output=expected_output is not None,
    )

    if quality_criteria:
        missing_keys = sorted(set(SCORING_CRITERIA.keys()) - set(quality_criteria.keys()))
        if missing_keys:
            logger.warning(
                "quality_criteria_partial",
                book_title=book_title,
                missing_keys=missing_keys,
                message="These dimensions will use generic scoring criteria",
            )

    get_client().update_current_generation(
        model=model_name,
        input={"book_title": book_title, "author": author, "has_preferences": preferences is not None},
        metadata={
            "scoring_method": "llm_judge",
            "dimensions": list(SCORING_CRITERIA.keys()),
            "judge_prompt_version": ITINERARY_JUDGE_VERSION,
        },
    )

    try:
        client = genai.Client(api_key=api_key)

        # Prompt-based JSON request instead of response_schema, for broader
        # model compatibility.
        score_preferences = bool(preferences)
        json_instruction_text = json_instruction(score_preferences)

        response = client.models.generate_content(
            model=model_name,
            contents=prompt + json_instruction_text,
            config=types.GenerateContentConfig(
                temperature=0.0,  # Deterministic scoring
            ),
        )

        # Strip potential markdown code fences before parsing
        response_text = response.text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()

        scores = ItineraryScores.model_validate_json(response_text)
        if not score_preferences and scores.preference_adherence is not None:
            # Judge scored a dimension it was told to skip — force honesty.
            scores = scores.model_copy(update={"preference_adherence": None})
        if score_preferences and scores.preference_adherence is None:
            # The inverse gap (Codex P2 on PR #228): the field is Optional for
            # the no-preference shape, so a judge that OMITS it on a
            # preference-carrying case would silently produce a 5-dimension
            # average — the API-contract shape passing without adherence ever
            # being measured. A missing demanded dimension is a scoring
            # FAILURE, not a thinner success: raise into the existing
            # scoring-failed path so the case shows up unscored and visible.
            raise ValueError(
                "judge omitted preference_adherence on a preference-carrying case"
            )

        usage = response.usage_metadata
        get_client().update_current_generation(
            output=scores.model_dump(),
            usage_details={
                "input": usage.prompt_token_count or 0,
                "output": usage.candidates_token_count or 0,
                "total": usage.total_token_count or 0,
            } if usage else None,
            level="DEFAULT",
            status_message="Scoring completed successfully",
        )

        logger.info(
            "llm_scoring_complete",
            book_relevance=scores.book_relevance,
            preference_adherence=scores.preference_adherence,
            completeness=scores.completeness,
            actionability=scores.actionability,
            geographical_accuracy=scores.geographical_accuracy,
            engagement=scores.engagement,
            average_score=round(scores.average_score(), 2),
        )

        return scores

    except Exception as e:
        get_client().update_current_generation(
            level="ERROR",
            status_message=f"Scoring failed: {str(e)}",
        )
        logger.error(
            "llm_scoring_failed",
            error=str(e),
            error_type=type(e).__name__,
            book_title=book_title,
        )
        raise


class CriteriaCoverage(BaseModel):
    """Structured output for the book-specific criteria-coverage score."""

    criteria_coverage: int = Field(
        ..., ge=1, le=5,
        description="How fully the itinerary satisfies the book-specific criteria",
    )


COVERAGE_RUBRIC = _COVERAGE_JUDGE["rubric"]


def _build_coverage_prompt(
    book_title: str,
    author: str,
    quality_criteria: Dict[str, str],
    itinerary: Dict[str, Any],
) -> str:
    """Build the compliance prompt: coverage of the dataset's book-specific
    criteria, deliberately separated from the quality judge (MYS-586: one
    number carrying quality AND compliance meant a reader couldn't tell which
    half moved)."""
    judge = _COVERAGE_JUDGE
    criteria_lines = "\n".join(
        judge["criterion_line"].format(key=key, text=text) for key, text in quality_criteria.items()
    )
    return judge["prompt"].format(
        book_title=book_title,
        author=author,
        criteria_lines=criteria_lines,
        rubric=judge["rubric"],
        itinerary_json=json.dumps(itinerary, indent=2),
    )


@observe(name="llm_score_criteria_coverage", as_type="generation")
async def score_criteria_coverage(
    api_key: str,
    book_title: str,
    author: str,
    quality_criteria: Dict[str, str],
    itinerary: Dict[str, Any],
    model_name: str = _DEFAULT_JUDGE_MODEL,
) -> int:
    """Score coverage of book-specific criteria (1-5), separate from quality.

    Raises on any failure — the caller records a visible null rather than a
    silent absence (same discipline as a judge omitting a demanded dimension).
    """
    prompt = _build_coverage_prompt(book_title, author, quality_criteria, itinerary)

    get_client().update_current_generation(
        model=model_name,
        input={"book_title": book_title, "criteria_keys": list(quality_criteria.keys())},
        metadata={"scoring_method": "llm_criteria_coverage", "judge_prompt_version": COVERAGE_JUDGE_VERSION},
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )

        response_text = response.text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()

        coverage = CriteriaCoverage.model_validate_json(response_text)

        usage = response.usage_metadata
        get_client().update_current_generation(
            output={"criteria_coverage": coverage.criteria_coverage},
            usage_details={
                "input": usage.prompt_token_count or 0,
                "output": usage.candidates_token_count or 0,
                "total": usage.total_token_count or 0,
            } if usage else None,
            level="DEFAULT",
            status_message="Coverage scoring completed",
        )
        logger.info(
            "criteria_coverage_complete",
            book_title=book_title,
            criteria_coverage=coverage.criteria_coverage,
        )
        return coverage.criteria_coverage

    except Exception as e:
        get_client().update_current_generation(
            level="ERROR",
            status_message=f"Coverage scoring failed: {str(e)}",
        )
        logger.error(
            "criteria_coverage_failed",
            error=str(e),
            error_type=type(e).__name__,
            book_title=book_title,
        )
        raise

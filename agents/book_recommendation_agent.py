"""
Book recommendation agent.

Two-stage pipeline that recommends 5 books based on the current book,
destination cities, and themes. Mirrors the expansion_agent pattern:
researcher uses google_search, formatter emits structured output only.

ADK forbids combining `tools` with `output_schema` on a single LlmAgent —
the model can either reply with structured output OR call tools, not both.
The split below lets us keep both: researcher does the searches, formatter
shapes the results into BookRecommendationsResult.
"""

import re
from typing import Optional

from google.adk.agents import LlmAgent

from models.book import BookRecommendationsResult
from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, load_prompts
from common.logging import get_logger

logger = get_logger("storyland.agents.book_recommendation")


def create_book_recommendation_agents(
    model,
    google_search_tool,
    book_title: str,
    author: str,
    destinations: str,
    themes: str,
    prompts: AgentPrompts | None = None,
):
    """Create the book recommendation pipeline.

    Researcher uses google_search to find candidate books matching destination,
    themes, and author bases; formatter shapes the result into a
    BookRecommendationsResult with exactly 5 BookRecommendation entries.

    Args:
        model: The LLM model to use.
        google_search_tool: The Google Search tool.
        book_title: Exact book title.
        author: Exact author name.
        destinations: Comma-separated city names from the user's itinerary.
        themes: Comma-separated themes/mood descriptors from the book context.
        prompts: Optional AgentPrompts instance. Loads default version if not provided.

    Returns:
        (researcher, formatter) LlmAgent pair that researches and formats book recommendations.
    """
    if prompts is None:
        prompts = load_prompts()

    researcher_instruction = prompts.book_recommendation_researcher.format(
        book_title=book_title,
        author=author,
        destinations=destinations,
        themes=themes,
    )
    formatter_instruction = prompts.book_recommendation_formatter.format(
        book_title=book_title,
        author=author,
        destinations=destinations,
        themes=themes,
    )

    researcher = LlmAgent(
        name="book_recommendation_researcher",
        model=model,
        tools=[google_search_tool],
        instruction=researcher_instruction,
    )

    formatter = LlmAgent(
        name="book_recommendation_formatter",
        model=model,
        output_schema=BookRecommendationsResult,
        output_key="last_book_recommendations",
        instruction=formatter_instruction,
    )

    return researcher, without_tools(formatter, prompts.version)


# ── Output cleanup (storyland-ai-private#130) ───────────────────────────────
# The v13 formatter is told these rules; this is the code backstop for a model
# that still writes "Perlmann's Silence (Perlmanns Schweigen)", "Pascal Mercier
# (Peter Bieri)" or "your source book". Readers see these fields, and a
# bracketed title also breaks the cover and book lookups downstream.

# One trailing bracketed part, round or square, after some text.
_TRAILING_BRACKET = re.compile(r"^(?P<head>.*\S)\s*[(\[][^()\[\]]*[)\]]\s*$", re.DOTALL)
# "source book" with an optional "your"/"the"/"this" before it.
_SOURCE_BOOK = re.compile(r"\b(?:(?:your|the|this)\s+)?source\s+book\b", re.IGNORECASE)


def strip_trailing_bracket(value: object, *, field: str) -> object:
    """Drop one trailing bracketed part: "Banine (Umm-El-Banu Assadullayeva)" -> "Banine".

    A bracket in the middle ("The (Un)Lost Hours") stays. A value that is only a
    bracket stays as it was (with a warning): the field is never emptied. A
    non-string is returned untouched.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    match = _TRAILING_BRACKET.match(text)
    if match is None:
        if text.startswith(("(", "[")) and text.endswith((")", "]")):
            logger.warning("book_recommendation_bracket_only", field=field, value=value)
        return value
    head = match.group("head").strip()
    if not head.strip("()[] "):
        logger.warning("book_recommendation_bracket_only", field=field, value=value)
        return value
    return head


def replace_source_book(text: object, book_title: str) -> object:
    """Replace "source book" / "your source book" / "the source book" with the reader's book title."""
    if not isinstance(text, str) or not book_title.strip():
        return text
    title = book_title.strip()
    # A function replacement inserts the title literally: as a string, "\d" or "\1" in a title would raise.
    return _SOURCE_BOOK.sub(lambda _m: title, text)


def clean_book_recommendations(rec_dict: Optional[dict], book_title: str) -> Optional[dict]:
    """Clean the formatter's titles, authors and reader text in place (fail-open on None).

    - ``title`` and ``author``: one trailing bracketed part is dropped.
    - ``reason`` and ``description``: "source book" becomes ``book_title``.
    Anything that is not the expected shape is left as it was.
    """
    if not isinstance(rec_dict, dict):
        return rec_dict
    recs = rec_dict.get("recommendations")
    if not isinstance(recs, list):
        return rec_dict
    changed = 0
    for rec in recs:
        if not isinstance(rec, dict):
            continue
        for field in ("title", "author"):
            cleaned = strip_trailing_bracket(rec.get(field), field=field)
            if cleaned != rec.get(field):
                rec[field] = cleaned
                changed += 1
        for field in ("reason", "description"):
            cleaned = replace_source_book(rec.get(field), book_title)
            if cleaned != rec.get(field):
                rec[field] = cleaned
                changed += 1
    if changed:
        logger.info("book_recommendations_cleaned", fields=changed)
    return rec_dict

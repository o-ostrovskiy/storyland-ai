"""
Book context research agent.

Two-stage pipeline that researches the book's setting, time period, and themes
using Google Search.
"""

from google.adk.agents import LlmAgent
from models.book import BookContext
from models.screen import ScreenResearch
from models.work import DEFAULT_WORK_KIND
from agents.prompts import SAME_TITLE_RULE, AgentPrompts, book_identity_block, load_prompts


def create_book_context_agents(
    model,
    google_search_tool,
    book_title: str = "",
    author: str = "",
    prompts: AgentPrompts | None = None,
    work_kind: str = DEFAULT_WORK_KIND,
):
    """
    Create the book context research pipeline.

    For a film or series (``work_kind`` other than book) the formatter's schema
    is ``ScreenResearch`` (story / filming locations kept apart, no source
    book field) and the search hints ask for setting and filming locations.
    It still writes ``state["book_context"]``: the composer and the book
    recommender read that key as a plain dict.

    Args:
        model: The LLM model to use
        google_search_tool: The Google Search tool
        book_title: The exact book title from book_metadata (optional for eval workflow)
        author: The exact author name from book_metadata (optional for eval workflow)
        prompts: Optional AgentPrompts instance. Loads default version if not provided.
        work_kind: "book" (default), "film" or "series".

    Returns:
        (researcher, formatter) LlmAgent pair that researches and formats book context
    """
    if prompts is None:
        prompts = load_prompts()

    # When title is known at creation time, bake it in.
    # Otherwise (eval workflow), instruct the agent to read from prior context.
    normalized_title = (book_title or "").strip()
    normalized_author = (author or "").strip()
    if normalized_title:
        if normalized_author:
            # storyland-ai-private#12: the author is what separates two works
            # with the same title, so the researcher is told so.
            book_ref = f'BOOK: "{normalized_title}" by {normalized_author}\n{SAME_TITLE_RULE}'
            title_author_query = f"{normalized_title} {normalized_author}"
        else:
            book_ref = f'BOOK: "{normalized_title}"'
            title_author_query = normalized_title
        search_hint = (
            f'Search queries to use:\n'
            f'- "{title_author_query} setting location"\n'
            f'- "{title_author_query} time period historical context"\n'
            f'- "{title_author_query} themes analysis"'
        )
        if work_kind != DEFAULT_WORK_KIND:
            kind_word = "series" if work_kind == "series" else "film"
            book_ref = f'{kind_word.upper()}: "{normalized_title}"' + (
                f" (created by {normalized_author})" if normalized_author else ""
            )
            search_hint = (
                f'Search queries to use:\n'
                f'- "{normalized_title} {kind_word} filming locations"\n'
                f'- "{normalized_title} {kind_word} where is it set"\n'
                f'- "{normalized_title} {kind_word} based on book"'
            )
    else:
        book_ref = (
            "BOOK: Read the book title and author from the book_metadata "
            "provided by the previous agent in the conversation history."
        )
        search_hint = (
            "Search queries to use (substitute the actual title and author):\n"
            '- "<title> <author> setting location"\n'
            '- "<title> <author> time period historical context"\n'
            '- "<title> <author> themes analysis"'
        )

    book_context_researcher = LlmAgent(
        name="book_context_researcher",
        model=model,
        tools=[google_search_tool],
        instruction=prompts.book_context_researcher.format(
            book_ref=book_ref, search_hint=search_hint
        ),
    )

    book_context_formatter = LlmAgent(
        name="book_context_formatter",
        model=model,
        output_schema=BookContext if work_kind == DEFAULT_WORK_KIND else ScreenResearch,
        output_key="book_context",
        # storyland-ai-private#12: the formatter keeps or drops locations too.
        instruction=(
            book_identity_block(normalized_title, normalized_author)
            if normalized_title and normalized_author
            else ""
        )
        + prompts.book_context_formatter,
    )

    return book_context_researcher, book_context_formatter

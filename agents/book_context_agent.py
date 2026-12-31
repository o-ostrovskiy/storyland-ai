"""
Book context research agent.

Two-stage pipeline that researches the book's setting, time period, and themes
using Google Search.
"""

from google.adk.agents import LlmAgent
from models.book import BookContext
from models.screen import ScreenResearch
from models.work import DEFAULT_WORK_KIND
from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, book_identity_block, load_prompts, prompt_block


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
    # The words are the prompt version's blocks (agents/prompts/vN.json), of the
    # version these prompts were loaded from (ai-private#153); only the choice
    # between them is made here.
    def block(name: str) -> str:
        return prompt_block(name, prompts.version)
    if normalized_title:
        if normalized_author:
            # storyland-ai-private#12: the author is what separates two works
            # with the same title, so the researcher is told so.
            book_ref = block("book_context_ref_with_author").format(
                title=normalized_title, author=normalized_author, same_title_rule=block("same_title_rule")
            )
            title_author_query = f"{normalized_title} {normalized_author}"
        else:
            book_ref = block("book_context_ref").format(title=normalized_title)
            title_author_query = normalized_title
        search_hint = block("book_context_search_hint").format(query=title_author_query)
        if work_kind != DEFAULT_WORK_KIND:
            kind_word = "series" if work_kind == "series" else "film"
            book_ref = block("screen_context_ref").format(kind_upper=kind_word.upper(), title=normalized_title) + (
                block("screen_context_ref_creator").format(author=normalized_author) if normalized_author else ""
            )
            search_hint = block("screen_context_search_hint").format(title=normalized_title, kind=kind_word)
    else:
        book_ref = block("book_context_ref_from_history")
        search_hint = block("book_context_search_hint_from_history")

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
            book_identity_block(normalized_title, normalized_author, version=prompts.version)
            if normalized_title and normalized_author
            else ""
        )
        + prompts.book_context_formatter,
    )

    return book_context_researcher, without_tools(book_context_formatter, prompts.version)

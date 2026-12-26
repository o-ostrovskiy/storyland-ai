"""
Discovery agents for cities, landmarks, and author sites.

Three researcher/formatter agent pairs (run as parallel graph branches) that discover places to visit related to the book.
"""

from google.adk.agents import LlmAgent
from models.discovery import CityDiscovery, LandmarkDiscovery, AuthorSites
from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, book_facts_block, book_identity_block, load_prompts


def create_city_agents(
    model,
    google_search_tool,
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
    prompts: AgentPrompts | None = None,
):
    """
    Create the city discovery pipeline.

    Args:
        model: The LLM model to use
        google_search_tool: The Google Search tool
        prompts: Optional AgentPrompts instance. Loads default version if not provided.

    Returns:
        (researcher, formatter) LlmAgent pair that discovers and formats cities to visit
    """
    if prompts is None:
        prompts = load_prompts()

    city_researcher = LlmAgent(
        name="city_researcher",
        model=model,
        tools=[google_search_tool],
        # Graph-scoped context (ADR #24): this researcher's only implicit
        # input is the BookContext from its direct predecessor, which has
        # no title/author/vibe — restore them explicitly.
        instruction=book_facts_block(book_title, author, vibe, taste_context, version=prompts.version)
        + prompts.city_researcher,
    )

    city_formatter = LlmAgent(
        name="city_formatter",
        model=model,
        output_schema=CityDiscovery,
        output_key="city_discovery",
        # storyland-ai-private#12: the formatter keeps or drops places too.
        instruction=book_identity_block(book_title, author, version=prompts.version) + prompts.city_formatter,
    )

    return city_researcher, without_tools(city_formatter, prompts.version)


def create_landmark_agents(
    model,
    google_search_tool,
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
    prompts: AgentPrompts | None = None,
):
    """
    Create the landmark discovery pipeline.

    Args:
        model: The LLM model to use
        google_search_tool: The Google Search tool
        prompts: Optional AgentPrompts instance. Loads default version if not provided.

    Returns:
        (researcher, formatter) LlmAgent pair that discovers and formats landmarks to visit
    """
    if prompts is None:
        prompts = load_prompts()

    landmark_researcher = LlmAgent(
        name="landmark_researcher",
        model=model,
        tools=[google_search_tool],
        # Graph-scoped context (ADR #24): this researcher's only implicit
        # input is the BookContext from its direct predecessor, which has
        # no title/author/vibe — restore them explicitly.
        instruction=book_facts_block(book_title, author, vibe, taste_context, version=prompts.version)
        + prompts.landmark_researcher,
    )

    landmark_formatter = LlmAgent(
        name="landmark_formatter",
        model=model,
        output_schema=LandmarkDiscovery,
        output_key="landmark_discovery",
        # storyland-ai-private#12: the formatter keeps or drops places too.
        instruction=book_identity_block(book_title, author, version=prompts.version) + prompts.landmark_formatter,
    )

    return landmark_researcher, without_tools(landmark_formatter, prompts.version)


def create_author_agents(
    model,
    google_search_tool,
    book_title: str,
    author: str,
    vibe: str | None = None,
    taste_context: dict | None = None,
    prompts: AgentPrompts | None = None,
):
    """
    Create the author sites discovery pipeline.

    Args:
        model: The LLM model to use
        google_search_tool: The Google Search tool
        prompts: Optional AgentPrompts instance. Loads default version if not provided.

    Returns:
        (researcher, formatter) LlmAgent pair that discovers and formats author-related sites
    """
    if prompts is None:
        prompts = load_prompts()

    author_researcher = LlmAgent(
        name="author_researcher",
        model=model,
        tools=[google_search_tool],
        # Graph-scoped context (ADR #24): this researcher's only implicit
        # input is the BookContext from its direct predecessor, which has
        # no title/author/vibe — restore them explicitly.
        instruction=book_facts_block(book_title, author, vibe, taste_context, version=prompts.version)
        + prompts.author_researcher,
    )

    author_formatter = LlmAgent(
        name="author_formatter",
        model=model,
        output_schema=AuthorSites,
        output_key="author_sites",
        # storyland-ai-private#12: the formatter keeps or drops places too.
        instruction=book_identity_block(book_title, author, version=prompts.version) + prompts.author_formatter,
    )

    return author_researcher, without_tools(author_formatter, prompts.version)

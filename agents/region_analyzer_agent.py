"""
Region analyzer agent.

Analyzes discovered cities and groups them into practical travel regions
based on geographic proximity using LLM world knowledge.
"""

from google.adk.agents import LlmAgent
from models.discovery import RegionAnalysis
from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, book_identity_block, load_prompts


def create_region_analyzer_agent(
    model,
    book_title: str | None = None,
    author: str | None = None,
    prompts: AgentPrompts | None = None,
):
    """
    Create the region analyzer agent.

    This agent analyzes all discovered cities from the conversation history
    and groups them into practical travel regions that can be visited together.

    Args:
        model: The LLM model to use
        book_title: Exact title of the selected work (storyland-ai-private#12).
        author: Exact author of the selected work. With the title, it is the
            only thing that separates two works that share a title; without
            them the analyzer once grouped Murakami's Tokyo under Holan's
            "Norwegian Wood".
        prompts: Optional AgentPrompts instance. Loads default version if not provided.

    Returns:
        LlmAgent that produces RegionAnalysis with grouped regions
    """
    if prompts is None:
        prompts = load_prompts()
    analyzer = LlmAgent(
        name="region_analyzer",
        model=model,
        output_schema=RegionAnalysis,
        output_key="region_analysis",
        instruction=(
            book_identity_block(book_title, author, version=prompts.version) if book_title else ""
        )
        + prompts.region_analyzer,
    )
    return without_tools(analyzer, prompts.version)

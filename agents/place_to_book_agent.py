"""
Place→book reverse-routing agent (AI candidate layer).

Two-stage pipeline mirroring book_recommendation_agent: a researcher uses
google_search to find books set in / evoking a destination, and a tool-less
formatter shapes the grounded candidates into PlaceToBookCandidates, labelled
literal (set there) vs. vibe (feels like it).

This is the reverse of the existing book→place discovery flow: the place is the
input and books are the output. No new model and no new paid API — it reuses the
same google_search researcher pass already used across discovery.
"""

from google.adk.agents import LlmAgent

from common.place_text import place_for_prompt
from models.place_to_book import PlaceToBookCandidates, PlaceToBookCandidatesWithMentions
from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, load_prompts, prompt_block


# Session-state output_key the formatter writes its result under.
PLACE_TO_BOOK_OUTPUT_KEY = "last_place_to_book"


# The story researchers (ai-private#142): one short search-first prompt per group
# of kinds, each with its own search phrases. The prompt and the phrases
# (``blocks``) are in the versioned JSON; this maps a researcher to its phrases.
STORY_SEARCHES = {
    "place_to_book_crime_history_researcher": "place_to_book_crime_history_searches",
    "place_to_book_nonfiction_researcher": "place_to_book_nonfiction_searches",
    "place_to_book_love_family_researcher": "place_to_book_love_family_searches",
}

GENERAL_RESEARCHER = "place_to_book_researcher"
# Every node whose text can be evidence for a book.
PLACE_TO_BOOK_RESEARCHERS = (GENERAL_RESEARCHER, *STORY_SEARCHES)


def create_story_researchers(
    model, google_search_tool, place: str, prompts: AgentPrompts | None = None
) -> list[LlmAgent]:
    """The per-kind researchers that run beside the general one; [] for a prompt
    version older than v14, which has no story prompt."""
    if prompts is None:
        prompts = load_prompts()
    if not prompts.place_to_book_story_researcher:
        return []
    place = place_for_prompt(place)
    return [
        LlmAgent(
            name=name,
            model=model,
            tools=[google_search_tool],
            instruction=prompts.place_to_book_story_researcher.format(
                place=place,
                searches=prompt_block(searches, prompts.version).format(place=place),
            ),
        )
        for name, searches in STORY_SEARCHES.items()
    ]


def create_place_to_book_agents(
    model,
    google_search_tool,
    place: str,
    prompts: AgentPrompts | None = None,
    mentions: bool = False,
):
    """Create the place→book reverse-routing pipeline.

    Researcher uses google_search to find books genuinely set in (or strongly
    associated with) the place plus thematically-fitting "vibe" books; the
    tool-less formatter shapes them into a PlaceToBookCandidates result with
    literal/vibe labels. An ungroundable place yields an empty candidate list.

    Args:
        model: The LLM model to use.
        google_search_tool: The Google Search tool.
        place: Free-text destination (e.g. "Lisbon", "the Scottish Highlands").
        prompts: Optional AgentPrompts instance. Loads default version if not provided.
        mentions: Also ask for books that only name the place (ai-private#86). Without it
            the request holds no word about them and pays for no search.

    Returns:
        (researcher, formatter) LlmAgent pair that researches and formats place→book candidates.
    """
    if prompts is None:
        prompts = load_prompts()

    # Reader text: cleaned here, and quoted as data by the prompt itself (v17).
    place = place_for_prompt(place)
    researcher_instruction = prompts.place_to_book_researcher.format(place=place)
    formatter_instruction = prompts.place_to_book_formatter.format(place=place)
    if mentions:
        researcher_instruction += prompt_block("place_to_book_mentions", prompts.version)
        formatter_instruction += prompt_block("place_to_book_mentions_format", prompts.version)

    researcher = LlmAgent(
        name=GENERAL_RESEARCHER,
        model=model,
        tools=[google_search_tool],
        instruction=researcher_instruction,
    )

    formatter = LlmAgent(
        name="place_to_book_formatter",
        model=model,
        output_schema=PlaceToBookCandidatesWithMentions if mentions else PlaceToBookCandidates,
        output_key=PLACE_TO_BOOK_OUTPUT_KEY,
        instruction=formatter_instruction,
    )

    return researcher, without_tools(formatter, prompts.version)

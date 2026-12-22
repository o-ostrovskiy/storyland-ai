"""Films and series for a place (storyland-team-os#78).

A researcher with google_search and a tool-less formatter, like the place→book pair but
in a workflow of their own: the book agents never see a film, so the books of
a place are the same with and without this.
"""

from google.adk.agents import LlmAgent

from agents.prompts import AgentPrompts, load_prompts, prompt_block
from common.place_text import place_for_prompt
from models.place_story import PlaceStories

STORY_RESEARCHER = "place_to_story_researcher"
STORY_FORMATTER = "place_to_story_formatter"
# Session-state key the formatter writes its result under.
PLACE_TO_STORY_OUTPUT_KEY = "last_place_to_story"


def create_place_to_story_agents(
    model, google_search_tool, place: str, prompts: AgentPrompts | None = None
) -> tuple[LlmAgent, LlmAgent] | None:
    """(researcher, formatter), or None for a prompt version older than v18,
    which has no such agents."""
    if prompts is None:
        prompts = load_prompts()
    if not prompts.place_to_story_researcher:
        return None
    place = place_for_prompt(place)
    researcher = LlmAgent(
        name=STORY_RESEARCHER,
        model=model,
        tools=[google_search_tool],
        instruction=prompts.place_to_story_researcher.format(
            place=place, searches=prompt_block("place_to_story_searches", prompts.version)
        ),
    )
    formatter = LlmAgent(
        name=STORY_FORMATTER,
        model=model,
        output_schema=PlaceStories,
        output_key=PLACE_TO_STORY_OUTPUT_KEY,
        instruction=prompts.place_to_story_formatter.format(place=place),
    )
    return researcher, formatter

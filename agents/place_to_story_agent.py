"""Films and series for a place (storyland-team-os#78).

A researcher with google_search and a tool-less formatter, like the place→book pair but
in a workflow of their own: the book agents never see a film, so the books of
a place are the same with and without this.
"""

import re
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.workflow import FunctionNode
from google.genai import types

from agents.no_tools import without_tools
from agents.prompts import AgentPrompts, load_prompts, prompt_block
from common.place_text import place_for_prompt
from models.place_story import PlaceStories

from .search_retry import with_search_retry

STORY_RESEARCHER = "place_to_story_researcher"
STORY_FORMATTER = "place_to_story_formatter"
# Session-state key the formatter writes its result under.
PLACE_TO_STORY_OUTPUT_KEY = "last_place_to_story"
STORY_LINES = "place_to_story_lines"
# Eight titles take about 1,000 tokens. A model that loops inside its JSON is stopped here,
# not after minutes (2026-12-22: 4 of 19 eval cases hung in this step).
FORMATTER_MAX_OUTPUT_TOKENS = 4096

CLAIM_LINE = re.compile(r"^[\W_]*(?:SET|FILMED)[\W_]*:")


def claim_lines(research: str) -> list[str]:
    """The researcher's SET and FILMED lines in order; line n is ``claim_lines(...)[n - 1]``."""
    return [line for line in research.splitlines() if CLAIM_LINE.match(line)]


def number_claim_lines(research: str) -> str:
    """The research with "[n]" in front of each SET and FILMED line. A number is all that the
    formatter has to hand back, so it cannot change a word of the evidence."""
    out, n = [], 0
    for line in research.splitlines():
        if CLAIM_LINE.match(line):
            n += 1
            line = f"[{n}] {line.strip()}"
        out.append(line)
    return "\n".join(out)


def create_story_lines_node() -> FunctionNode:
    def place_to_story_lines(node_input: Any) -> str:
        text = number_claim_lines(node_input) if isinstance(node_input, str) else ""
        return text.strip() or "The researcher found no title."

    return FunctionNode(func=place_to_story_lines, name=STORY_LINES)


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
        model=with_search_retry(model, STORY_RESEARCHER, any_unsearched=True),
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
        generate_content_config=types.GenerateContentConfig(max_output_tokens=FORMATTER_MAX_OUTPUT_TOKENS),
        instruction=prompts.place_to_story_formatter.format(place=place),
    )
    return researcher, without_tools(formatter, prompts.version)

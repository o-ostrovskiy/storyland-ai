"""An agent that has no tools cannot ask for one (storyland-ai-private#15).

Production once ended a discovery with "Tool 'google_search' not found. Available
tools:" and an empty list. Every researcher has the search tool, so the call came from
an agent that has none: most likely a formatter that copied what the researcher before
it does. The ADK of that day raised, and the reader lost the whole discovery. Today's
sends "not found" back and asks the model again: one more paid call each time, and up to
the run's limit of 500 for a model that insists.

``without_tools`` does three things to such an agent:

* its prompt says that it has no tools (``blocks.no_tools``, from prompt v20);
* its request forbids function calls (mode ``NONE``);
* a call that comes next to an answer is dropped, because users report that ``NONE``
  is not a hard stop. A call with no answer goes ADK's way.

The researcher and its formatter stay two agents (one merged agent measured 58% against
100%).
"""

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
from google.genai import types

from agents.prompts import prompt_text
from common.logging import get_logger

logger = get_logger("storyland.agents.no_tools")


def _drop_calls(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    parts = (llm_response.content.parts if llm_response.content else None) or []
    kept = [part for part in parts if not part.function_call]
    if len(kept) == len(parts) or not any(part.text for part in kept):
        return None
    logger.warning("stray_tool_call_dropped", agent=callback_context.agent_name, count=len(parts) - len(kept))
    content = llm_response.content.model_copy(update={"parts": kept})
    return llm_response.model_copy(update={"content": content})


def without_tools(agent: LlmAgent, version: str) -> LlmAgent:
    """Tell ``agent``, its request and its answer that there is no tool. Changes and returns ``agent``."""
    if agent.tools:
        raise ValueError(f"{agent.name} has tools")
    config = agent.generate_content_config
    config = config.model_copy(deep=True) if config is not None else types.GenerateContentConfig()
    config.tool_config = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)
    )
    agent.generate_content_config = config
    agent.instruction = agent.instruction + prompt_text(version)["blocks"].get("no_tools", "")
    agent.after_model_callback = _drop_calls
    return agent

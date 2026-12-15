"""Ask a place researcher once more when it answered without searching.

storyland-ai-private#150. On prod, The Great Gatsby (2013) ended with an empty
New York journey. The landmark researcher had not called ``google_search``: it
wrote the call as plain text (``call:google:search{queries:[The Plaza Hotel
...]}``) and stopped. The formatter turned that text into two landmarks, the
grounding check rightly refused them as evidence (MYS-816), and on a film a
"set here" stop without evidence is removed, so no stop was left. The discovery
was then cached, so every later reader got the same empty journey.

``with_search_retry`` wraps the model of one researcher. When a finished
response carries no search receipt, the same request is sent once more:

* always, when the text is a search call written out as text: that response is
  never an answer;
* for a film or series (``any_unsearched=True``), also when the researcher
  answered from memory, because there its places cannot support a stop.

The second response is used only if it did search, or if the first one was a
written-out call. Nothing is relaxed downstream: a researcher that still has
not searched is still unverified.

The tokens of a replaced response are not in the run's token usage, which is
collected from the responses that reach the agent.
"""

from __future__ import annotations

import re
from typing import Any, AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse

from common.logging import get_logger
from common.search_grounding import extract_search_metadata

logger = get_logger("storyland.agents.search_retry")

# "call:google:search{queries:[...]}" and its close variants
# ("call:google_search(...)", "call:default_api:google_search{...}").
_WRITTEN_OUT_CALL = re.compile(r"\bcall:[\w.:]*search\w*\s*[{(]", re.IGNORECASE)


def is_written_out_search_call(response: LlmResponse) -> bool:
    """True when the response's text is a search call instead of an answer."""
    parts = getattr(getattr(response, "content", None), "parts", None) or []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    return bool(_WRITTEN_OUT_CALL.search(text))


class SearchRetryLlm(BaseLlm):
    """A researcher's model that repeats a request once if no search was run."""

    inner: BaseLlm
    agent_name: str
    any_unsearched: bool = False

    @property
    def capabilities(self):
        return self.inner.capabilities

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if stream:  # partial chunks have already left; nothing can be replaced
            async for response in self.inner.generate_content_async(llm_request, stream=True):
                yield response
            return

        # The model call may edit the request, so the retry gets its own copy.
        retry_request = llm_request.model_copy(deep=True)
        first = [r async for r in self.inner.generate_content_async(llm_request)]
        written_out = any(is_written_out_search_call(r) for r in first)
        if _failed(first) or _searched(first) or not (written_out or self.any_unsearched):
            for response in first:
                yield response
            return

        try:
            second = [r async for r in self.inner.generate_content_async(retry_request)]
        except Exception as exc:  # noqa: BLE001 - the first answer still stands
            logger.warning(
                "researcher_search_retry_failed", agent=self.agent_name, error_type=type(exc).__name__
            )
            second = []
        searched = _searched(second)
        logger.info(
            "researcher_search_retried",
            agent=self.agent_name,
            reason="written_out_call" if written_out else "no_search",
            status="searched" if searched else "still_unsearched",
        )
        use_second = searched or (written_out and bool(second) and not _failed(second))
        for response in second if use_second else first:
            yield response


def _searched(responses: list) -> bool:
    return any(extract_search_metadata(r) is not None for r in responses)


def _failed(responses: list) -> bool:
    return any(r.error_code for r in responses)


def with_search_retry(model: Any, agent_name: str, *, any_unsearched: bool) -> Any:
    """``model`` wrapped for one researcher; a bare model name is returned as is."""
    if not isinstance(model, BaseLlm):
        return model
    return SearchRetryLlm(
        model=model.model, inner=model, agent_name=agent_name, any_unsearched=any_unsearched
    )

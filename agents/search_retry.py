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
* with ``any_unsearched=True``, also when the researcher answered from memory.
  Films and series use it for the place researchers, because there an unsearched
  place cannot support a stop; every work uses it for the author and
  book-context researchers (storyland-ai-private#7).

* always, when Gemini refused the answer (``RECITATION``: it was too close to a
  published text) and sent no text. The refusal is a matter of one answer's
  wording: *The Name of the Rose* was refused once and answered in full on the
  next run (storyland-ai-private#157).

The second response is used only if it is a complete answer and it did search, or if the first one was a
written-out call or a refusal. Nothing is relaxed downstream: a researcher that still has
not searched is still unverified.

There is one retry, never a loop. ``max_seconds`` limits what it can add to the
run: a retry is cut off after that long and the first answer stands, and there
is none at all when the first request already took longer. How the retry ended is
on the response (``SEARCH_RETRY``), so the trace shows it.

The tokens of a replaced response are not in the run's token usage, which is
collected from the responses that reach the agent.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, AsyncGenerator, Optional

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from common.logging import get_logger
from common.search_grounding import SEARCH_RETRY, extract_search_metadata

logger = get_logger("storyland.agents.search_retry")

# "call:google:search{queries:[...]}" and its close variants
# ("call:google_search(...)", "call:default_api:google_search{...}").
_WRITTEN_OUT_CALL = re.compile(r"\bcall:[\w.:]*search\w*\s*[{(]", re.IGNORECASE)


def is_written_out_search_call(response: LlmResponse) -> bool:
    """True when the response's text is a search call instead of an answer."""
    parts = getattr(getattr(response, "content", None), "parts", None) or []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    return bool(_WRITTEN_OUT_CALL.search(text))


def is_refused_recitation(response: LlmResponse) -> bool:
    """True when Gemini stopped the answer as a recitation and sent no text."""
    code = getattr(response, "error_code", None)
    parts = getattr(getattr(response, "content", None), "parts", None) or []
    return str(getattr(code, "value", code)) == "RECITATION" and not any(p.text for p in parts)


class SearchRetryLlm(BaseLlm):
    """A researcher's model that repeats a request once if no search was run."""

    inner: BaseLlm
    agent_name: str
    any_unsearched: bool = False
    max_seconds: Optional[float] = None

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
        started = time.monotonic()
        first = [r async for r in self.inner.generate_content_async(llm_request)]
        took = time.monotonic() - started
        written_out = any(is_written_out_search_call(r) for r in first)
        refused = any(is_refused_recitation(r) for r in first)
        if not refused and (
            _failed(first) or _searched(first) or not (written_out or self.any_unsearched)
        ):
            for response in first:
                yield response
            return
        if self.max_seconds is not None and took > self.max_seconds:
            logger.info("researcher_search_retry_skipped", agent=self.agent_name, reason="slow_first_answer")
            for response in first:
                yield response
            return

        try:
            async with asyncio.timeout(self.max_seconds):
                second = [r async for r in self.inner.generate_content_async(retry_request)]
        except Exception as exc:  # noqa: BLE001 - the first answer still stands
            logger.warning(
                "researcher_search_retry_failed", agent=self.agent_name, error_type=type(exc).__name__
            )
            second = []
        usable = _usable(second)
        searched = usable and _searched(second)
        status = "searched" if searched else "still_unsearched" if usable else "failed"
        logger.info(
            "researcher_search_retried",
            agent=self.agent_name,
            reason="recitation" if refused else "written_out_call" if written_out else "no_search",
            status=status,
        )
        use_second = searched or ((written_out or refused) and usable)
        for response in second if use_second else first:
            response.custom_metadata = {**(response.custom_metadata or {}), SEARCH_RETRY: status}
            yield response


def _searched(responses: list) -> bool:
    return any(extract_search_metadata(r) is not None for r in responses)


def _failed(responses: list) -> bool:
    return any(r.error_code for r in responses)


def _usable(responses: list) -> bool:
    """True for a finished answer with text. An empty or cut-off one can still carry search receipts."""
    return (
        not _failed(responses)
        and all(r.finish_reason in (None, types.FinishReason.STOP) for r in responses)
        and any(p.text and not p.thought for r in responses for p in (getattr(r.content, "parts", None) or []))
    )


def with_search_retry(
    model: Any, agent_name: str, *, any_unsearched: bool, max_seconds: Optional[float] = None
) -> Any:
    """``model`` wrapped for one researcher; a bare model name is returned as is."""
    if not isinstance(model, BaseLlm):
        return model
    return SearchRetryLlm(
        model=model.model,
        inner=model,
        agent_name=agent_name,
        any_unsearched=any_unsearched,
        max_seconds=max_seconds,
    )

"""Reuse a researcher's searched answer instead of searching again (ADR #52).

``ResearchRun`` belongs to one discovery. ``wrap`` gives each researcher a
research key and a model that first looks for a saved finding under it:

* found: the saved answer is replayed with its search receipts. No model call
  and no search happen; the formatters and every later step run as usual.
* not found: the researcher runs live, and its answer is held in memory. The
  executor calls ``save`` only after the run passed its guards, so research on
  the wrong book is never kept.

An answer without search receipts is never saved: it would come back as
"verified", or keep a researcher from searching on its next chance.

**The key** covers what reaches the researcher: its rendered instruction (the
prompt text, the blocks it uses, title, author, vibe, taste, kind), model,
generation config and tools, plus the user message or the key of the
researcher before it. The rendered text is hashed, not the prompt version, so
an edit to any other agent's prompt leaves the key alone. The formatted book
context that the place researchers read is left out: it is rewritten on each
run, so hashing it would make every reuse a miss.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agents.search_retry import is_written_out_search_call
from common.author_key import author_key
from common.logging import get_logger
from common.search_grounding import RESEARCH_REUSED, extract_search_metadata
from common.title_key import title_key
from models.research import PlaceEntity, ResearchSource, ResearchSupport, SavedFinding
from models.work import WorkRef
from services.research_store import ResearchStore
from services.research_store import work_id as _work_id

logger = get_logger("storyland.agents.saved_research")

#: Bump only when a saved finding must not be replayed by new code.
_KEY_VERSION = "research:v1"


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _norm(text: Optional[str]) -> str:
    return (text or "").strip().lower()


def work_id(work: WorkRef) -> str:
    """Stable id of a work, the same normalization as the Discovery cache key."""
    return _work_id(work.kind, work.title, work.creator)


def _legacy_title(title: Optional[str]) -> str:
    """The title key research was saved under before ADR #54 (case and outer spaces only)."""
    return _norm(title)


class ResearchRun:
    """The saved and new research of one discovery."""

    def __init__(
        self,
        store: ResearchStore,
        work: WorkRef,
        message: str,
        vibe: Optional[str] = None,
        _title: Optional[Callable[[Optional[str]], str]] = None,
    ) -> None:
        legacy = _title is not None
        _title = _title or title_key
        self.store = store
        self.work = work
        self.work_id = _digest(work.kind, _title(work.title), author_key(work.creator))[:16]
        # "Dune" and "Dune: A Novel" are one book, and "Dame Daphne Du Maurier" is
        # "Daphne du Maurier"; the Discovery cache key agrees (ADR #53, #54).
        self._spellings = [
            (value, key)
            for value, key in (
                (work.title, _title(work.title)),
                (work.creator, author_key(work.creator)),
                (vibe, _norm(vibe)),
            )
            if key
        ]
        self._root = self._normalized(message)
        self.keys: Dict[str, str] = {}
        # ADR #54 changed the title key. Research saved before it sits under
        # keys built the old way; they are tried only when the new key misses,
        # and a hit moves the finding to its new key (ResearchStore.rekey).
        self._legacy = (
            ResearchRun(store, work, message, vibe, _title=_legacy_title)
            if not legacy and _legacy_title(work.title) != _title(work.title)
            else None
        )
        self.reused: Dict[str, SavedFinding] = {}
        self.fresh: Dict[str, SavedFinding] = {}

    def _normalized(self, text: str) -> str:
        for value, key in self._spellings:
            text = text.replace(value, key).replace(value.strip(), key)
        return text

    def wrap(self, agent: Any, after: Optional[str] = None, _keys_only: bool = False) -> None:
        """Key ``agent`` and let it reuse saved research.

        ``after`` names the researcher whose findings feed this one: when that
        research changes, this one is searched again too. Call it last, once
        the agent's model and config are final.
        """
        if self._legacy is not None:
            self._legacy.wrap(agent, after, _keys_only=True)
        config = agent.generate_content_config
        self.keys[agent.name] = _digest(
            _KEY_VERSION,
            self.work_id,
            agent.name,
            self._normalized(agent.instruction),
            getattr(agent.model, "model", agent.model),
            config.model_dump(mode="json", exclude_none=True) if config else {},
            sorted(getattr(t, "name", str(t)) for t in agent.tools),
            self.keys[after] if after else self._root,
        )
        if not _keys_only and isinstance(agent.model, BaseLlm):
            agent.model = SavedResearchLlm(
                model=agent.model.model, inner=agent.model, agent_name=agent.name, run=self
            )

    async def load(self, agent_name: str) -> Optional[SavedFinding]:
        try:
            finding = await self.store.get(self.keys[agent_name])
            if finding is None and self._legacy is not None:
                finding = await self._moved_from_legacy_key(agent_name)
        except Exception as exc:  # noqa: BLE001 - a store fault costs a search, never the journey
            logger.warning("research_store_read_failed", agent=agent_name, error_type=type(exc).__name__)
            return None
        if finding is not None:
            self.reused[agent_name] = finding
            logger.info("research_reused", agent=agent_name)
        return finding

    async def _moved_from_legacy_key(self, agent_name: str) -> Optional[SavedFinding]:
        old_key = self._legacy.keys.get(agent_name)
        old = await self.store.get(old_key) if old_key else None
        if old is None:
            return None
        finding = old.model_copy(update={"key": self.keys[agent_name], "work_id": self.work_id})
        await self.store.rekey(old_key, finding)
        logger.info("research_rekeyed", agent=agent_name)
        return finding

    def record(self, agent_name: str, model: str, responses: List[LlmResponse]) -> None:
        finding = finding_from_responses(
            responses,
            key=self.keys[agent_name],
            agent=agent_name,
            model=model,
            work_id=self.work_id,
            found_at=self.store.now(),
        )
        if finding is not None:
            self.fresh[agent_name] = finding

    @property
    def findings(self) -> Dict[str, SavedFinding]:
        """Every researcher of this run that has search receipts, new or saved."""
        return {**self.reused, **self.fresh}

    async def save(self, places: Callable[[], List[PlaceEntity]]) -> None:
        """Keep the new findings, and this run's places for every finding.

        ``places`` is called inside the guard, so a payload it cannot read
        costs the save, not the journey.
        """
        try:
            await self.store.save(self.fresh.values(), places(), [f.key for f in self.findings.values()])
        except Exception as exc:  # noqa: BLE001 - the reader still gets the journey
            logger.warning("research_store_write_failed", error_type=type(exc).__name__)

    async def forget_reused(self) -> None:
        """Drop the saved research of a run that failed its guards.

        Without this a reader's retry would replay the same dead end every
        time instead of searching again.
        """
        if not self.reused:
            return
        try:
            await self.store.forget(f.key for f in self.reused.values())
        except Exception as exc:  # noqa: BLE001 - same reason as save()
            logger.warning("research_store_forget_failed", error_type=type(exc).__name__)


class SavedResearchLlm(BaseLlm):
    """A researcher's model that answers from saved research when it can."""

    inner: BaseLlm
    agent_name: str
    run: Any

    @property
    def capabilities(self):
        return self.inner.capabilities

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        saved = await self.run.load(self.agent_name)
        if saved is not None:
            yield replay(saved)
            return
        responses = []
        async for response in self.inner.generate_content_async(llm_request, stream=stream):
            responses.append(response)
            yield response
        if not stream:  # chunks repeat the text; no researcher streams today
            self.run.record(self.agent_name, self.inner.model, responses)


def finding_from_responses(responses: List[LlmResponse], **identity: str) -> Optional[SavedFinding]:
    """The finding in a live answer, or None when it must not be saved.

    None for an error, a cut-off answer, an answer without search receipts, an
    empty one, and a search call written out as text.
    """
    if any(
        r.error_code
        or r.finish_reason not in (None, types.FinishReason.STOP)
        or is_written_out_search_call(r)
        for r in responses
    ):
        return None
    text = ""
    part_starts: List[Dict[int, int]] = []  # per response: part index -> its first byte in ``text``
    for response in responses:
        part_starts.append({})
        for index, part in enumerate((response.content.parts if response.content else None) or []):
            if part.text and not part.thought:
                part_starts[-1][index] = len(text.encode("utf-8"))
                text += part.text
    receipts = [m for m in map(extract_search_metadata, responses) if m is not None]
    if not receipts or not text.strip():
        return None
    sources: List[ResearchSource] = []
    supports: List[ResearchSupport] = []
    for response, starts in zip(responses, part_starts):
        metadata = response.grounding_metadata
        offset = len(sources)
        chunks = (metadata.grounding_chunks if metadata else None) or []
        for chunk in chunks:
            web = chunk.web
            sources.append(ResearchSource(title=(web and web.title) or "", uri=(web and web.uri) or ""))
        for support in (metadata.grounding_supports if metadata else None) or []:
            segment = support.segment
            base = starts.get(segment.part_index or 0) if segment else None
            backing = [offset + i for i in support.grounding_chunk_indices or [] if 0 <= i < len(chunks)]
            if base is not None and segment.end_index and backing:
                supports.append(ResearchSupport(
                    start=base + (segment.start_index or 0), end=base + segment.end_index, sources=backing
                ))
    return SavedFinding(
        text=text,
        queries=list(dict.fromkeys(q for m in receipts for q in m.queries)),
        sources=sources,
        supports=supports,
        **identity,
    )


def replay(finding: SavedFinding) -> LlmResponse:
    """The saved answer as a model response, receipts included, zero tokens.

    The receipts make the existing ledger count it as searched, which it was.
    The ``RESEARCH_REUSED`` mark tells the tracing plugin that no query was
    sent to Google this time.
    """
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=finding.text)]),
        grounding_metadata=types.GroundingMetadata(
            web_search_queries=finding.queries,
            grounding_chunks=[
                types.GroundingChunk(web=types.GroundingChunkWeb(title=s.title, uri=s.uri))
                for s in finding.sources
                if s.uri
            ],
        ),
        finish_reason=types.FinishReason.STOP,
        custom_metadata={RESEARCH_REUSED: True},
    )

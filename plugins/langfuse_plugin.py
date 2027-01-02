"""
Langfuse observability plugin for Google ADK.

Tracks token usage, costs, and agent performance metrics in Langfuse.
"""

import asyncio
from collections.abc import Mapping
from typing import Any, Iterable, Optional
from dataclasses import dataclass

from google.adk.plugins import BasePlugin
from google.adk.runners import InvocationContext
from google.genai import types
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from common.control_chars import count_control_chars
from common.logging import get_logger
from common.search_grounding import SearchMetadata, extract_search_metadata, is_reused_research, search_retry_status
from agents.prompts import CURRENT_PROMPT_VERSION, prompt_content_hash
from agents.work_prompts import is_screen_kind, screen_prompt_hash
from common.request_source import STATE_KEY as REQUEST_SOURCE_STATE_KEY, RequestSource
from models.work import DEFAULT_WORK_KIND

logger = get_logger(__name__)

#: Stands in, in the search-grounding ledger, for an agent whose name could not
#: be read. It is not a valid ADK agent name (those are Python identifiers), so
#: it can never match a real researcher (storyland-ai-private#34).
UNKNOWN_AGENT = "<unknown agent>"

try:
    from langfuse import Langfuse, propagate_attributes
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


# Gemini standard (non-batch) text-input pricing per 1M tokens.
# Source: https://ai.google.dev/gemini-api/docs/pricing (3.1 and 2.5 rows
# re-read 2026-10-22). The page lists stable ids only, so a `-preview` id
# takes its stable row's rate through the substring match below. The 2.x/1.5
# rows price historical traces.
_GEMINI_PRICING: dict[str, tuple[float, float]] = {
    # (input_per_1m, output_per_1m)
    "gemini-3.1-flash-lite": (0.25, 1.50),
    # Candidates for DISCOVERY_RESEARCH_MODEL_NAME (ai-private#110), read
    # 2026-12-08. Pro is the <=200k-prompt tier ($4/$18 above it; our
    # researcher prompts are far below 200k). 3.8 Flash is the rate in force
    # from 2027-01-01 (it was $0.75/$3.75 until then), read 2027-01-01.
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


def _pricing_for(model_name: str) -> Optional[tuple[float, float]]:
    """Return (input_per_1m, output_per_1m) for the given model name.

    None when no row matches: an unpriced model's cost is unknown, never
    another model's rate (ai-private#37).
    """
    if not model_name:
        return None
    lower = model_name.lower()
    # Match the longest key first: keys match by substring, and
    # "gemini-2.5-flash" is a substring of "gemini-2.5-flash-lite", so the
    # shorter key would price flash-lite at the plain-flash rate (MYS-398).
    for key in sorted(_GEMINI_PRICING, key=len, reverse=True):
        if key in lower:
            return _GEMINI_PRICING[key]
    return None


def _calculate_cost(input_tokens: int, output_tokens: int, model_name: str) -> Optional[float]:
    """Calculate cost in USD given token counts and model name; None if unpriced."""
    pricing = _pricing_for(model_name)
    if pricing is None:
        return None
    input_rate, output_rate = pricing
    return (input_tokens / 1_000_000) * input_rate + (output_tokens / 1_000_000) * output_rate


@dataclass
class TokenUsage:
    """Token usage statistics."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class LangfusePlugin(BasePlugin):
    """
    Langfuse observability plugin for tracking token usage and costs.

    Integrates with Google ADK's callback system to capture:
    - Token usage per model call (input/output)
    - Cost calculation based on Gemini pricing
    - Agent execution traces
    - Tool usage metrics

    Usage:
        config = load_config()
        langfuse_plugin = LangfusePlugin(
            secret_key=config.langfuse_secret_key,
            public_key=config.langfuse_public_key,
            host=config.langfuse_host,
        )

        runner = Runner(
            app=App(
                name="storyland",
                root_agent=my_workflow,
                plugins=[LoggingPlugin(), langfuse_plugin],
            ),
            session_service=session_service,
        )
    """

    def __init__(
        self,
        secret_key: Optional[str] = None,
        public_key: Optional[str] = None,
        host: Optional[str] = None,
        enabled: bool = True,
        root_name: Optional[str] = None,
        prompt_version: str = CURRENT_PROMPT_VERSION,
        work_kind: str = DEFAULT_WORK_KIND,
    ):
        """
        Initialize Langfuse plugin.

        Args:
            secret_key: Langfuse secret key (from env LANGFUSE_SECRET_KEY)
            public_key: Langfuse public key (from env LANGFUSE_PUBLIC_KEY)
            host: Langfuse host URL (from env LANGFUSE_HOST)
            enabled: Enable/disable plugin (auto-disabled if credentials missing)
            root_name: Trace name for the run's root workflow. Under
                Runner(node=...) ADK builds InvocationContext with agent=None,
                so the plugin cannot read the name from the context; the
                caller that builds the Runner passes it here (see
                WorkflowExecutor._build_runner).
            prompt_version: The prompt set this run actually uses, written on
                every trace. An eval run with --prompt-version passes its own;
                production uses the default.
            work_kind: The kind of work this run is for ("book", "film" or
                "series"), written on every trace as metadata and as a
                ``work_kind:<kind>`` tag so Langfuse can split screen journeys
                from book ones (ai-private#67). A film or series trace also
                carries the screen overlay's hash.
        """
        super().__init__(name="langfuse_plugin")
        self.root_name = root_name
        self._prompt_version = prompt_version
        # The prompt JSON can't change under a running process: hash it once
        # per plugin, not per trace.
        self._prompt_hash = prompt_content_hash(prompt_version)
        self._work_kind = work_kind
        self._screen_prompt_hash = screen_prompt_hash() if is_screen_kind(work_kind) else None
        self.enabled = enabled and LANGFUSE_AVAILABLE
        self.client: Optional[Langfuse] = None
        self._token_usage = TokenUsage()
        self._total_cost_usd: float = 0.0
        # True once any call in the run hit an unpriced model, so the total
        # above is a lower bound rather than the run's cost.
        self._cost_unknown = False
        self._current_trace = None
        # One plugin instance serves a whole run, and discovery's
        # ParallelAgent runs its branches concurrently against it. The fields
        # below are keyed per branch so one branch cannot overwrite or pop
        # another's open state (MYS-398; see _branch_key()).
        self._generations: dict[str, Any] = {}  # branch key -> open generation observation
        self._models: dict[str, str] = {}  # branch key -> model name of the open generation
        self._agent_stacks: dict[str, list] = {}  # branch key -> that branch's own LIFO agent stack
        self._spans: dict[str, Any] = {}  # branch key -> open tool span
        self._propagation_cm = None
        # Per-run search-receipt ledger (MYS-816), keyed by agent name, not
        # branch: one agent may make several model calls, and any call that
        # carries receipts means the agent searched.
        #
        # Not gated on self.enabled: these sets feed the fail-closed guard in
        # WorkflowExecutor.discover(), which must also work on a deploy
        # without Langfuse credentials.
        self._agents_seen: set[str] = set()
        self._agents_searched: set[str] = set()
        # Text of the last final-response event, used as the trace's output
        # (the same rule core/run_harness.py uses to pick a run's answer). A
        # plain scalar is enough: events arrive one at a time on the Runner's
        # single event stream.
        self._final_response_text: Optional[str] = None

        if not LANGFUSE_AVAILABLE:
            logger.info("langfuse_unavailable", reason="package_not_installed")
            return

        if secret_key and public_key:
            try:
                self.client = Langfuse(
                    secret_key=secret_key,
                    public_key=public_key,
                    host=host,
                )
                self.enabled = True
                logger.info("langfuse_plugin_initialized", host=host)
            except Exception as e:
                logger.warning("langfuse_init_failed", error=str(e), error_type=type(e).__name__)
                self.enabled = False
        else:
            logger.info("langfuse_disabled", reason="missing_credentials")
            self.enabled = False

    def _resolve_root_name(self, invocation_context: InvocationContext) -> str:
        """Trace name for this invocation.

        ``invocation_context.agent`` is None for every Runner(node=...) root,
        so ``getattr(agent, 'name', default)`` would return the default without
        a sign. The chain is explicit instead: the real agent name, else the
        injected root_name, else a WARNING and 'unknown_agent'.
        """
        agent = invocation_context.agent
        if agent is not None:
            name = getattr(agent, "name", None)
            if name:
                return name
        if self.root_name:
            return self.root_name
        logger.warning(
            "langfuse_root_identity_missing",
            invocation_id=getattr(invocation_context, "invocation_id", None),
            hint="pass root_name= or set plugin.root_name before Runner construction",
        )
        return "unknown_agent"

    @staticmethod
    def _agent_label(agent: BaseAgent) -> str:
        """An agent span's name, with the same explicit chain as
        ``_resolve_root_name`` (storyland-ai-private#34): the real name, else a
        WARNING and the ``unknown_agent`` label, never a silent default."""
        name = getattr(agent, "name", None)
        if name:
            return name
        logger.warning("langfuse_agent_name_missing", agent_type=type(agent).__name__)
        return "unknown_agent"

    @staticmethod
    def _request_source(invocation_context: InvocationContext) -> Optional[RequestSource]:
        """The job's stored request source (common/request_source.py), if any."""
        state = getattr(getattr(invocation_context, "session", None), "state", None)
        if not isinstance(state, Mapping):
            return None
        return RequestSource.from_state(state.get(REQUEST_SOURCE_STATE_KEY))

    @staticmethod
    def _branch_key(callback_context: CallbackContext) -> str:
        """Key that keeps parallel sub-agent branches out of each other's
        generation, agent-stack and span slots (MYS-398).

        ADK's ParallelAgent gives every sub-agent a unique, stable `branch`
        string for its whole run (e.g. "parallel_discovery.city_pipeline").
        Sequential steps inside a branch share that key, which is safe: only
        ParallelAgent forks.

        `branch` is a public property on ADK 2.x contexts; the private
        attribute is only a fallback. When `branch` is unset (sequential-only
        paths) the key is a constant, which is correct because only one
        generation is open at a time there.
        """
        branch = getattr(callback_context, "branch", None)
        if branch is None:
            try:
                branch = callback_context._invocation_context.branch
            except AttributeError:
                branch = None
        return branch or "_root"

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> Optional[types.Content]:
        """Log user message and create trace."""
        if not self.enabled or not self.client:
            return None

        try:
            agent_name = self._resolve_root_name(invocation_context)
            user_id = invocation_context.user_id
            session_id = invocation_context.session.id if invocation_context.session else None

            # Prompt identity on every trace, so Langfuse can filter and
            # compare by prompt. The hash tells an in-place vN.json edit from
            # the published vN (MYS-462). A screen trace also names the overlay
            # that shaped its prompts.
            metadata = {
                "prompt_version": self._prompt_version,
                "prompt_hash": self._prompt_hash,
                "work_kind": self._work_kind,
            }
            if self._screen_prompt_hash is not None:
                metadata["screen_prompt_hash"] = self._screen_prompt_hash
            # An MCP-started job (storyland-services#266) is also tagged by
            # source, tool and client; a website job has no source.
            source = self._request_source(invocation_context)
            if source:
                metadata.update(source.langfuse_metadata())
            tags = [f"work_kind:{self._work_kind}"]
            if source:
                tags.extend(source.langfuse_tags())
            self._propagation_cm = propagate_attributes(
                user_id=user_id,
                session_id=session_id,
                trace_name=f"{agent_name}_invocation",
                version=self._prompt_version,
                metadata=metadata,
                tags=tags,
            )
            self._propagation_cm.__enter__()

            self._current_trace = self.client.start_observation(
                as_type="span",
                name=f"{agent_name}_invocation",
                metadata={
                    "invocation_id": invocation_context.invocation_id,
                    "session_id": session_id,
                    "agent_type": "google_adk",
                },
                input=str(user_message),
            )
            logger.debug("langfuse_trace_created", trace_id=self._current_trace.trace_id, user_id=user_id)
        except Exception as e:
            logger.warning("langfuse_trace_error", error=str(e), error_type=type(e).__name__)

        return None

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> Optional[types.Content]:
        """Track agent execution start."""
        if not self.enabled or not self.client or not self._current_trace:
            return None

        try:
            agent_name = self._agent_label(agent)

            span = self._current_trace.start_observation(
                as_type="span",
                name=agent_name,
                metadata={
                    "agent_type": type(agent).__name__,
                    "callback_context": str(callback_context),
                },
            )
            key = self._branch_key(callback_context)
            self._agent_stacks.setdefault(key, []).append((agent_name, span))
            logger.debug("langfuse_agent_start", agent=agent_name, branch=key)
        except Exception as e:
            logger.warning("langfuse_agent_start_error", error=str(e), error_type=type(e).__name__)

        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> Optional[types.Content]:
        """Track agent execution completion."""
        if not self.enabled or not self.client:
            return None

        try:
            key = self._branch_key(callback_context)
            stack = self._agent_stacks.get(key)
            if stack:
                agent_name, span = stack.pop()
                if not stack:
                    self._agent_stacks.pop(key, None)
                span.end()
                logger.debug("langfuse_agent_complete", agent=agent_name, branch=key)
        except Exception as e:
            logger.warning("langfuse_agent_complete_error", error=str(e), error_type=type(e).__name__)

        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        """Track model request (LLM call start)."""
        if not self.enabled or not self.client or not self._current_trace:
            return None

        try:
            # LlmRequest.model is a declared Optional field: absent means None.
            # 'unknown_model' is a label only: `_pricing_for` matches exact
            # model ids, so it is never priced (storyland-ai-private#34).
            model_name = llm_request.model
            if not model_name:
                logger.warning("langfuse_model_name_missing", branch=self._branch_key(callback_context))
                model_name = 'unknown_model'
            key = self._branch_key(callback_context)
            self._models[key] = model_name

            stack = self._agent_stacks.get(key) or []
            parent = stack[-1][1] if stack else self._current_trace
            self._generations[key] = parent.start_observation(
                as_type="generation",
                name=f"{model_name}_call",
                model=model_name,
                input=str(llm_request),
                metadata={
                    "agent": stack[-1][0] if stack else "unknown",
                },
            )
            logger.debug("langfuse_model_request", model=model_name, branch=key)
        except Exception as e:
            logger.warning("langfuse_model_request_error", error=str(e), error_type=type(e).__name__)

        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        """
        Track model response, search grounding, and extract token usage.

        This is where we capture actual token counts from Gemini API.
        """
        key = self._branch_key(callback_context)
        generation = self._generations.get(key)

        # Search receipts are logged before the Langfuse gate below: whether
        # a researcher searched is a product correctness question, and it
        # must stay answerable on a deploy with no Langfuse credentials (ADK
        # still calls this hook there).
        search = self._log_search_grounding(callback_context, llm_response)

        if not self.enabled or not self.client or not generation:
            return None

        if is_reused_research(llm_response):
            # ADR #52: no model call and no query happened. Zero usage is the
            # truth here, not the missing-usage fault warned about below, and
            # an empty query list keeps trace-based search counts honest.
            try:
                generation.update(
                    output=str(llm_response),
                    usage_details={"input": 0, "output": 0, "total": 0},
                    cost_details={"total_cost": 0.0},
                    metadata={"research": "reused", "search": {"queries": [], "sources": []}},
                )
                generation.end()
            except Exception as e:
                logger.warning("langfuse_model_response_error", error=str(e), error_type=type(e).__name__)
            self._generations.pop(key, None)
            self._models.pop(key, None)
            return None

        try:
            usage = self._extract_token_usage(llm_response)
            model_name = self._models.get(key, "")

            # Search receipts go on the generation's metadata in both branches
            # below: they do not depend on token usage, and a response without
            # usage_metadata still needs them.
            search_metadata = (
                {
                    "search": {
                        "queries": list(search.queries),
                        "sources": [
                            {"title": s.title, "uri": s.uri} for s in search.sources
                        ],
                    }
                }
                if search is not None
                else {"search": None}
            )
            retry = search_retry_status(llm_response)
            if retry:
                search_metadata["search_retry"] = retry

            # Explicit None check: _extract_token_usage never returns an
            # all-zero TokenUsage, and a dataclass instance is always truthy,
            # so `if usage:` would mask a missing-usage response.
            if usage is not None:
                # Plain += is safe across branches: asyncio is single-threaded
                # and these statements contain no `await`.
                self._token_usage.input_tokens += usage.input_tokens
                self._token_usage.output_tokens += usage.output_tokens
                self._token_usage.total_tokens += usage.total_tokens

                pricing = _pricing_for(model_name)
                cost = _calculate_cost(usage.input_tokens, usage.output_tokens, model_name)
                cost_fields: dict[str, Any] = {}
                if cost is None:
                    # Every use, not once: a missing row is a fix-the-table
                    # signal, and Langfuse shows no cost rather than a guess.
                    self._cost_unknown = True
                    logger.warning("langfuse_model_unpriced", model=model_name, branch=key)
                else:
                    self._total_cost_usd += cost
                    cost_fields["cost_details"] = {"total_cost": cost}
                generation.update(
                    output=str(llm_response),
                    usage_details={
                        "input": usage.input_tokens,
                        "output": usage.output_tokens,
                        "total": usage.total_tokens,
                    },
                    **cost_fields,
                    metadata={
                        "model_pricing": (
                            {"input_per_1m": pricing[0], "output_per_1m": pricing[1]}
                            if pricing is not None
                            else None
                        ),
                        "cost_unknown": cost is None,
                        **search_metadata,
                    },
                )
                logger.debug(
                    "langfuse_model_response",
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cost_usd=cost,
                    branch=key,
                )
            else:
                # The response carried no recognizable usage_metadata. After
                # an SDK/ADK upgrade this warning is the first sign that cost
                # tracking has zeroed out. Never raises.
                logger.warning(
                    "langfuse_token_usage_missing",
                    model=model_name,
                    branch=key,
                    response_type=type(llm_response).__name__,
                )
                generation.update(metadata=search_metadata)

            generation.end()
            self._generations.pop(key, None)
            self._models.pop(key, None)
        except Exception as e:
            logger.warning("langfuse_model_response_error", error=str(e), error_type=type(e).__name__)

        return None

    def _log_search_grounding(
        self, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[SearchMetadata]:
        """Log whether this response was actually search-grounded.

        Emits exactly one of two events per model response:
          * ``search_grounding_captured`` — the model ran ``google_search``;
            carries query/source counts and the distinct source hosts.
          * ``search_grounding_absent`` — no grounding metadata came back.

        The absent case is the point of this method: a researcher prompt tells
        the model to search, but a researcher that answers from memory looks
        the same as one that searched. It is logged at INFO, not WARNING,
        because every formatter agent has no tools (ADK forbids tools plus
        output_schema on one agent), so absence is expected for about half of
        all calls. Filter by agent name to read it.

        Logs counts and hosts only, never the query strings: queries embed the
        user-supplied book title, and ``common/logging.py`` forwards INFO logs
        to Sentry against an allowlist that excludes user content.
        """
        agent_name = getattr(callback_context, "agent_name", None)
        if not agent_name:
            # The name is a ledger key, so a missing one is logged and
            # recorded as UNKNOWN_AGENT (storyland-ai-private#34).
            logger.warning("search_ledger_agent_name_missing")
            agent_name = UNKNOWN_AGENT
        search = extract_search_metadata(llm_response)
        # Ledger first, and unconditionally: WorkflowExecutor.discover() reads
        # it to decide which discovery payloads may support a grounded claim.
        self._agents_seen.add(agent_name)
        if search is not None:
            self._agents_searched.add(agent_name)
        if search is None:
            logger.info("search_grounding_absent", agent=agent_name)
            return None
        if is_reused_research(llm_response):
            # Its own event, so counting "captured" still counts live searches.
            logger.info("search_grounding_reused", agent=agent_name)
            return search
        logger.info(
            "search_grounding_captured",
            agent=agent_name,
            query_count=len(search.queries),
            source_count=len(search.sources),
            source_hosts=",".join(search.hosts()),
        )
        return search

    def unsearched_agents(self, candidates: "Iterable[str]") -> frozenset:
        """Which of ``candidates`` ran on this plugin but never searched.

        An agent that never ran is not reported: a workflow that never reached
        an agent (an early error, a flow without that agent) must not trigger
        the fail-closed path. Only an agent that produced responses, none with
        search receipts, is reported.

        Works with the plugin disabled, because the ledger is filled before
        the Langfuse gate.
        """
        return frozenset(
            name
            for name in candidates
            if name in self._agents_seen and name not in self._agents_searched
        )

    def searched_agents(self, candidates: "Iterable[str]") -> frozenset:
        """Which of ``candidates`` were observed calling google_search.

        Use this for a "N of 4 researchers were grounded" number. Do not
        derive that count as ``total - len(unsearched_agents(...))``:
        ``unsearched_agents`` omits an agent that never ran, so an empty or
        partial ledger would report unobserved researchers as grounded.

        Membership means a receipt was seen, never inferred from an absence.
        Works with the plugin disabled, like the rest of the ledger.
        """
        return frozenset(name for name in candidates if name in self._agents_searched)

    def observed_any(self, candidates: "Iterable[str]") -> bool:
        """Did the ledger see any of ``candidates`` produce a model response?

        ``unsearched_agents`` is silent when it saw nothing. On a path where
        the agents always run, "saw nothing" means the observation broke, and
        this lets the caller tell the two apart.
        """
        return any(name in self._agents_seen for name in candidates)

    def _extract_token_usage(self, response: LlmResponse) -> Optional[TokenUsage]:
        """
        Extract token counts from Gemini API response.

        Gemini responses include usage_metadata with:
        - prompt_token_count (input tokens)
        - candidates_token_count (output tokens)
        - total_token_count

        Args:
            response: Gemini API response object

        Returns:
            TokenUsage, or None if usage is absent or all counts are zero.
            LlmResponse is pydantic, so ``usage_metadata`` is a declared field
            and ``hasattr`` is always true even when the value is None. A real
            generation is never 0/0/0 (the prompt alone costs tokens), so
            all-zero becomes None and the caller warns about missing usage.
        """
        try:
            usage = None
            metadata = getattr(response, 'usage_metadata', None)
            if metadata is not None:
                usage = TokenUsage(
                    input_tokens=getattr(metadata, 'prompt_token_count', 0) or 0,
                    output_tokens=getattr(metadata, 'candidates_token_count', 0) or 0,
                    total_tokens=getattr(metadata, 'total_token_count', 0) or 0,
                )
            elif isinstance(response, dict) and response.get('usage_metadata'):
                md = response['usage_metadata']
                usage = TokenUsage(
                    input_tokens=md.get('prompt_token_count') or 0,
                    output_tokens=md.get('candidates_token_count') or 0,
                    total_tokens=md.get('total_token_count') or 0,
                )

            if usage is None or (
                usage.input_tokens == 0
                and usage.output_tokens == 0
                and usage.total_tokens == 0
            ):
                return None
            return usage
        except Exception as e:
            logger.debug("token_usage_extraction_failed", error=str(e))
            return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> Optional[dict]:
        """Track tool execution start."""
        if not self.enabled or not self.client or not self._current_trace:
            return None

        try:
            tool_name = getattr(tool, 'name', 'unknown_tool')
            key = self._branch_key(tool_context)
            stack = self._agent_stacks.get(key) or []
            parent = stack[-1][1] if stack else self._current_trace
            self._spans[key] = parent.start_observation(
                as_type="span",
                name=f"tool_{tool_name}",
                metadata={
                    "tool_type": "adk_tool",
                    "tool_name": tool_name,
                    "tool_args": str(tool_args),
                },
            )
            logger.debug("langfuse_tool_start", tool=tool_name, branch=key)
        except Exception as e:
            logger.warning("langfuse_tool_start_error", error=str(e), error_type=type(e).__name__)

        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict,
    ) -> Optional[dict]:
        """Track tool execution completion."""
        key = self._branch_key(tool_context)
        span = self._spans.get(key)
        if not self.enabled or not self.client or not span:
            return None

        try:
            tool_name = getattr(tool, 'name', 'unknown_tool')
            span.update(output=str(result))
            span.end()
            self._spans.pop(key, None)
            logger.debug("langfuse_tool_complete", tool=tool_name, branch=key)
        except Exception as e:
            logger.warning("langfuse_tool_complete_error", error=str(e), error_type=type(e).__name__)

        return None

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Any
    ) -> None:
        """Remember the run's answer so after_run can set it as trace output."""
        if not self.enabled or not self.client or not self._current_trace:
            return None

        try:
            if not event.is_final_response():
                return None
            content = getattr(event, "content", None)
            parts = getattr(content, "parts", None) or []
            texts = [t for t in (getattr(p, "text", None) for p in parts) if t]
            if texts:
                self._final_response_text = "".join(texts)
        except Exception as e:
            logger.warning("langfuse_event_error", error=str(e), error_type=type(e).__name__)

        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        """Finalize trace when invocation completes."""
        if not self.enabled or not self.client or not self._current_trace:
            return

        try:
            # The root observation carries the run's I/O (Langfuse v4 has no
            # trace-level I/O). The status blob is the fallback when the run
            # produced no final-response text, so the root never renders blank.
            self._current_trace.update(
                output=self._final_response_text
                if self._final_response_text is not None
                else {"status": "completed"},
                metadata={
                    "total_input_tokens": self._token_usage.input_tokens,
                    "total_output_tokens": self._token_usage.output_tokens,
                    "total_cost_usd": self._total_cost_usd,
                    "cost_unknown": self._cost_unknown,
                },
            )
            self._score_control_chars()
            self._current_trace.end()
            logger.info(
                "langfuse_invocation_complete",
                input_tokens=self._token_usage.input_tokens,
                output_tokens=self._token_usage.output_tokens,
                cost_usd=self._total_cost_usd,
            )
            self._current_trace = None
        except Exception as e:
            logger.warning("langfuse_finalize_error", error=str(e), error_type=type(e).__name__)
        finally:
            self._final_response_text = None
            if self._propagation_cm:
                self._propagation_cm.__exit__(None, None, None)
                self._propagation_cm = None

    def _score_control_chars(self) -> None:
        """ai-private#99: mark a trace whose final answer held control characters.

        Read from the model's raw text, before ``core.extraction`` removes them,
        so Langfuse shows how often the model writes them. A score only when
        there is one, so a filter on ``control_chars_in_output`` finds them all.
        """
        found = count_control_chars(self._final_response_text or "")
        if not found:
            return
        try:
            self.client.create_score(
                name="control_chars_in_output",
                value=found,
                trace_id=self._current_trace.trace_id,
                data_type="NUMERIC",
            )
        except Exception as e:  # noqa: BLE001 - a score must never break the run
            logger.warning("langfuse_score_error", error=str(e), error_type=type(e).__name__)

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
        """Finalize the trace when the run raises.

        ADK runs after_run_callback only when the run succeeded; on an
        unhandled error it calls this hook instead. The hook must end the root
        span and exit the propagate_attributes context, because the composer
        truncation retry (core/executor.py compose()) reuses this plugin.
        Records the error type only: exception messages can carry user text.
        """
        if not self.enabled or not self.client or not self._current_trace:
            return

        error_type = type(error).__name__
        try:
            self._current_trace.update(
                output={"status": "error", "error_type": error_type},
                level="ERROR",
                status_message=error_type,
                metadata={
                    "total_input_tokens": self._token_usage.input_tokens,
                    "total_output_tokens": self._token_usage.output_tokens,
                    "total_cost_usd": self._total_cost_usd,
                    "cost_unknown": self._cost_unknown,
                },
            )
            self._current_trace.end()
        except Exception as e:
            logger.warning("langfuse_finalize_error", error=str(e), error_type=type(e).__name__)
        finally:
            self._current_trace = None
            self._final_response_text = None
            if self._propagation_cm:
                self._propagation_cm.__exit__(None, None, None)
                self._propagation_cm = None

    def get_session_stats(self) -> dict[str, Any]:
        """
        Get current session token usage statistics.

        Returns:
            Dictionary with token counts and cost
        """
        return {
            "input_tokens": self._token_usage.input_tokens,
            "output_tokens": self._token_usage.output_tokens,
            "total_tokens": self._token_usage.total_tokens,
            "cost_usd": self._total_cost_usd,
            "cost_unknown": self._cost_unknown,
        }

    def reset_stats(self) -> None:
        """Reset token usage statistics."""
        self._token_usage = TokenUsage()
        self._total_cost_usd = 0.0
        self._cost_unknown = False
        self._final_response_text = None

    async def flush(self) -> None:
        """Flush pending Langfuse events."""
        if self.client:
            try:
                await asyncio.to_thread(self.client.flush)
                logger.debug("langfuse_flushed")
            except Exception as e:
                logger.warning("langfuse_flush_error", error=str(e), error_type=type(e).__name__)

    async def close(self) -> None:
        """Close plugin and flush events."""
        await self.flush()

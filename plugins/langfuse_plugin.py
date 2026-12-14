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
from common import trace_backends
from common.logging import get_logger
from common.search_grounding import SearchMetadata, extract_search_metadata
from agents.prompts import CURRENT_PROMPT_VERSION, prompt_content_hash
from agents.work_prompts import is_screen_kind, screen_prompt_hash
from common.request_source import STATE_KEY as REQUEST_SOURCE_STATE_KEY, RequestSource
from models.work import DEFAULT_WORK_KIND

logger = get_logger(__name__)

#: storyland-ai-private#34: stands in for an agent whose name could not be read
#: in the search-grounding ledger. It is not a valid ADK agent name (those are
#: Python identifiers), so it can never match a real researcher passed to
#: ``unsearched_agents`` / ``searched_agents`` / ``observed_any``, unlike the
#: old ``"unknown"``, which a real agent may be named.
UNKNOWN_AGENT = "<unknown agent>"

try:
    from langfuse import Langfuse, propagate_attributes
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


# Gemini standard (non-batch) text-input pricing per 1M tokens.
# Source: https://ai.google.dev/gemini-api/docs/pricing (3.1 and 2.5 rows
# re-read 2026-10-22). The page lists stable ids only, so a `-preview` id
# (prod serves gemini-3.1-flash-lite-preview) takes its stable row's rate
# through the substring match below. The 2.x/1.5 rows price historical traces.
_GEMINI_PRICING: dict[str, tuple[float, float]] = {
    # (input_per_1m, output_per_1m)
    "gemini-3.1-flash-lite": (0.25, 1.50),
    # Candidates for DISCOVERY_RESEARCH_MODEL_NAME (ai-private#110), read
    # 2026-12-08. Pro is the <=200k-prompt tier ($4/$18 above it; our
    # researcher prompts are far below 200k). 3.8 Flash rises to $1.50/$7.50
    # on 2027-01-01: update this row then.
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


def _pricing_for(model_name: str) -> Optional[tuple[float, float]]:
    """Return (input_per_1m, output_per_1m) for the given model name.

    None when no row matches: an unpriced model's cost is unknown, never
    another model's rate (ai-private#37: the old 2.5-flash fallback priced
    prod at the wrong rate and rendered exactly like a real number).
    """
    if not model_name:
        return None
    lower = model_name.lower()
    # MYS-398 follow-up: match longest key first. `_GEMINI_PRICING` is
    # keyed by substring ("key in lower"), and "gemini-2.5-flash" is
    # itself a substring of "gemini-2.5-flash-lite" -- checking keys in
    # plain insertion order let the shorter, wrong entry match first, so
    # every flash-lite call was silently priced at the plain-flash rate
    # (pre-existing, caught by the MYS-398 concurrency test asserting two
    # different flash variants' costs side by side for the first time).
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
            root_name: Trace-name identity for the run's root workflow. Under
                Runner(node=...) ADK 2.5 builds InvocationContext with
                agent=None (and node_path=None at user-message time), so the
                plugin cannot recover the root identity from the context —
                the caller that builds the Runner KNOWS the workflow and
                injects its name here (see WorkflowExecutor._build_runner).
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
        # MYS-398: discovery's parallel_discovery ParallelAgent runs three
        # sub-agent branches (city/landmark/author pipelines) concurrently
        # against this ONE plugin instance (core/executor.py creates one
        # LangfusePlugin per workflow *run*, not per sub-agent). The fields
        # below used to be shared scalars/a single LIFO list, so an
        # interleaved before_model/after_model pair from one branch could
        # overwrite or pop state that belonged to a different, still-open
        # branch -- see _branch_key() for how they're now scoped per branch.
        self._generations: dict[str, Any] = {}  # branch key -> open generation observation
        self._models: dict[str, str] = {}  # branch key -> model name of the open generation
        self._agent_stacks: dict[str, list] = {}  # branch key -> that branch's own LIFO agent stack
        self._spans: dict[str, Any] = {}  # branch key -> open tool span
        self._propagation_cm = None
        # Per-run search-receipt ledger (MYS-816). Keyed by AGENT name, not
        # branch: the question it answers ("did the city researcher search?")
        # is about the agent, and one agent may make several model calls.
        # ANY call carrying receipts means that agent searched -- a follow-up
        # turn that merely formats an earlier search result reports no
        # receipts of its own and must not retract the first one.
        #
        # Deliberately NOT gated on self.enabled: these sets feed the
        # fail-closed guard in WorkflowExecutor.discover(), so a deploy
        # without Langfuse credentials must still get the protection. See
        # _log_search_grounding, which populates them before the enabled gate.
        self._agents_seen: set[str] = set()
        self._agents_searched: set[str] = set()
        # Last final-response event text, used as the trace's output. A plain
        # scalar is correct here even under ParallelAgent: unlike the
        # before_model/after_model pairs above, events are consumed one at a
        # time off the Runner's single event stream, so there is no
        # interleaving to scope per branch. "Last event whose
        # is_final_response() is true" is the same rule core/run_harness.py
        # already uses to pick a run's answer.
        self._final_response_text: Optional[str] = None

        # TRACE_BACKENDS (common/trace_backends.py): start Arize / Datadog if
        # chosen, and skip the Langfuse client when Langfuse is not. The
        # stats and the search ledger above keep working either way.
        trace_backends.setup_tracing()
        try:
            chosen = trace_backends.trace_backends()
        except ValueError:
            chosen = frozenset({trace_backends.LANGFUSE})  # a typo must not silently drop today's traces
        langfuse_chosen = trace_backends.LANGFUSE in chosen
        # Arize labels its OpenInference spans with this run's session, prompt
        # version and tags (common/tracing_arize.run_attributes), whether or
        # not Langfuse is on. Entered per run, exited in after_run/on_error.
        self._arize_chosen = trace_backends.ARIZE in chosen
        self._arize_attrs_cm = None

        if not LANGFUSE_AVAILABLE:
            logger.info("langfuse_unavailable", reason="package_not_installed")
            return

        if not langfuse_chosen:
            logger.info("langfuse_disabled", reason="trace_backends")
            self.enabled = False
        elif secret_key and public_key:
            try:
                client_kwargs: dict[str, Any] = {}
                if self._arize_chosen:
                    # With Arize on, OpenInference replaces ADK's spans; keep
                    # Langfuse to the gen_ai spans it took before.
                    from common.tracing_arize import langfuse_span_filter

                    client_kwargs["should_export_span"] = langfuse_span_filter
                self.client = Langfuse(
                    secret_key=secret_key,
                    public_key=public_key,
                    host=host,
                    **client_kwargs,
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
        """Trace-name identity for this invocation, explicit-first.

        NOT the getattr(x, 'attr', default) idiom: when
        ``invocation_context.agent`` is None (every Runner(node=...) root on
        ADK 2.5), that idiom silently returns the default — the third
        silent-wrong-answer of its kind in this migration (after the
        usage_metadata declared-field trap). Explicit chain instead: real
        agent name → injected root_name → loud WARNING + 'unknown_agent'.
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
        """Per-concurrent-call key so parallel sub-agent branches never
        share the same generation/agent-stack/span slot (MYS-398).

        ADK's own ParallelAgent already solves this problem for itself:
        every sub-agent gets a private InvocationContext copy carrying a
        unique, stable `branch` string for the sub-agent's entire run (see
        google.adk.agents.parallel_agent._create_branch_ctx_for_sub_agent,
        e.g. "parallel_discovery.city_pipeline"). Nested SequentialAgent
        steps within a branch (research -> format) do not fork a new
        branch, so they safely share one key -- only ParallelAgent forks,
        and this plugin only needs to isolate exactly that boundary.

        ADK 2.x exposes `branch` as a PUBLIC property on Context (and thus
        CallbackContext/ToolContext), which removed the private
        `_invocation_context` coupling this plugin carried on the 1.x line
        (the coupling that motivated the old `<2` pin). The private
        attribute is kept as a fallback only for defense in depth. Falls
        back to a constant key when `branch` is unset (sequential-only
        paths) -- a single shared key is exactly what non-parallel
        invocations already had, and correct for them since there's never
        more than one in-flight generation there.
        """
        branch = getattr(callback_context, "branch", None)
        if branch is None:
            try:
                branch = callback_context._invocation_context.branch
            except AttributeError:
                branch = None
        return branch or "_root"

    def _run_labels(
        self, invocation_context: InvocationContext
    ) -> tuple[dict[str, Any], list[str]]:
        """The metadata and tags every trace of this run carries.

        Prompt identity on every production trace, so traces can be
        filtered/compared by prompt. The hash distinguishes an in-place vN.json
        edit from the published vN (MYS-462); prompts stay in git, this only
        labels which set produced the trace. work_kind (ai-private#67) splits
        film/series traces from books; a screen trace also names the overlay
        that shaped its prompts. An MCP-started job (storyland-services#266) is
        also tagged by source, tool and client so it can be filtered and costed
        per tool; a website job has no source and adds nothing here.
        """
        metadata: dict[str, Any] = {
            "prompt_version": self._prompt_version,
            "prompt_hash": self._prompt_hash,
            "work_kind": self._work_kind,
        }
        if self._screen_prompt_hash is not None:
            metadata["screen_prompt_hash"] = self._screen_prompt_hash
        source = self._request_source(invocation_context)
        if source:
            metadata.update(source.langfuse_metadata())
        tags = [f"work_kind:{self._work_kind}"]
        if source:
            tags.extend(source.langfuse_tags())
        return metadata, tags

    def _enter_arize_attributes(self, invocation_context: InvocationContext) -> None:
        """Put this run's labels on its Arize spans (common/tracing_arize)."""
        self._exit_arize_attributes()  # a run that never finished must not leak
        try:
            from common.tracing_arize import run_attributes

            metadata, tags = self._run_labels(invocation_context)
            cm = run_attributes(
                session_id=invocation_context.session.id if invocation_context.session else None,
                user_id=invocation_context.user_id,
                metadata=metadata,
                tags=tags,
            )
            if cm is not None:
                cm.__enter__()
                self._arize_attrs_cm = cm
        except Exception as e:
            logger.warning("arize_run_attributes_error", error=str(e), error_type=type(e).__name__)

    def _exit_arize_attributes(self) -> None:
        cm, self._arize_attrs_cm = self._arize_attrs_cm, None
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception as e:  # a context reset from another task, etc.
                logger.debug("arize_run_attributes_exit_error", error=str(e))

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> Optional[types.Content]:
        """Log user message and create trace."""
        if self._arize_chosen:
            self._enter_arize_attributes(invocation_context)
        if not self.enabled or not self.client:
            return None

        try:
            agent_name = self._resolve_root_name(invocation_context)
            user_id = invocation_context.user_id
            session_id = invocation_context.session.id if invocation_context.session else None
            metadata, tags = self._run_labels(invocation_context)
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

        # Search receipts are logged BEFORE the Langfuse gate below, and
        # deliberately so: "did this researcher actually search?" is a
        # correctness question about the product, not a tracing nicety, and
        # it must stay answerable on a deploy with no Langfuse credentials
        # (the plugin disables itself there but ADK still calls this hook).
        search = self._log_search_grounding(callback_context, llm_response)

        if not self.enabled or not self.client or not generation:
            return None

        try:
            usage = self._extract_token_usage(llm_response)
            model_name = self._models.get(key, "")

            # Search receipts ride on the generation's metadata in BOTH
            # branches below. They are independent of token usage, and a
            # response missing usage_metadata is exactly when we most want to
            # know whether it was a grounded call — so this must not live
            # inside the usage branch.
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

            # Explicit None check: _extract_token_usage never returns an
            # all-zero TokenUsage, and a dataclass instance is always truthy,
            # so `if usage:` would mask a missing-usage response.
            if usage is not None:
                # Update running totals. Plain += on dataclass fields/floats
                # is safe to share across branches: asyncio is single-
                # threaded and these statements contain no `await`, so each
                # increment runs to completion without interleaving with
                # another branch's increment.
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
                # A None here means the response carried no recognizable
                # usage_metadata — after an SDK/ADK upgrade that's the first
                # (and previously ONLY silent) sign that cost tracking has
                # zeroed out. Loud by design; never raises.
                logger.warning(
                    "langfuse_token_usage_missing",
                    model=model_name,
                    branch=key,
                    response_type=type(llm_response).__name__,
                )
                # Still record the search receipts: a usage-less response is
                # the case where the trace is otherwise emptiest.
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

        The absent case is the point of this method. Researcher prompts
        instruct the model to search ("You MUST call google_search at least
        once"), but an instruction is not a guarantee, and a researcher that
        answers from memory is otherwise indistinguishable from one that
        searched. It is logged at INFO, not WARNING: every formatter agent is
        tool-less by design (ADK forbids tools + output_schema on one agent),
        so absence is expected for roughly half of all calls and a warning
        would be noise. Filter by agent name to read it.

        Counts and hosts only — never the query strings. Queries embed the
        user-supplied book title, and ``common/logging.py`` forwards INFO logs
        to Sentry against an allowlist that deliberately excludes user content.
        """
        agent_name = getattr(callback_context, "agent_name", None)
        if not agent_name:
            # storyland-ai-private#34: this name is a key in the ledger that
            # WorkflowExecutor.discover() reads to decide which payloads may
            # support a grounded claim. A missing name is logged and recorded
            # as UNKNOWN_AGENT, which no real agent can be called.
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

        Deliberately three-valued rather than a bare "did it search" boolean:
        an agent that never ran at all is NOT reported as unsearched. Absence
        of evidence is not evidence of absence — a workflow that never reached
        an agent (an early error, a flow that has no such agent) must leave
        downstream behaviour exactly as it was, not trigger the fail-closed
        path. Only an agent we actually observed producing responses, none of
        which carried search receipts, is reported here.

        Works with the plugin disabled: the ledger is populated before the
        Langfuse gate, so the guard survives a deploy with no credentials.
        """
        return frozenset(
            name
            for name in candidates
            if name in self._agents_seen and name not in self._agents_searched
        )

    def searched_agents(self, candidates: "Iterable[str]") -> frozenset:
        """Which of ``candidates`` were POSITIVELY observed calling google_search.

        The affirmative statement of grounding, and the only honest basis for a
        "N of 4 researchers were grounded" number. Deriving that count as
        ``total - len(unsearched_agents(...))`` is wrong for the same reason
        ``observed_any`` exists: ``unsearched_agents`` deliberately omits an
        agent that never ran, so an EMPTY ledger — the broken-observation-seam
        state — subtracts nothing and reports every researcher as grounded. A
        partial ledger inflates the number the same way, just less visibly.

        ``_agents_searched`` is only ever written after ``_agents_seen`` in
        ``_log_search_grounding``, so this set is a subset of the observed
        ones: membership here means a receipt was actually seen, never
        inferred from an absence.

        Works with the plugin disabled, like the rest of the ledger.
        """
        return frozenset(name for name in candidates if name in self._agents_searched)

    def observed_any(self, candidates: "Iterable[str]") -> bool:
        """Did the ledger see ANY of ``candidates`` produce a model response?

        The positive half of ``unsearched_agents``. That method is correctly
        silent when it saw nothing, but on a path where the agents run by
        construction, "saw nothing" means the observation broke rather than
        that everything was fine — and the caller needs to be able to say so
        out loud. Reads the same ledger, so it is true exactly when at least
        one candidate was observed.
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
            TokenUsage object, or None if usage is absent OR carries no
            counts. LlmResponse is pydantic, so ``usage_metadata`` is a
            declared field and ``hasattr`` is ALWAYS true — when the value is
            None, ``getattr(None, ..., 0)`` used to fabricate a truthy
            TokenUsage(0, 0, 0) that sailed through the ``if usage`` success
            branch and recorded a zero-cost generation without ever firing
            the missing-usage warning. A real generation can never be 0/0/0
            (the prompt alone costs tokens), so all-zero is normalized to
            None here and the caller's warning path owns it.
        """
        try:
            usage = None
            # Try the usage_metadata attribute (guarding the None value the
            # declared-field hasattr check can't catch).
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
        self._exit_arize_attributes()
        if not self.enabled or not self.client or not self._current_trace:
            return

        try:
            # The root observation carries the run's overall I/O: Langfuse v4 is
            # observations-first and trace-level I/O is gone. Falls back to the
            # status blob only when the run produced no final-response text, so
            # the root never renders blank.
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

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
        """Finalize the trace when the run raises.

        ADK runs after_run_callback only when the run succeeded; on an
        unhandled error it calls this hook instead (runners._notify_run_error).
        Without it the failed invocation's root span was never ended and its
        propagate_attributes context never exited, and the composer truncation
        retry (core/executor.py compose()) reuses this plugin, so the retry's
        on_user_message_callback overwrote both. Records the error TYPE only:
        exception messages can carry user text.
        """
        self._exit_arize_attributes()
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

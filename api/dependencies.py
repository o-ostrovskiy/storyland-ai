"""
Application state and dependency injection.

Holds the WorkflowExecutor (core SDK) initialized at startup and
available to all request handlers via get_app_state().
"""

import hmac
from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException, Request

from common.config import Config, load_config
from common.logging import configure_logging, get_logger
from core.cache import build_place_to_book_cache
from core.executor import WorkflowExecutor
from common.request_source import MCP_SOURCE, RequestSource
from core.place_stories import PlaceStoryResolver
from core.place_to_book import PLACE_TO_BOOK_MAX_ENTRIES, PLACE_TO_BOOK_TTL_SECONDS, PlaceToBookResolver
from core.types import ExecutorConfig
from api.ratelimit import InFlightLimiter, SlidingWindowRateLimiter


@dataclass
class AppState:
    """Shared application state initialized at startup."""

    config: Config
    executor: WorkflowExecutor
    rate_limiter: SlidingWindowRateLimiter
    inflight_limiter: InFlightLimiter


_app_state: Optional[AppState] = None
_place_to_book_resolver: Optional[PlaceToBookResolver] = None


async def initialize() -> AppState:
    """Initialize application state with WorkflowExecutor."""
    global _app_state

    config = load_config()
    configure_logging(
        level=config.log_level, enable_adk_debug=config.enable_adk_debug
    )
    logger = get_logger("storyland.api")

    executor_config = ExecutorConfig.from_config(config)
    executor = WorkflowExecutor(executor_config)

    rate_limiter = SlidingWindowRateLimiter(
        max_requests=config.rate_limit_requests,
        window_seconds=config.rate_limit_window_seconds,
    )
    inflight_limiter = InFlightLimiter(max_in_flight=config.max_inflight_requests)

    _app_state = AppState(
        config=config,
        executor=executor,
        rate_limiter=rate_limiter,
        inflight_limiter=inflight_limiter,
    )

    # Log the effective cache config at boot, and warn if the cache is off,
    # so a dropped or wrong setting shows in prod logs.
    logger.info(
        "cache_config_effective",
        enabled=config.cache_enabled,
        ttl_seconds=config.cache_ttl_seconds,
        max_entries=config.cache_max_entries,
        backend=config.cache_backend,
        research_store=executor_config.research_store_enabled,
        cache_dir=config.cache_dir if config.cache_backend == "disk" else None,
    )
    if not config.cache_enabled:
        logger.warning(
            "cache_disabled",
            detail=(
                "Discovery result cache is DISABLED (CACHE_ENABLED=false): "
                "every discover re-pays live Gemini cost. "
                "Unset CACHE_ENABLED to fall back to on."
            ),
        )

    # Log the effective gateway auth config at boot. An empty
    # INTERNAL_API_SECRET disables service-to-service auth: every caller is
    # accepted, and X-User-ID is then a forgeable identity.
    gateway_auth_enforced = bool(config.internal_api_secret)
    logger.info(
        "gateway_auth_effective",
        enforced=gateway_auth_enforced,
        required=config.require_gateway_secret,
        environment=config.environment,
    )
    if not gateway_auth_enforced:
        if config.require_gateway_secret:
            # Fail closed: refuse to start rather than serve unauthenticated.
            logger.critical(
                "gateway_auth_misconfigured",
                detail=(
                    "INTERNAL_API_SECRET is empty but REQUIRE_GATEWAY_SECRET=true "
                    "(the default): refusing to start. Set INTERNAL_API_SECRET "
                    "(the backend gateway reads the same variable) or explicitly "
                    "set REQUIRE_GATEWAY_SECRET=false to run standalone (dev only) "
                    "without service-to-service auth."
                ),
                environment=config.environment,
            )
            raise RuntimeError(
                "INTERNAL_API_SECRET is empty but REQUIRE_GATEWAY_SECRET=true. "
                "Refusing to start without service-to-service authentication."
            )
        logger.warning(
            "gateway_auth_disabled",
            detail=(
                "Service-to-service auth is DISABLED (INTERNAL_API_SECRET is empty): "
                "the X-Internal-Secret check accepts EVERY caller, and X-User-ID is "
                "then an unverified, forgeable identity — any caller able to reach "
                "this service can drive Gemini spend and read or mutate any user's "
                "sessions and itineraries. Set INTERNAL_API_SECRET (the backend "
                "gateway reads the same variable), then remove "
                "REQUIRE_GATEWAY_SECRET=false (the default is true) so this state "
                "is fatal instead of merely loud."
            ),
            environment=config.environment,
        )

    logger.info(
        "api_initialized",
        model=config.model_name,
        discovery_research_model=getattr(config, "discovery_research_model_name", None),
        discovery_research_thinking=getattr(config, "discovery_research_thinking_level", None),
    )
    return _app_state


async def shutdown() -> None:
    """Cleanup on application shutdown."""
    global _app_state, _place_to_book_resolver
    if _app_state:
        await _app_state.executor.close()
    _app_state = None
    if _place_to_book_resolver is not None:
        _place_to_book_resolver.close()
    _place_to_book_resolver = None


def get_app_state() -> AppState:
    """Get the initialized application state."""
    if _app_state is None:
        raise RuntimeError("Application not initialized. Call initialize() first.")
    return _app_state


def get_place_to_book_resolver() -> PlaceToBookResolver:
    """Return the process-wide place→book resolver (lazy singleton).

    Reuses the executor's model, so there is no second Gemini client. Its
    cache follows ``CACHE_BACKEND`` (a store of its own under ``cache_dir``
    when that is disk), so answers survive a restart. The resolver keeps its
    own in-memory session service, separate from the discovery/compose
    sessions, and gets the app's Langfuse credentials so this endpoint is
    traced like discover and compose.

    With PLACE_FILMS_ENABLED it is the books' resolver plus films and series
    (``core/place_stories.py``). Without it, the default, films are never
    searched or read.
    """
    global _place_to_book_resolver
    if _place_to_book_resolver is None:
        app_state = get_app_state()
        films = app_state.config.place_films_enabled
        get_logger("storyland.api").info("place_films_effective", enabled=films)
        _place_to_book_resolver = (PlaceStoryResolver if films else PlaceToBookResolver)(
            model=app_state.executor.model,
            cache=build_place_to_book_cache(
                app_state.config,
                ttl_seconds=PLACE_TO_BOOK_TTL_SECONDS,
                max_entries=PLACE_TO_BOOK_MAX_ENTRIES,
            ),
            langfuse_secret_key=app_state.config.langfuse_secret_key,
            langfuse_public_key=app_state.config.langfuse_public_key,
            langfuse_host=app_state.config.langfuse_host,
        )
    return _place_to_book_resolver


def verify_gateway_secret(request: Request) -> None:
    """Require a matching X-Internal-Secret header when the gateway secret is set.

    * secret configured -> the header must match, else HTTP 403.
    * secret empty      -> every caller is accepted. This is a
      misconfiguration: boot logs ``gateway_auth_disabled``, and with
      ``REQUIRE_GATEWAY_SECRET=true`` (the default) the service refuses to
      start (see ``initialize``), so this state needs an explicit
      ``REQUIRE_GATEWAY_SECRET=false``. The check stays permissive here so
      that a misconfigured deploy produces a loud log, not an outage of the
      discovery chain.

    The comparison is constant-time, because ``==`` on a secret leaks its
    prefix length through timing.

    It compares bytes, not ``str``: ``hmac.compare_digest`` raises
    ``TypeError`` on a non-ASCII ``str``, and Starlette decodes header values
    as latin-1, so one byte in 0x80-0xFF from a caller would turn a 403 into
    a 500. Encoding the presented value back to latin-1 recovers the bytes
    from the wire (``errors="replace"`` cannot raise). The configured secret
    is encoded as UTF-8, which is what the backend gateway sends.
    """
    secret = get_app_state().config.internal_api_secret
    if not secret:
        return
    presented = request.headers.get("X-Internal-Secret") or ""
    if not hmac.compare_digest(
        presented.encode("latin-1", "replace"), secret.encode("utf-8")
    ):
        raise HTTPException(status_code=403, detail="Forbidden")


def get_gateway_user_id(
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
) -> str:
    """
    Resolve the authenticated user_id from the trusted X-User-ID header.

    The backend gateway sets X-User-ID only after it has validated the
    caller's JWT, so this service trusts X-User-ID and nothing else. It does
    not read the raw Authorization JWT: it cannot verify the signature, and a
    forged token could then impersonate any user (sessions and itineraries
    are scoped by user_id).

    Resolution:
    1. X-User-ID present                          -> that user_id.
    2. Absent + ALLOW_DEV_USER=true (local dev)   -> shared 'dev_user'.
    3. Absent otherwise                           -> HTTP 403, whether or not
       INTERNAL_API_SECRET is set.
    """
    if x_user_id:
        return x_user_id
    if get_app_state().config.allow_dev_user:
        return "dev_user"
    raise HTTPException(status_code=403, detail="X-User-ID header is required")


def get_request_source(
    x_request_source: str | None = Header(default=None, alias="X-Request-Source"),
    x_mcp_tool: str | None = Header(default=None, alias="X-MCP-Tool"),
    x_mcp_client: str | None = Header(default=None, alias="X-MCP-Client"),
    x_mcp_client_version: str | None = Header(default=None, alias="X-MCP-Client-Version"),
    x_mcp_session: str | None = Header(default=None, alias="X-MCP-Session"),
) -> RequestSource | None:
    """The run's source for Langfuse tags (storyland-services#266), or None.

    Only the gateway's MCP server sends these headers; a website call gets
    None. The headers are trusted as far as X-User-ID (the gateway-secret
    check) and only as labels: nothing here grants or scopes access. Any
    other X-Request-Source value is ignored.
    """
    if (x_request_source or "").strip().lower() != MCP_SOURCE:
        return None
    return RequestSource.mcp(x_mcp_tool, x_mcp_client, x_mcp_client_version, x_mcp_session)


def _rate_limit_key(request: Request, x_user_id: str | None) -> str:
    """Identify the caller for rate limiting: user id when known, else client IP."""
    if x_user_id:
        return f"user:{x_user_id}"
    client = request.client
    return f"ip:{client.host}" if client else "ip:unknown"


def enforce_rate_limit(
    request: Request,
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
) -> None:
    """Per-identity request-rate cap on the expensive endpoints.

    No-op unless RATE_LIMIT_REQUESTS is configured (> 0). Raises HTTP 429 with a
    Retry-After hint when a user/IP exceeds its window budget.
    """
    limiter = get_app_state().rate_limiter
    if not limiter.enabled:
        return
    if not limiter.allow(_rate_limit_key(request, x_user_id)):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please slow down and retry shortly.",
            headers={"Retry-After": str(get_app_state().config.rate_limit_window_seconds)},
        )


async def limit_inflight():
    """Bounded concurrency guard for one expensive request.

    No-op unless MAX_INFLIGHT_REQUESTS is configured (> 0). Holds a slot for
    the whole request, SSE streaming included, and returns HTTP 503 when the
    box is at capacity instead of queueing work onto the single loop.
    """
    limiter = get_app_state().inflight_limiter
    if not limiter.try_acquire():
        raise HTTPException(
            status_code=503,
            detail="Server is busy processing other requests. Please retry shortly.",
            headers={"Retry-After": "5"},
        )
    try:
        yield
    finally:
        limiter.release()

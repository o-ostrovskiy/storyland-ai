"""
Configuration management for StoryLand AI.

All configuration is loaded from environment variables. A few are required;
the rest have defaults in ``load_config``.
"""

import os
from typing import Optional

# Default model when MODEL_NAME is unset, so a deploy without the variable
# still boots. gemini-3.1-flash-lite is the stable lite tier ($0.25/$1.50 per
# 1M tokens).
DEFAULT_MODEL_NAME = "gemini-3.1-flash-lite"

# Output-token ceiling for the trip composer (ai-private#33). 65,536 is
# gemini-3.1-flash-lite's documented output token limit, so stating it changes
# neither behavior nor cost. It is explicit so that a length finish against it
# is detected (agents/composer_truncation.py). Do not raise it past the
# model's maximum: the API rejects that request.
COMPOSER_MAX_OUTPUT_TOKENS = 65_536
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Application configuration - all values from environment."""

    google_api_key: str
    database_url: Optional[str]
    use_database: bool
    session_max_events: int
    max_context_tokens: int
    model_name: str
    # Model for the two place-search researchers in Discovery
    # (city_researcher, landmark_researcher; ai-private#110). Equal to
    # model_name unless DISCOVERY_RESEARCH_MODEL_NAME is set. Every other
    # agent keeps model_name.
    discovery_research_model_name: str
    # Thinking level for those two researchers ("minimal", "low", "medium",
    # "high"). None sends no thinking config, so the model's own default
    # applies. Validated at boot.
    discovery_research_thinking_level: Optional[str]
    workflow_timeout: int
    agent_timeout: int
    log_level: str
    enable_adk_debug: bool
    langfuse_secret_key: Optional[str]
    langfuse_public_key: Optional[str]
    langfuse_host: Optional[str]
    environment: str
    # Shared service-to-service secret. The backend gateway sends it as the
    # X-Internal-Secret header and reads the same env var. Empty means the
    # gateway check accepts every caller: see require_gateway_secret.
    internal_api_secret: str
    # When true (the default), an empty internal_api_secret stops the boot,
    # because unauthenticated callers could forge X-User-ID and read or change
    # any user's sessions. Running open needs REQUIRE_GATEWAY_SECRET=false
    # (standalone or local dev; .env.example ships it). The switch has no
    # effect when the secret is set.
    require_gateway_secret: bool
    # Local dev only. When ALLOW_DEV_USER=true and no trusted X-User-ID header
    # is present, identity falls back to the shared 'dev_user'. Default false,
    # so other deploys answer 403 instead of putting all callers into one
    # session namespace.
    allow_dev_user: bool
    # Master switch of the Discovery result cache. Default true, so a missing
    # CACHE_ENABLED leaves the cache on; set it to false to disable.
    cache_enabled: bool
    cache_ttl_seconds: int
    cache_max_entries: int
    # "disk" (default) keeps entries in a SQLite store under cache_dir, on a
    # docker volume, so they survive a restart or redeploy; "memory" is the
    # in-process cache. The effective backend is logged at boot.
    cache_backend: str
    cache_dir: str
    # Films and series beside the books of a place (storyland-team-os#78). Default
    # FALSE: a missing PLACE_FILMS_ENABLED searches no film, costs nothing and
    # answers `stories: null`. The gateway has its own switch of the same name.
    place_films_enabled: bool
    # Saved researcher findings and places (ADR #52), under cache_dir/research.
    research_store_enabled: bool
    # Bounded Gemini retry backoff (keeps worst-case schedule < workflow_timeout).
    retry_exp_base: float
    retry_max_delay: float
    retry_attempts: int
    # Book-recommendation floor: minimum recommendations the formatter may
    # return (default 3) so a thin researcher result never forces an invented
    # 5th book. Tunable via REC_MIN_RESULTS.
    rec_min_results: int
    # Load-shedding guards for the expensive discovery chain (api/ratelimit.py).
    # Both are disabled by default (value <= 0).
    rate_limit_requests: int
    rate_limit_window_seconds: int
    max_inflight_requests: int
    # Session retention sweep (services/session_retention.py): evicts
    # discover->compose job sessions older than the TTL and caps the in-memory
    # store size. SESSION_TTL_SECONDS=0 disables the sweep.
    session_ttl_seconds: int
    session_max_entries: int
    session_sweep_interval_seconds: int
    # Correct a region name that is not true of a town in it (ai-private#171).
    region_name_check: bool = True
    # Oldest search whose page link may go on a stop, in days; 0 = none (ai-private#9).
    source_link_max_age_days: int = 30


def _require_env(key: str) -> str:
    """Get required environment variable or raise error."""
    value = os.getenv(key)
    if value is None:
        raise ValueError(f"{key} environment variable is required.")
    return value


def _require_env_int(key: str) -> int:
    """Get required integer environment variable."""
    return int(_require_env(key))


def _require_env_bool(key: str) -> bool:
    """Get required boolean environment variable."""
    return _require_env(key).lower() == "true"


def _env_int(key: str, default: int) -> int:
    """Get optional integer environment variable with a default."""
    value = os.getenv(key)
    if value is None:
        return default
    return int(value)


def _env_float(key: str, default: float) -> float:
    """Get optional float environment variable with a default."""
    value = os.getenv(key)
    if value is None:
        return default
    return float(value)


def _env_bool(key: str, default: bool) -> bool:
    """Get optional boolean environment variable with a default."""
    value = os.getenv(key)
    if value is None:
        return default
    return value.lower() == "true"


THINKING_LEVELS = ("minimal", "low", "medium", "high")


def parse_thinking_level(value: Optional[str]) -> Optional[str]:
    """A thinking level in lower case, None when unset or blank.

    Raises ValueError for any other value, so a typo in the env var stops the
    boot instead of silently running with the model's default thinking.
    Whether a given model accepts a level is the API's call (gemini-3.8-flash
    rejects "minimal" with a 400).
    """
    if value is None or not value.strip():
        return None
    level = value.strip().lower()
    if level not in THINKING_LEVELS:
        raise ValueError(
            f"DISCOVERY_RESEARCH_THINKING_LEVEL must be one of {', '.join(THINKING_LEVELS)}; got {value!r}"
        )
    return level


def load_config() -> Config:
    """
    Load configuration from environment variables.

    Required environment variables (set them in the .env file):
        - GOOGLE_API_KEY: Google API key
        - USE_DATABASE: "true" or "false"
        - SESSION_MAX_EVENTS: Max events in session
        - MAX_CONTEXT_TOKENS: Max tokens for context
        - WORKFLOW_TIMEOUT: Max seconds for workflow
        - AGENT_TIMEOUT: Max seconds per agent
        - LOG_LEVEL: Logging level
        - ENABLE_ADK_DEBUG: Enable DEBUG for ADK loggers

    MODEL_NAME is optional and falls back to DEFAULT_MODEL_NAME.

    Optional variables documented in the README.md configuration table:
    DISCOVERY_RESEARCH_MODEL_NAME, DISCOVERY_RESEARCH_THINKING_LEVEL,
    DATABASE_URL, LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_HOST,
    ENVIRONMENT, INTERNAL_API_SECRET, REQUIRE_GATEWAY_SECRET,
    RESEARCH_STORE_ENABLED, REGION_NAME_CHECK, SOURCE_LINK_MAX_AGE_DAYS.

    Optional variables not in that table:
        - ALLOW_DEV_USER: local dev only; when "true", a request with no
          trusted X-User-ID header resolves to the shared "dev_user".
          (default: false, so production answers 403)
        - CACHE_ENABLED: master switch for the Discovery result cache.
          (default: true)
        - CACHE_TTL_SECONDS: how long a journey (discover + compose), an
          expansion, a local outing or a book recommendation stays cached. A
          prompt change still empties it through the version hash in the key.
          (default: 2592000 = 30 days)
        - CACHE_MAX_ENTRIES: entry cap per cache store, oldest evicted
          first. (default: 5000)
        - CACHE_BACKEND: "disk" (SQLite on a docker volume, survives a
          restart) or "memory" (in-process). (default: disk)
        - CACHE_DIR: directory for the disk backend's store.
          (default: /app/.cache/discovery)
        - RATE_LIMIT_REQUESTS: max requests per window per user/IP on the
          expensive endpoints; 0 disables (default: 0)
        - RATE_LIMIT_WINDOW_SECONDS: rate-limit window length (default: 60)
        - MAX_INFLIGHT_REQUESTS: max concurrent in-flight heavy requests;
          0 disables (default: 0)
        - SESSION_TTL_SECONDS: evict sessions older than this many seconds;
          0 disables the retention sweep (default: 86400 = 24h)
        - SESSION_MAX_ENTRIES: in-memory session count cap, oldest evicted
          first once exceeded (default: 10000)
        - SESSION_SWEEP_INTERVAL_SECONDS: how often the sweep runs
          (default: 300)

    Returns:
        Config object

    Raises:
        ValueError: If any required variable is not set
    """
    model_name = os.environ.get("MODEL_NAME") or DEFAULT_MODEL_NAME
    return Config(
        google_api_key=_require_env("GOOGLE_API_KEY"),
        database_url=os.getenv("DATABASE_URL"),
        use_database=_require_env_bool("USE_DATABASE"),
        session_max_events=_require_env_int("SESSION_MAX_EVENTS"),
        max_context_tokens=_require_env_int("MAX_CONTEXT_TOKENS"),
        model_name=model_name,
        discovery_research_model_name=(
            os.environ.get("DISCOVERY_RESEARCH_MODEL_NAME") or model_name
        ),
        discovery_research_thinking_level=parse_thinking_level(
            os.environ.get("DISCOVERY_RESEARCH_THINKING_LEVEL")
        ),
        workflow_timeout=_require_env_int("WORKFLOW_TIMEOUT"),
        agent_timeout=_require_env_int("AGENT_TIMEOUT"),
        log_level=_require_env("LOG_LEVEL").upper(),
        enable_adk_debug=_require_env_bool("ENABLE_ADK_DEBUG"),
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        langfuse_host=os.getenv("LANGFUSE_HOST"),
        environment=os.getenv("ENVIRONMENT", "local"),
        internal_api_secret=os.getenv("INTERNAL_API_SECRET", ""),
        require_gateway_secret=_env_bool("REQUIRE_GATEWAY_SECRET", True),
        allow_dev_user=_env_bool("ALLOW_DEV_USER", False),
        cache_enabled=_env_bool("CACHE_ENABLED", True),
        cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 2592000),
        cache_max_entries=_env_int("CACHE_MAX_ENTRIES", 5000),
        cache_backend=os.getenv("CACHE_BACKEND", "disk"),
        cache_dir=os.getenv("CACHE_DIR", "/app/.cache/discovery"),
        place_films_enabled=_env_bool("PLACE_FILMS_ENABLED", False),
        research_store_enabled=_env_bool("RESEARCH_STORE_ENABLED", True),
        retry_exp_base=_env_float("RETRY_EXP_BASE", 2.0),
        retry_max_delay=_env_float("RETRY_MAX_DELAY", 12.0),
        retry_attempts=_env_int("RETRY_ATTEMPTS", 4),
        rec_min_results=_env_int("REC_MIN_RESULTS", 3),
        region_name_check=_env_bool("REGION_NAME_CHECK", True),
        source_link_max_age_days=_env_int("SOURCE_LINK_MAX_AGE_DAYS", 30),
        rate_limit_requests=_env_int("RATE_LIMIT_REQUESTS", 0),
        rate_limit_window_seconds=_env_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        max_inflight_requests=_env_int("MAX_INFLIGHT_REQUESTS", 0),
        session_ttl_seconds=_env_int("SESSION_TTL_SECONDS", 86400),
        session_max_entries=_env_int("SESSION_MAX_ENTRIES", 10000),
        session_sweep_interval_seconds=_env_int(
            "SESSION_SWEEP_INTERVAL_SECONDS", 300
        ),
    )


def get_config() -> Config:
    """Get the application configuration."""
    return load_config()

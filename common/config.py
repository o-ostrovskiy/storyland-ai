"""
Configuration management for StoryLand AI.

All configuration loaded from environment variables - no defaults.
"""

import os
from typing import Optional

# Default model when MODEL_NAME is unset. gemini-3.1-flash-lite (stable,
# $0.25/$1.50 per 1M tok): the like-for-like modern replacement for the
# deprecated 2.x-family lite tier, chosen over the pricier 3-flash/3.5-flash
# tiers (PR 4 decision; eval gate validates). Having a CODE default also
# fixes the old boot-crash footgun where a deploy missing MODEL_NAME died
# at startup even though README implied a default existed.
DEFAULT_MODEL_NAME = "gemini-3.1-flash-lite"

# Output-token ceiling for the trip composer (ai-private#33). 65,536 is
# gemini-3.1-flash-lite's documented output token limit
# (ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite), so making it
# explicit changes neither behaviour nor cost: output is billed per token
# generated, and a ceiling the model already had is never reached sooner.
# It exists so the ceiling is a reviewed number rather than an SDK default,
# and so a length finish against it is detected (agents/composer_truncation.py).
# Do not raise it past the model's maximum: the API rejects that request.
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
    # model_name unless DISCOVERY_RESEARCH_MODEL_NAME is set, so an unset var
    # changes nothing. Every other agent keeps model_name.
    discovery_research_model_name: str
    # Thinking level for those same two researchers ("minimal", "low",
    # "medium", "high"; ai-private#110). None (DISCOVERY_RESEARCH_THINKING_LEVEL
    # unset) sends no thinking config, so the model's own default applies, as
    # today. Validated at boot: a typo fails loudly rather than being ignored.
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
    # X-Internal-Secret header, reading the SAME env var (backend
    # app/proxy/client.py), so the two services are only ever both-set or
    # both-empty. Empty means the gateway check accepts every caller — see
    # require_gateway_secret.
    internal_api_secret: str
    # Fail-closed switch for the gateway secret. When true, an EMPTY
    # internal_api_secret is a fatal misconfiguration and the service refuses to
    # start, rather than accepting unauthenticated callers (who may then forge
    # X-User-ID and read/mutate any user's sessions).
    #
    # Default TRUE since 2026-07-19 (July 2026 architecture review): a fresh
    # deploy that never set the secret used to come up open — every caller
    # accepted, X-User-ID a forgeable identity — with only the
    # gateway_auth_disabled boot warning to say so. Running open is now an
    # explicit operator act: set REQUIRE_GATEWAY_SECRET=false (standalone/local
    # dev; .env.example ships that opt-out). Deploys that set
    # INTERNAL_API_SECRET (prod does, in .env.prod) are unaffected — the switch
    # only bites when the secret is empty.
    require_gateway_secret: bool
    # Local-dev only escape hatch. When ALLOW_DEV_USER=true and no trusted
    # X-User-ID header is present, identity falls back to the shared
    # 'dev_user'. Default false so non-local deploys fail closed (403)
    # instead of silently collapsing callers into one session namespace.
    allow_dev_user: bool
    # Result cache for the Discovery chain. cache_enabled is the master
    # switch: default TRUE so a missing/dropped CACHE_ENABLED env var degrades
    # to *on with a sane default*, never silently off (the silent-config-drop
    # correctness bug). Set CACHE_ENABLED=false to deliberately disable.
    cache_enabled: bool
    cache_ttl_seconds: int
    cache_max_entries: int
    # Cache backend for the Discovery result cache. "disk" (default) persists to
    # a SQLite store under cache_dir (mounted on a docker volume) so entries
    # survive restart/redeploy; "memory" is the legacy in-process cache. A
    # missing var defaults to "disk" — the persistent behaviour — and the
    # effective backend is logged at boot.
    cache_backend: str
    cache_dir: str
    # Films and series beside the books of a place (storyland-team-os#78). Default
    # FALSE: a missing PLACE_FILMS_ENABLED searches no film, costs nothing and
    # answers `stories: null`. The gateway has its own switch of the same name.
    place_films_enabled: bool
    # Books that only name the place (ai-private#86). Default FALSE: they are found and
    # saved, and left out of the answer until the gateway and the site know the label.
    place_mentions_enabled: bool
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
    # Both DISABLED by default (value <= 0) so prod behaviour is unchanged until
    # an operator opts in; additive and reversible.
    rate_limit_requests: int
    rate_limit_window_seconds: int
    max_inflight_requests: int
    # Bounded session retention sweep (services/session_retention.py).
    # Periodically evicts discover->compose job sessions older than the TTL and
    # caps the in-memory store size, so RAM (in-memory) / the SQLite sessions
    # table stop growing unbounded on the single box. SESSION_TTL_SECONDS=0
    # disables the sweep (config kill-switch). All additive / reversible.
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

    All variables are required - set them in .env file.

    Required environment variables:
        - GOOGLE_API_KEY: Google API key
        - USE_DATABASE: "true" or "false"
        - SESSION_MAX_EVENTS: Max events in session
        - MAX_CONTEXT_TOKENS: Max tokens for context
        - MODEL_NAME: Model to use
        - WORKFLOW_TIMEOUT: Max seconds for workflow
        - AGENT_TIMEOUT: Max seconds per agent
        - LOG_LEVEL: Logging level
        - ENABLE_ADK_DEBUG: Enable DEBUG for ADK loggers

    Optional:
        - DISCOVERY_RESEARCH_MODEL_NAME: model for the city and landmark
          researchers in Discovery only (ai-private#110). (default: MODEL_NAME)
        - DISCOVERY_RESEARCH_THINKING_LEVEL: thinking level for those two
          researchers only: minimal, low, medium or high. Unset sends no
          thinking config (the model's default). (default: unset)
        - DATABASE_URL: Database connection string
        - LANGFUSE_SECRET_KEY: Langfuse secret key
        - LANGFUSE_PUBLIC_KEY: Langfuse public key
        - LANGFUSE_HOST: Langfuse host URL
        - ENVIRONMENT: deployment environment tag (default: "local")
        - INTERNAL_API_SECRET: shared gateway secret; when empty the gateway
          check accepts every caller (loudly warned at boot). (default: "")
        - REQUIRE_GATEWAY_SECRET: when "true", refuse to start if
          INTERNAL_API_SECRET is empty (fail closed). Default TRUE — secure by
          default; running without service-to-service auth requires an explicit
          "false" (standalone/dev, see .env.example) — see the field comment on
          Config.require_gateway_secret. (default: true)
        - ALLOW_DEV_USER: local-dev only; when "true", a request with no
          trusted X-User-ID header resolves to the shared "dev_user".
          Default false (production fails closed with 403). (default: false)
        - CACHE_ENABLED: master switch for the Discovery result cache;
          a missing var falls back to true (on), never silently off.
          Set "false" to deliberately disable caching. (default: true)
        - CACHE_TTL_SECONDS: how long a journey (discover + compose), an
          expansion, a local outing or a book recommendation stays cached; a prompt change still empties it through the version hash
          in the key. (default: 2592000 = 30 days, Olga 2026-12-10)
        - CACHE_MAX_ENTRIES: entry cap per cache store, oldest evicted
          first. (default: 5000)
        - CACHE_BACKEND: "disk" (persistent SQLite on a docker volume, survives
          restart/redeploy) or "memory" (legacy in-process). (default: disk)
        - CACHE_DIR: directory for the disk backend's store, mounted on a
          docker volume in prod. (default: /app/.cache/discovery)
        - RESEARCH_STORE_ENABLED: save researchers' findings and places under
          CACHE_DIR/research and reuse them when only a writing prompt changed;
          "false" searches live every time. CACHE_ENABLED=false also turns it
          off. (default: true)
        - REGION_NAME_CHECK: replace a region name that puts a town in a state,
          or on a First Nations country, that it is not in with the names of
          the region's own towns; "false" keeps the model's name. (default: true)
        - SOURCE_LINK_MAX_AGE_DAYS: a stop that claims a place in the book links
          the web page behind it when the search is at most this many days old;
          0 adds no links. (default: 30)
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
        place_mentions_enabled=_env_bool("PLACE_MENTIONS_ENABLED", False),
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

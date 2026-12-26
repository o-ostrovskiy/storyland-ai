"""
Configuration types for the core SDK.

Decouples WorkflowExecutor from common.config so the backend can pass
its own configuration without reading from environment variables.
"""

from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Optional

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExecutorConfig:
    """Configuration for WorkflowExecutor.

    The HTTP API layer can build this from common.config.Config.
    A backend can construct it directly from its own config source.
    """

    model_name: str
    google_api_key: str
    # Model for the place-search researchers (city_researcher,
    # landmark_researcher) in Discovery, ai-private#110. None or equal to
    # model_name means they share the one model like every other agent.
    discovery_research_model_name: Optional[str] = None
    # Thinking level for those two researchers only (ai-private#110). None
    # sends no thinking config, so the model's default applies.
    discovery_research_thinking_level: Optional[str] = None
    workflow_timeout: int = 300
    # QA 186 (2026-12-11): check a fresh composition's text against the
    # text-only rewrite's rules (stock words, mirror sentences, unlinked
    # "documented", command or framing openings) and, when one is broken,
    # rewrite the text once with the same stops. Off by default so unit tests
    # stay hermetic; the app turns it on in from_config.
    journey_text_check: bool = False
    database_url: Optional[str] = None
    use_database: bool = False
    langfuse_secret_key: Optional[str] = None
    langfuse_public_key: Optional[str] = None
    langfuse_host: Optional[str] = None
    environment: str = "local"
    # Result cache settings (carried through from common.config.Config).
    # cache_enabled defaults True so an absent value never silently disables
    # caching (matches common.config.Config's CACHE_ENABLED default).
    cache_enabled: bool = True
    # Journeys (discover + compose) are kept 30 days (Olga, 2026-12-10); a
    # prompt change still empties the cache through the version hash in the key.
    cache_ttl_seconds: int = 2592000
    cache_max_entries: int = 5000
    # Cache backend: "memory" (in-process, default for direct/library use and
    # tests) or "disk" (persistent SQLite on a docker volume, survives
    # restart/redeploy). The deployed app sets this to "disk" via CACHE_BACKEND;
    # the dataclass default stays "memory" so unit tests are hermetic.
    cache_backend: str = "memory"
    # On-disk directory for the "disk" backend (mounted on a docker volume in
    # prod). Ignored by the memory backend.
    cache_dir: Optional[str] = None
    # Save each researcher's searched answer and the places it found, and reuse
    # them while the research itself has not changed (ADR #52). Follows
    # cache_backend / cache_dir; what it saves does not expire. Off by default so library
    # use, unit tests and evals search live; the app turns it on in from_config.
    research_store_enabled: bool = False
    # Bounded Gemini retry backoff (parity with the eval runner).
    retry_exp_base: float = 2.0
    retry_max_delay: float = 12.0
    retry_attempts: int = 4
    # Replace a region name that puts a town in a state or on a First Nations
    # country it is not in with the names of the region's own towns (ai-private#171).
    region_name_check: bool = True
    # Put the page behind a saved place on the stop that names it, when the search
    # that found it is at most this old (ai-private#9). 0 turns it off.
    source_link_max_age_days: int = 30
    # Book-recommendation floor (parity with common.config.Config).
    rec_min_results: int = 3

    @classmethod
    def from_config(cls, config) -> "ExecutorConfig":
        """Build from a common.config.Config instance."""
        return cls(
            model_name=config.model_name,
            google_api_key=config.google_api_key,
            discovery_research_model_name=_config_value(
                config, "discovery_research_model_name"
            ),
            discovery_research_thinking_level=_config_value(
                config, "discovery_research_thinking_level"
            ),
            workflow_timeout=config.workflow_timeout,
            journey_text_check=True,
            database_url=config.database_url,
            use_database=config.use_database,
            langfuse_secret_key=config.langfuse_secret_key,
            langfuse_public_key=config.langfuse_public_key,
            langfuse_host=config.langfuse_host,
            environment=config.environment,
            cache_enabled=_config_value(config, "cache_enabled"),
            cache_ttl_seconds=_config_value(config, "cache_ttl_seconds"),
            cache_max_entries=_config_value(config, "cache_max_entries"),
            cache_backend=_config_value(config, "cache_backend"),
            cache_dir=_config_value(config, "cache_dir"),
            # CACHE_ENABLED=false turns off every store, this one included.
            research_store_enabled=bool(
                _config_value(config, "cache_enabled") and _config_value(config, "research_store_enabled")
            ),
            retry_exp_base=_config_value(config, "retry_exp_base"),
            retry_max_delay=_config_value(config, "retry_max_delay"),
            retry_attempts=_config_value(config, "retry_attempts"),
            region_name_check=_config_value(config, "region_name_check"),
            source_link_max_age_days=_config_value(config, "source_link_max_age_days"),
            rec_min_results=_config_value(config, "rec_min_results"),
        )

    @property
    def research_model_override(self) -> Optional[str]:
        """The research model when it differs from ``model_name``, else None."""
        name = self.discovery_research_model_name
        if not isinstance(name, str) or not name or name == self.model_name:
            return None
        return name


def _config_value(config: Any, name: str) -> Any:
    """``config.<name>``, or ``ExecutorConfig``'s own default with a WARNING.

    storyland-ai-private#34: these used to be ``getattr(config, name, default)``
    with the default typed out a second time, so a field renamed in
    ``common.config.Config`` silently fell back (a missing ``cache_enabled``
    turned the cache on) and nothing said so. An older config object without
    the field still works, but the fallback is now logged and the default comes
    from one place, the dataclass field.
    """
    if hasattr(config, name):
        return getattr(config, name)
    default = next(f.default for f in fields(ExecutorConfig) if f.name == name)
    if default is MISSING:  # pragma: no cover - only defaulted fields are read here
        raise AttributeError(name)
    logger.warning("executor_config_field_missing", field=name, using_default=repr(default))
    return default

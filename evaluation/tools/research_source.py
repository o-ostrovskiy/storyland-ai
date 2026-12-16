"""Was this eval's research live, or reused from the research store? (ADR #52)

Live search is the default everywhere. ``--reuse-research`` lets a run that
tests a WRITING prompt skip the searches. Every results file carries
``research`` so the two are never confused:

* ``live``: every researcher was asked again in this run;
* ``reused``: every researcher that has receipts came from the store;
* ``mixed``: some of each;
* ``unrecorded``: an outputs file without the stamp (saved before 2026-12-15,
  when reuse did not exist, or written by hand).

The label comes from what each run did, not from the flag: the first run with
the flag on an empty store is live, and says so.
"""

import os
from typing import Any, Dict, Iterable, Mapping, Optional

from common.config import DEFAULT_MODEL_NAME, parse_thinking_level

LIVE = "live"
REUSED = "reused"
MIXED = "mixed"
UNRECORDED = "unrecorded"

#: Inside evaluation/results, which is gitignored: saved research never ships.
DEFAULT_STORE_DIR = "evaluation/results/research_store"


def add_research_args(parser) -> None:
    parser.add_argument(
        "--reuse-research", action="store_true",
        help="Reuse saved research where the research prompts and models are unchanged, and save what "
             "is missing. For writing-prompt changes only; default: search live",
    )


def configure_research(exec_config: Any, reuse: bool, store_dir: str = DEFAULT_STORE_DIR) -> None:
    """Journey caches off, so the current writing prompts always run; research per ``reuse``."""
    exec_config.cache_enabled = False
    # Set both ways: RESEARCH_STORE_ENABLED in .env must not turn reuse on here.
    exec_config.research_store_enabled = bool(reuse)
    if reuse:
        exec_config.cache_backend = "disk"
        exec_config.cache_dir = store_dir


def research_model_meta() -> Dict[str, Optional[str]]:
    """The place researchers' model and thinking level, for a results file.

    Read from the same variables, with the same defaults, as the service's
    ``load_config``. ``research_thinking_level: None`` means the model's own
    default. Read from the environment so a run that only scores a saved file
    needs none of the service's required settings.
    """
    return {
        "research_model": (
            os.environ.get("DISCOVERY_RESEARCH_MODEL_NAME") or os.environ.get("MODEL_NAME") or DEFAULT_MODEL_NAME
        ),
        "research_thinking_level": parse_thinking_level(os.environ.get("DISCOVERY_RESEARCH_THINKING_LEVEL")),
    }


def combine(labels: Iterable[str]) -> str:
    """One label for several runs."""
    seen = set(labels)
    if not seen:
        return UNRECORDED
    if seen & {REUSED, MIXED}:
        return REUSED if seen == {REUSED} else MIXED
    return UNRECORDED if UNRECORDED in seen else LIVE


def case_research(sources: Optional[Mapping[str, str]]) -> str:
    """One label for ``SessionStateAccessor.research_source``.

    A researcher that answered without searching was still asked live.
    """
    return combine(REUSED if s == REUSED else LIVE for s in (sources or {}).values())


def outputs_research(outputs: Mapping[str, Dict[str, Any]]) -> str:
    """One label for an ``{eval_id: output}`` file.

    ``research: None`` means the discovery failed, so there is nothing to
    label; a missing field means the file does not say.
    """
    labels = (o.get("research", UNRECORDED) if isinstance(o, dict) else UNRECORDED for o in outputs.values())
    return combine(label for label in labels if label is not None)

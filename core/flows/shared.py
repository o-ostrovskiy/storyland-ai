"""What more than one flow uses: the logger, the app name, and the helpers for a
work's kind, its metadata event and a failed phase.

Neither ``core.executor`` nor a flow module is imported here, so both can import
this module.
"""

from typing import Optional

from common.logging import get_logger
from models.book import BookMetadata
from models.work import DEFAULT_WORK_KIND, WorkRef

from ..discovery_errors import classify_discovery_failure
from ..events import (
    Phase,
    WorkflowError,
)

logger = get_logger("storyland.core.executor")


def _map_phase_exception(
    flow_name: str,
    phase: Optional[Phase],
    e: Exception,
    *,
    taste_context: Optional[dict] = None,
) -> WorkflowError:
    """Classify a phase's terminal exception into a client-safe WorkflowError.

    Every ``GuardSpec.map_exception`` in this module uses it, so a child-task
    failure (an ``ExceptionGroup`` with an opaque ``str()``) becomes the same
    typed error on all five flows. ``message`` is never a raw exception
    string; the real exception is only logged (MYS-400).
    """
    compose_error = classify_discovery_failure(e, taste_context=taste_context)
    logger.error(
        f"{flow_name}_error",
        error=str(e),
        error_type=type(e).__name__,
        compose_error_kind=compose_error.kind,
    )
    return WorkflowError(
        message=compose_error.message,
        error_type="DiscoveryComposeError",
        phase=phase,
        reason=compose_error.kind,
        offending_title=compose_error.offending_title,
    )


def _work_kind(work: Optional[WorkRef]) -> str:
    """The journey's work kind; no ``work`` means a book (ADR #31)."""
    return work.kind if work is not None else DEFAULT_WORK_KIND


def _metadata_payload(
    book_title: str, author: str, work: Optional[WorkRef] = None
) -> dict:
    """The ``MetadataReady`` payload for a pre-confirmed work.

    A book's payload is exactly ``BookMetadata.model_dump()``, as before
    ADR #31, so its SSE metadata event stays byte-identical. A film or series
    adds ``kind`` and ``creator`` next to the kept book fields.
    """
    payload = BookMetadata(
        book_title=book_title, author=author, book_found=True
    ).model_dump()
    if _work_kind(work) != DEFAULT_WORK_KIND:
        payload["kind"] = work.kind
        payload["creator"] = work.creator
    return payload


APP_NAME = "storyland"

# The reader-facing words of the NoRegions outcome: discovery mapped no place.
# The site shows its empty state.
NO_REGIONS_MESSAGE = (
    "We couldn't map locations for this book. "
    "Try another title or check the spelling."
)

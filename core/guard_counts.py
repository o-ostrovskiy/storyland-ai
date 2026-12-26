"""What the grounding guards changed, for a caller that asks (ai-private#30).

The guards log how many claims they weakened, and an eval run cannot read a log
line. An eval opens ``record_guard_counts()`` around a run and gets the names
back. In production nobody opens it, so ``note`` does nothing.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, List, Optional

STOPS_DOWNGRADED = "stops_downgraded"
TITLES_DROPPED = "titles_dropped"

_record: ContextVar[Optional[Dict[str, List[str]]]] = ContextVar("guard_counts", default=None)


@contextmanager
def record_guard_counts() -> Iterator[Dict[str, List[str]]]:
    """Collect the names the guards act on while the block runs."""
    record: Dict[str, List[str]] = {STOPS_DOWNGRADED: [], TITLES_DROPPED: []}
    token = _record.set(record)
    try:
        yield record
    finally:
        _record.reset(token)


def note(kind: str, name: object) -> None:
    """One stop or title a guard acted on; a no-op unless someone is recording."""
    record = _record.get()
    if record is not None:
        record[kind].append(str(name))

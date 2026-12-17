"""SQLite store for researchers' findings and the places they found (ADR #52).

Two tables in one file, ``<CACHE_DIR>/research/research.db``:

* ``findings``: one row per researcher and research key (``SavedFinding``).
* ``places``: one row per place per work (``PlaceEntity``), plain columns, so
  the knowledge graph can read it with SQL.

Rows are kept for good (Olga, 2026-12-16). ``found_at`` is when the SEARCH ran;
neither reuse nor reformatting moves it.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from common.logging import get_logger
from models.research import PlaceEntity, SavedFinding

logger = get_logger("storyland.services.research_store")

_PLACE_COLUMNS = tuple(PlaceEntity.model_fields)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    """One fixed format, so timestamps compare as text in SQL."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ResearchStore:
    """Async facade over one SQLite connection; ``path=None`` keeps it in memory."""

    def __init__(
        self,
        path: Optional[str],
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        if path:
            self._db.execute("PRAGMA journal_mode=WAL")
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS findings "
                "(key TEXT PRIMARY KEY, body TEXT NOT NULL, found_at TEXT NOT NULL)"
            )
            columns = ", ".join(f"{c} TEXT" + (" PRIMARY KEY" if c == "id" else "") for c in _PLACE_COLUMNS)
            self._db.execute(f"CREATE TABLE IF NOT EXISTS places ({columns})")
            # A field added to PlaceEntity later becomes a new column, null in
            # the old rows. Rows are permanent, so the table is never rebuilt.
            present = {row[1] for row in self._db.execute("PRAGMA table_info(places)")}
            for column in _PLACE_COLUMNS:
                if column not in present:
                    self._db.execute(f"ALTER TABLE places ADD COLUMN {column} TEXT")
            self._db.execute("CREATE INDEX IF NOT EXISTS places_by_work ON places (work_id)")
            self._db.execute("CREATE INDEX IF NOT EXISTS places_by_finding ON places (finding_key)")

    def now(self) -> str:
        return iso(self._clock())

    # --- sync bodies, run in a worker thread -------------------------------------

    def _get(self, key: str) -> Optional[SavedFinding]:
        with self._lock, self._db:
            row = self._db.execute("SELECT body FROM findings WHERE key = ?", (key,)).fetchone()
        return SavedFinding.model_validate_json(row[0]) if row else None

    def _save(self, findings: List[SavedFinding], places: List[PlaceEntity], refreshed: List[str]) -> None:
        with self._lock, self._db:
            for f in findings:
                self._db.execute(
                    "INSERT OR REPLACE INTO findings VALUES (?, ?, ?)",
                    (f.key, f.model_dump_json(), f.found_at),
                )
            # A finding's places are replaced as a set: a formatter that now
            # drops or renames one leaves no stale row behind.
            for key in refreshed:
                self._db.execute("DELETE FROM places WHERE finding_key = ?", (key,))
            marks = ", ".join("?" * len(_PLACE_COLUMNS))
            for p in places:
                row = p.model_dump(mode="json")
                row["sources"] = json.dumps(row["sources"], ensure_ascii=False)
                self._db.execute(
                    f"INSERT OR REPLACE INTO places ({', '.join(_PLACE_COLUMNS)}) VALUES ({marks})",
                    tuple(row[c] for c in _PLACE_COLUMNS),
                )

    def _forget(self, keys: List[str]) -> None:
        with self._lock, self._db:
            for key in keys:
                self._db.execute("DELETE FROM findings WHERE key = ?", (key,))

    def _places(self, work_id: Optional[str]) -> List[PlaceEntity]:
        query = f"SELECT {', '.join(_PLACE_COLUMNS)} FROM places"
        with self._lock, self._db:
            rows = self._db.execute(
                query + (" WHERE work_id = ?" if work_id else "") + " ORDER BY rowid",
                (work_id,) if work_id else (),
            ).fetchall()
        records = (dict(zip(_PLACE_COLUMNS, row)) for row in rows)
        return [PlaceEntity.model_validate({**r, "sources": json.loads(r["sources"])}) for r in records]

    # --- public API --------------------------------------------------------------

    async def get(self, key: str) -> Optional[SavedFinding]:
        return await asyncio.to_thread(self._get, key)

    async def save(
        self, findings: Iterable[SavedFinding], places: Iterable[PlaceEntity], refreshed: Iterable[str]
    ) -> None:
        """Write new findings, and replace the places of every key in ``refreshed``."""
        await asyncio.to_thread(self._save, list(findings), list(places), list(refreshed))

    async def forget(self, keys: Iterable[str]) -> None:
        """Stop replaying these findings. Their places stay: an earlier run
        that passed its guards wrote them."""
        await asyncio.to_thread(self._forget, list(keys))

    async def places(self, work_id: Optional[str] = None) -> List[PlaceEntity]:
        """Places of one work, or of every work."""
        return await asyncio.to_thread(self._places, work_id)

    def close(self) -> None:
        with self._lock:
            self._db.close()


def build_research_store(config) -> Optional[ResearchStore]:
    """The store for an ``ExecutorConfig``; None when off.

    Follows ``cache_backend`` like the journey caches. A disk that cannot be
    opened falls back to memory and logs, so discovery never fails on it.
    """
    if not config.research_store_enabled:
        return None
    path = None
    if (config.cache_backend or "").lower() == "disk":
        if config.cache_dir:
            path = str(Path(config.cache_dir) / "research" / "research.db")
        else:
            logger.warning("research_store_dir_missing", detail="cache_dir is empty; saved research stays in memory")
    try:
        return ResearchStore(path)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("research_store_disk_failed", directory=path, error_type=type(exc).__name__)
        return ResearchStore(None)

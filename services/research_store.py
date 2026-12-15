"""SQLite store for researchers' findings and the places they found (ADR #51).

Two tables in one file, ``<CACHE_DIR>/research/research.db``:

* ``findings``: one row per researcher and research key (``SavedFinding``).
* ``places``: one row per place per work (``PlaceEntity``), plain columns, so
  the knowledge graph can read it with SQL.

Every row expires ``ttl_seconds`` after the SEARCH ran, never after the last
read or the last reformatting, and expired rows are deleted, not only hidden.
The lifetime is capped at ``MAX_TTL_SECONDS`` whatever the config says.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from common.logging import get_logger
from models.research import PlaceEntity, SavedFinding

logger = get_logger("storyland.services.research_store")

#: 30 days, the lifetime the Discovery cache already had. Not a tuning knob.
MAX_TTL_SECONDS = 30 * 24 * 3600

_PLACE_COLUMNS = tuple(PlaceEntity.model_fields)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    """One fixed format, so timestamps compare as text in SQL."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


class ResearchStore:
    """Async facade over one SQLite connection; ``path=None`` keeps it in memory."""

    def __init__(
        self,
        path: Optional[str],
        ttl_seconds: int,
        max_findings: int,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if ttl_seconds <= 0 or max_findings <= 0:
            raise ValueError("ttl_seconds and max_findings must be positive")
        self.ttl_seconds = min(ttl_seconds, MAX_TTL_SECONDS)
        self._max_findings = max_findings
        self._clock = clock
        self._lock = threading.Lock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        if path:
            self._db.execute("PRAGMA journal_mode=WAL")
        # A changed place shape starts the file over: the rows are a 30-day
        # cache, and an old table would refuse every new row.
        schema = zlib.crc32(" ".join(_PLACE_COLUMNS).encode()) & 0x7FFFFFFF
        with self._db:
            if self._db.execute("PRAGMA user_version").fetchone()[0] != schema:
                self._db.execute("DROP TABLE IF EXISTS findings")
                self._db.execute("DROP TABLE IF EXISTS places")
                self._db.execute(f"PRAGMA user_version = {schema}")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS findings "
                "(key TEXT PRIMARY KEY, body TEXT NOT NULL, found_at TEXT NOT NULL, expires_at TEXT NOT NULL)"
            )
            columns = ", ".join(f"{c} TEXT" + (" PRIMARY KEY" if c == "id" else "") for c in _PLACE_COLUMNS)
            self._db.execute(f"CREATE TABLE IF NOT EXISTS places ({columns}, expires_at TEXT NOT NULL)")
            self._db.execute("CREATE INDEX IF NOT EXISTS places_by_work ON places (work_id)")
            self._db.execute("CREATE INDEX IF NOT EXISTS places_by_finding ON places (finding_key)")
            self._purge()

    def _purge(self) -> None:
        now = iso(self._clock())
        self._db.execute("DELETE FROM findings WHERE expires_at <= ?", (now,))
        self._db.execute("DELETE FROM places WHERE expires_at <= ?", (now,))

    def _expires_at(self, found_at: str) -> str:
        return iso(parse_iso(found_at) + timedelta(seconds=self.ttl_seconds))

    def seconds_left(self, finding: SavedFinding) -> int:
        """How long until ``finding`` expires (at least 1)."""
        age = (self._clock() - parse_iso(finding.found_at)).total_seconds()
        return max(1, int(self.ttl_seconds - age))

    def now(self) -> str:
        return iso(self._clock())

    # --- sync bodies, run in a worker thread -------------------------------------

    def _get(self, key: str) -> Optional[SavedFinding]:
        with self._lock, self._db:
            self._purge()
            row = self._db.execute("SELECT body FROM findings WHERE key = ?", (key,)).fetchone()
        return SavedFinding.model_validate_json(row[0]) if row else None

    def _save(self, findings: List[SavedFinding], places: List[PlaceEntity], refreshed: List[str]) -> None:
        with self._lock, self._db:
            self._purge()
            for f in findings:
                self._db.execute(
                    "INSERT OR REPLACE INTO findings VALUES (?, ?, ?, ?)",
                    (f.key, f.model_dump_json(), f.found_at, self._expires_at(f.found_at)),
                )
            # A finding's places are replaced as a set: a formatter that now
            # drops or renames one leaves no stale row behind.
            for key in refreshed:
                self._db.execute("DELETE FROM places WHERE finding_key = ?", (key,))
            marks = ", ".join("?" * (len(_PLACE_COLUMNS) + 1))
            for p in places:
                row = p.model_dump(mode="json")
                row["sources"] = json.dumps(row["sources"], ensure_ascii=False)
                self._db.execute(
                    f"INSERT OR REPLACE INTO places ({', '.join(_PLACE_COLUMNS)}, expires_at) VALUES ({marks})",
                    (*(row[c] for c in _PLACE_COLUMNS), self._expires_at(p.found_at)),
                )
            self._db.execute(
                "DELETE FROM findings WHERE key NOT IN "
                "(SELECT key FROM findings ORDER BY found_at DESC LIMIT ?)",
                (self._max_findings,),
            )
            self._db.execute("DELETE FROM places WHERE finding_key NOT IN (SELECT key FROM findings)")

    def _forget(self, keys: List[str]) -> None:
        with self._lock, self._db:
            for key in keys:
                self._db.execute("DELETE FROM findings WHERE key = ?", (key,))
                self._db.execute("DELETE FROM places WHERE finding_key = ?", (key,))

    def _places(self, work_id: Optional[str]) -> List[PlaceEntity]:
        query = f"SELECT {', '.join(_PLACE_COLUMNS)} FROM places"
        with self._lock, self._db:
            self._purge()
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
        await asyncio.to_thread(self._forget, list(keys))

    async def places(self, work_id: Optional[str] = None) -> List[PlaceEntity]:
        """Live places of one work, or of every work."""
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
    # Four researchers per work, so the budget covers as many works as the cache.
    limits = {"ttl_seconds": config.cache_ttl_seconds, "max_findings": 4 * config.cache_max_entries}
    path = None
    if (config.cache_backend or "").lower() == "disk":
        if config.cache_dir:
            path = str(Path(config.cache_dir) / "research" / "research.db")
        else:
            logger.warning("research_store_dir_missing", detail="cache_dir is empty; saved research stays in memory")
    try:
        return ResearchStore(path, **limits)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("research_store_disk_failed", directory=path, error_type=type(exc).__name__)
        return ResearchStore(None, **limits)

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
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from common.author_key import author_key
from common.logging import get_logger
from common.title_key import title_key
from models.place_key import country_key
from models.research import PlaceEntity, SavedFinding

logger = get_logger("storyland.services.research_store")

_PLACE_COLUMNS = tuple(PlaceEntity.model_fields)

# What makes two rows of one work the same place, for the merges in migrate_work_ids and
# _rekey. A town also needs its country, as in its row id: London is in England and in Canada.
_SAME_PLACE = (
    "agent, kind, COALESCE(role, ''), LOWER(name), LOWER(COALESCE(city, '')), "
    "CASE WHEN kind = 'city' THEN country_key(country) ELSE '' END"
)


def work_id(kind: str, title: Optional[str], creator: Optional[str]) -> str:
    """Stable id of a work: its kind and the keys of its title and creator (ADR #52, #54)."""
    parts = [kind, title_key(title), author_key(creator)]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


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
        self._db.create_function("country_key", 1, country_key, deterministic=True)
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
        self.migrate_work_ids()

    def migrate_work_ids(self) -> int:
        """Give every row the ``work_id`` that today's rules give its work; return how many moved.

        Runs on every start, and changes nothing once every id is current, so it
        is safe to run again. ADR #54 changed the title key, so rows saved
        before it can carry an old id. The id is computed from each place row's
        own kind, title and creator. A finding stores no title, so it takes the
        new id of the old one: the new title key folds the old one, so an old
        id never stands for two works. A finding whose work has no place row
        yet (a book that failed its region checks) keeps its old id until it is
        read: ``ResearchRun`` then moves it. A moved place that repeats one
        already saved under the new id (same researcher, kind, role, name and
        city) is dropped, so the work keeps one row per place, the one saved
        under the new id.
        """
        with self._lock, self._db:
            works = self._db.execute(
                "SELECT DISTINCT work_id, work_kind, work_title, work_creator FROM places"
            ).fetchall()
            moved = 0
            for old, kind, title, creator in works:
                new = work_id(kind, title, creator)
                if new == old:
                    continue
                same = "work_id = ? AND work_kind = ? AND work_title IS ? AND work_creator IS ?"
                params = (old, kind, title, creator)
                self._db.execute(
                    f"DELETE FROM places WHERE {same} AND ({_SAME_PLACE}) IN "
                    f"(SELECT {_SAME_PLACE} FROM places WHERE work_id = ?)",
                    (*params, new),
                )
                moved += self._db.execute(f"UPDATE places SET work_id = ? WHERE {same}", (new, *params)).rowcount
                # One old id always gives one new id: the new title key folds the old one.
                self._db.execute(
                    "UPDATE findings SET body = json_set(body, '$.work_id', ?) WHERE json_extract(body, '$.work_id') = ?",
                    (new, old),
                )
        if moved:
            logger.info("research_store_work_ids_migrated", places=moved)
        return moved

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

    def _rekey(self, old_key: str, finding: SavedFinding) -> None:
        with self._lock, self._db:
            if self._db.execute("SELECT 1 FROM findings WHERE key = ?", (finding.key,)).fetchone() is None:
                self._db.execute(
                    "INSERT INTO findings VALUES (?, ?, ?)", (finding.key, finding.model_dump_json(), finding.found_at)
                )
            self._db.execute(
                f"DELETE FROM places WHERE finding_key = ? AND ({_SAME_PLACE}) IN "
                f"(SELECT {_SAME_PLACE} FROM places WHERE finding_key = ?)",
                (old_key, finding.key),
            )
            self._db.execute(
                "UPDATE places SET finding_key = ?, work_id = ? WHERE finding_key = ?",
                (finding.key, finding.work_id, old_key),
            )
            self._db.execute("DELETE FROM findings WHERE key = ?", (old_key,))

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

    async def rekey(self, old_key: str, finding: SavedFinding) -> None:
        """Move a finding saved under ``old_key`` to ``finding.key``, with its places.

        If the new key already holds a finding, that one stays and the old one
        goes; their places merge as in ``migrate_work_ids``. Running it again
        changes nothing.
        """
        await asyncio.to_thread(self._rekey, old_key, finding)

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

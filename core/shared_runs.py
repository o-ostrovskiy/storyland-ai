"""Requests for the same book share one discovery run (ADR #53).

The first request for a key LEADS: it runs discovery and publishes its steps
and its result here. A request that arrives meanwhile FOLLOWS: it repeats the
steps to its own reader and takes the result. When the leader ends without a
result (an error, a timeout, a cancel, a rejected book), every follower joins
again, and the first one back leads the next run.

In-process on purpose, like the per-session locks in ``core/executor.py``: the
service runs one uvicorn worker. No lock is needed, because ``join``,
``publish`` and ``leave`` never await. The table holds only runs in progress:
a run is removed the moment its leader is done with it.

Nothing here limits how long a follower waits. It waits inside its own
``run_guarded`` timeout, as any other run does.
"""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator, Dict, List, Optional

from core.events import ProgressEvent


class _Run:
    """One discovery in progress."""

    def __init__(self) -> None:
        self.steps: List[ProgressEvent] = []
        self.result: Optional[dict] = None
        self.done = False
        self._news = asyncio.Event()

    def announce(self) -> None:
        """Wake every follower. Each wait gets a fresh event."""
        self._news.set()
        self._news = asyncio.Event()

    async def news(self) -> None:
        await self._news.wait()


class Seat:
    """One request's place in a shared run: it leads, or it follows."""

    def __init__(self, runs: Dict[str, _Run], key: str) -> None:
        self._runs = runs
        self._key = key
        self.join()

    def join(self) -> None:
        """Follow the run in progress for this key, or lead a new one."""
        run = self._runs.get(self._key)
        self.leads = run is None
        if run is None:
            run = self._runs[self._key] = _Run()
        self._run = run

    @property
    def result(self) -> Optional[dict]:
        """What the run published; None while it runs or when it ended without one."""
        return self._run.result

    # --- the leader ---

    def step(self, event: ProgressEvent) -> None:
        if self.leads:
            self._run.steps.append(event)
            self._run.announce()

    def publish(self, result: dict) -> None:
        """Hand ``result`` to every follower and close the run."""
        if self.leads and not self._run.done:
            self._run.result = result
            self.leave()

    def leave(self) -> None:
        """Close the run. Followers without a result join again. Safe to repeat,
        and a follower that leaves changes nothing for the others."""
        if self.leads and not self._run.done:
            self._run.done = True
            del self._runs[self._key]
            self._run.announce()

    # --- a follower ---

    async def follow(self) -> AsyncGenerator[ProgressEvent, None]:
        """The run's steps so far and as they come, until the run is closed."""
        run, sent = self._run, 0
        while True:
            while sent < len(run.steps):
                sent += 1
                yield run.steps[sent - 1]
            if run.done:
                return
            await run.news()


class SharedRuns:
    """The runs in progress, by key."""

    def __init__(self) -> None:
        self._runs: Dict[str, _Run] = {}

    def join(self, key: str) -> Seat:
        return Seat(self._runs, key)

    def __len__(self) -> int:
        return len(self._runs)

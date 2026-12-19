"""Warm restarts: persist the response cache across gateway restarts.

A deploy or crash normally empties the gateway's cache, so the first minutes
after a restart send every repeated request back to the GPUs. The
:class:`CacheSnapshotter` restores a snapshot when the gateway starts, writes
one every ``interval_s`` seconds while it runs, and writes a final one on a
clean shutdown. Snapshots carry the learned per-category reuse priors too, so
the posterior admission policy does not have to relearn its traffic.

Saving runs on the event loop (the cache is not thread-safe); serialising
10,000 entries takes a few tens of milliseconds.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from .response_cache import ResponseCache

log = logging.getLogger(__name__)


class CacheSnapshotter:
    def __init__(
        self,
        cache: ResponseCache,
        path: str | os.PathLike[str],
        interval_s: float | None = 300.0,
    ):
        if interval_s is not None and interval_s <= 0:
            raise ValueError("interval_s must be positive (or None for shutdown-only saves)")
        self.cache = cache
        self.path = path
        self.interval_s = interval_s
        self.restored = 0
        self.saves = 0
        self.failures = 0
        self.last_saved_entries = 0
        self.last_save_seconds = 0.0
        self._task: asyncio.Task[None] | None = None

    def restore(self) -> int:
        """Load the snapshot if there is one; a corrupt one is logged and skipped."""
        try:
            self.restored = self.cache.load(self.path)
        except (ValueError, KeyError, OSError) as exc:
            log.warning("ignoring unreadable cache snapshot %s: %s", self.path, exc)
            self.failures += 1
            self.restored = 0
        return self.restored

    def save(self) -> int:
        start = time.perf_counter()
        try:
            self.last_saved_entries = self.cache.save(self.path)
        except OSError as exc:
            log.warning("cache snapshot to %s failed: %s", self.path, exc)
            self.failures += 1
            return 0
        self.last_save_seconds = time.perf_counter() - start
        self.saves += 1
        return self.last_saved_entries

    async def _run(self) -> None:
        assert self.interval_s is not None
        while True:
            await asyncio.sleep(self.interval_s)
            self.save()

    async def start(self) -> None:
        self.restore()
        if self.interval_s is not None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.save()

    def stats(self) -> dict[str, Any]:
        return {
            "path": os.fspath(self.path),
            "interval_s": self.interval_s,
            "restored": self.restored,
            "saves": self.saves,
            "failures": self.failures,
            "last_saved_entries": self.last_saved_entries,
            "last_save_seconds": self.last_save_seconds,
        }

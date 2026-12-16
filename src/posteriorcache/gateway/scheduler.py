"""Deadline-ordered upstream admission for the gateway.

The simulator showed (docs/results/sjf-slo-scheduling.md) that under overload
an earliest-deadline-first queue keeps far more requests inside their TTFT SLO
than FIFO. This module brings that policy to the live gateway:

* at most ``max_concurrency`` requests are in flight to the backend;
* waiting requests are released earliest deadline first;
* a request whose deadline has already passed when its turn comes is shed
  (it would miss its SLO anyway, and serving it delays everyone behind it);
* a full queue sheds new arrivals immediately, so clients get a fast 429
  instead of a slow timeout.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable


class Overloaded(Exception):
    """The scheduler refused a request; ``reason`` is queue_full or deadline."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class DeadlineScheduler:
    def __init__(
        self,
        max_concurrency: int,
        max_queue: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.clock = clock
        self.active = 0
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()
        self.admitted = 0
        self.queued = 0
        self.shed = {"queue_full": 0, "deadline": 0}
        self.max_queue_depth = 0
        self.wait_seconds = 0.0

    @property
    def queue_depth(self) -> int:
        return sum(1 for _, _, f in self._heap if not f.done())

    def stats(self) -> dict:
        return {
            "max_concurrency": self.max_concurrency,
            "active": self.active,
            "queue_depth": self.queue_depth,
            "max_queue_depth": self.max_queue_depth,
            "admitted": self.admitted,
            "queued": self.queued,
            "shed_queue_full": self.shed["queue_full"],
            "shed_deadline": self.shed["deadline"],
            "queue_wait_seconds": round(self.wait_seconds, 6),
        }

    async def acquire(self, deadline: float | None = None) -> None:
        """Wait for a backend slot. ``deadline`` is on the scheduler clock;
        ``None`` means no deadline (served after every request that has one)."""
        due = math.inf if deadline is None else deadline
        if due <= self.clock():
            self.shed["deadline"] += 1
            raise Overloaded("deadline")
        if self.active < self.max_concurrency and not self.queue_depth:
            self.active += 1
            self.admitted += 1
            return
        if self.max_queue is not None and self.queue_depth >= self.max_queue:
            self.shed["queue_full"] += 1
            raise Overloaded("queue_full")
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (due, next(self._seq), future))
        self.queued += 1
        self.max_queue_depth = max(self.max_queue_depth, self.queue_depth)
        start = self.clock()
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled() and future.exception() is None:
                self.release()  # slot was handed over just as we were cancelled
            raise
        finally:
            self.wait_seconds += self.clock() - start
        self.admitted += 1

    def release(self) -> None:
        """Free a slot and hand it to the earliest-deadline waiter."""
        self.active -= 1
        now = self.clock()
        while self._heap and self.active < self.max_concurrency:
            due, _, future = heapq.heappop(self._heap)
            if future.done():  # cancelled while waiting
                continue
            if due <= now:
                self.shed["deadline"] += 1
                future.set_exception(Overloaded("deadline"))
                continue
            self.active += 1
            future.set_result(None)

    @asynccontextmanager
    async def slot(self, deadline: float | None = None) -> AsyncIterator[None]:
        await self.acquire(deadline)
        try:
            yield
        finally:
            self.release()

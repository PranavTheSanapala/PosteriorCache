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

Requests may also be marked ``batch`` (offline work such as evals or bulk
summarisation, the gateway's analogue of a discounted batch API). Batch
requests never take one of the last ``batch_reserve`` slots and are only
released when no interactive request is waiting, so they soak up idle
backend capacity without delaying interactive traffic by more than the
remaining service time of the batch calls already running. They have their
own queue (``max_batch_queue``) and are not shed by default, since they
carry no deadline unless the client sends one.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

PRIORITIES = ("interactive", "batch")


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
        batch_reserve: int = 0,
        max_batch_queue: int | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if not 0 <= batch_reserve < max_concurrency:
            raise ValueError("batch_reserve must be in [0, max_concurrency)")
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.batch_reserve = batch_reserve
        self.max_batch_queue = max_batch_queue
        self.active_batch = 0
        self.admitted_batch = 0
        self._batch: deque[tuple[float, asyncio.Future[None]]] = deque()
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

    @property
    def batch_queue_depth(self) -> int:
        return sum(1 for _, f in self._batch if not f.done())

    @property
    def batch_limit(self) -> int:
        """Most slots batch work may hold: all but the reserved ones."""
        return self.max_concurrency - self.batch_reserve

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
            "batch_reserve": self.batch_reserve,
            "active_batch": self.active_batch,
            "batch_queue_depth": self.batch_queue_depth,
            "admitted_batch": self.admitted_batch,
        }

    async def acquire(self, deadline: float | None = None, priority: str = "interactive") -> None:
        """Wait for a backend slot. ``deadline`` is on the scheduler clock;
        ``None`` means no deadline (served after every request that has one).
        ``priority="batch"`` waits for spare capacity instead (see module doc);
        release the slot with ``release(priority)``."""
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority {priority!r}")
        due = math.inf if deadline is None else deadline
        if due <= self.clock():
            self.shed["deadline"] += 1
            raise Overloaded("deadline")
        batch = priority == "batch"
        if batch:
            can_start = self._batch_can_start() and not self.batch_queue_depth
            queue_full = self.max_batch_queue is not None and (
                self.batch_queue_depth >= self.max_batch_queue
            )
        else:
            can_start = self.active < self.max_concurrency and not self.queue_depth
            queue_full = self.max_queue is not None and self.queue_depth >= self.max_queue
        if can_start:
            self._start(batch)
            return
        if queue_full:
            self.shed["queue_full"] += 1
            raise Overloaded("queue_full")
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        if batch:
            self._batch.append((due, future))
        else:
            heapq.heappush(self._heap, (due, next(self._seq), future))
            self.queued += 1
            self.max_queue_depth = max(self.max_queue_depth, self.queue_depth)
        start = self.clock()
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled() and future.exception() is None:
                self.release(priority)  # slot was handed over just as we were cancelled
            raise
        finally:
            if not batch:
                self.wait_seconds += self.clock() - start

    def _batch_can_start(self) -> bool:
        return self.active < self.batch_limit and not self.queue_depth

    def _start(self, batch: bool) -> None:
        self.active += 1
        self.admitted += 1
        if batch:
            self.active_batch += 1
            self.admitted_batch += 1

    def release(self, priority: str = "interactive") -> None:
        """Free a slot and hand it on: earliest-deadline interactive waiter
        first, then the oldest batch waiter if spare capacity remains."""
        self.active -= 1
        if priority == "batch":
            self.active_batch -= 1
        now = self.clock()
        while self._heap and self.active < self.max_concurrency:
            due, _, future = heapq.heappop(self._heap)
            if future.done():  # cancelled while waiting
                continue
            if due <= now:
                self.shed["deadline"] += 1
                future.set_exception(Overloaded("deadline"))
                continue
            self._start(False)
            future.set_result(None)
        while self._batch and self._batch_can_start():
            due, future = self._batch.popleft()
            if future.done():
                continue
            if due <= now:
                self.shed["deadline"] += 1
                future.set_exception(Overloaded("deadline"))
                continue
            self._start(True)
            future.set_result(None)

    @asynccontextmanager
    async def slot(
        self, deadline: float | None = None, priority: str = "interactive"
    ) -> AsyncIterator[None]:
        await self.acquire(deadline, priority)
        try:
            yield
        finally:
            self.release(priority)

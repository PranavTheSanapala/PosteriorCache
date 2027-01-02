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

"Only when no interactive request is waiting" means never while the gateway is
overloaded. ``batch_min_slots`` is the way out: once the oldest batch request
has waited ``batch_patience`` seconds, batch work may hold that many slots even
though interactive requests wait or only reserved slots are free. Short bursts end before that and cost
interactive traffic nothing (docs/results/batch-overload.md).

Free slots are not free of charge either: a model server computes its running
requests together, so each batch call slows down the chat beside it, and one
that fills the last slot makes the next chat request wait for it to end.
``batch_beside_chat`` therefore limits how many slots batch work may take while
interactive calls run, or ran in the last ``CHAT_QUIET_S`` seconds. After that
it may fill the gateway (docs/results/batch-overload-real.md).

Slots do not tell a question from a document, and the server reads prompts in
the order they came: a chat request behind two long ones waits for both. So
while people chat, a second batch call only starts if the prompts of all
running ones stay within ``batch_chat_tokens`` together. One may always run.

One backend call can serve several clients (coalescing), so a queue entry is a
:class:`Ticket` holding one :class:`Claim` per client. The call waits as its
most urgent claim: an interactive client that joins a queued batch call moves
it to the interactive queue (priority inheritance), and an earlier deadline
moves it forward. Each claim is shed on its own deadline, and the call itself
is only dropped once no claim is left.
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
BATCH_PATIENCE_S = 30.0
CHAT_QUIET_S = 30.0
# What llama.cpp, and vLLM on GPUs below 70 GB, read in one step by default (vLLM
# on larger ones: 8192). Prompts that fit in it together hold up chat for one step.
BATCH_CHAT_TOKENS = 2048


def default_batch_min_slots(max_concurrency: int) -> int:
    """One slot, where that is at most an eighth of them; on a smaller gateway
    it would take too much from interactive traffic to be given unasked."""
    return 1 if max_concurrency >= 8 else 0


def default_batch_beside_chat(max_concurrency: int, batch_min_slots: int = 0) -> int:
    """A quarter of the slots, and never fewer than batch work is promised."""
    return max(1, max_concurrency // 4, batch_min_slots)


class Overloaded(Exception):
    """The scheduler refused a request; ``reason`` is queue_full or deadline."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _fail(future: asyncio.Future[None], exc: Exception) -> None:
    if not future.done():
        future.set_exception(exc)
        future.exception()  # mark retrieved: the client may be gone


class Claim:
    """One client's stake in a :class:`Ticket`."""

    def __init__(self, ticket: Ticket, due: float, priority: str) -> None:
        self.ticket = ticket
        self.due = due
        self.priority = priority
        self._future: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def wait(self) -> None:
        """Return once the call has its slot; raise :class:`Overloaded` if
        this client's deadline passed first."""
        if self._future.done():
            return self._future.result()
        scheduler = self.ticket.scheduler
        start = scheduler.clock()
        try:
            await self._future
        finally:
            if self.priority != "batch":
                scheduler.wait_seconds += scheduler.clock() - start

    @property
    def pays(self) -> bool:
        """Whether the shared call is billed to this client: the first one
        that was not shed. The others share the answer for free."""
        return self.ticket.payer is self


class Ticket:
    """A place in the queue for one backend call, shared by its clients.

    Made by :meth:`DeadlineScheduler.enqueue`. Whoever runs the call awaits
    :meth:`granted` and must then
    ``scheduler.release(ticket.priority, ticket.tokens)``."""

    def __init__(self, scheduler: DeadlineScheduler, tokens: int = 0) -> None:
        self.scheduler = scheduler
        self.tokens = tokens  # of the prompt; only counted for batch calls
        self.claims: list[Claim] = []
        self.payer: Claim | None = None
        self.priority = "batch"  # that of the most urgent claim; fixed once started
        self.due = math.inf
        self.state = "queued"  # then started, shed or withdrawn
        self.since = scheduler.clock()
        self.seq = -1  # identifies the live queue entry; older ones are stale
        self._granted: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def granted(self) -> None:
        """Wait for the slot; raises :class:`Overloaded` once every claim is shed."""
        await asyncio.shield(self._granted)

    def join(self, deadline: float | None = None, priority: str = "interactive") -> Claim:
        """Add a client to the call, moving it forward in the queue if this
        client is more urgent. Never refused for a full queue, since it adds
        no backend work. Raises :class:`Overloaded` if the deadline has passed
        while the call is still queued."""
        return self.scheduler._join(self, deadline, priority)

    def _refresh(self) -> None:
        """Recompute class and deadline. A batch claim's deadline does not
        order an interactive call: batch work is served first come first served."""
        interactive = [c.due for c in self.claims if c.priority != "batch"]
        self.priority = "interactive" if interactive else "batch"
        self.due = min(interactive, default=math.inf)


class DeadlineScheduler:
    def __init__(
        self,
        max_concurrency: int,
        max_queue: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        batch_reserve: int = 0,
        max_batch_queue: int | None = None,
        batch_min_slots: int = 0,
        batch_patience: float = BATCH_PATIENCE_S,
        batch_beside_chat: int | None = None,
        batch_chat_tokens: int | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if not 0 <= batch_reserve < max_concurrency:
            raise ValueError("batch_reserve must be in [0, max_concurrency)")
        if not 0 <= batch_min_slots < max_concurrency:
            raise ValueError("batch_min_slots must be in [0, max_concurrency)")
        if batch_min_slots > max_concurrency - batch_reserve:
            raise ValueError("batch_min_slots must fit beside batch_reserve in max_concurrency")
        # With none running, no release would ever let the next batch call start.
        if batch_beside_chat is not None and batch_beside_chat < 1:
            raise ValueError("batch_beside_chat must be >= 1")
        if batch_chat_tokens is not None and batch_chat_tokens < 1:
            raise ValueError("batch_chat_tokens must be >= 1")
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.batch_reserve = batch_reserve
        self.batch_min_slots = batch_min_slots
        self.batch_patience = batch_patience
        self.batch_beside_chat = batch_beside_chat  # None: no limit
        self.batch_chat_tokens = batch_chat_tokens  # None: no limit
        self._chat_ended = -math.inf
        self.max_batch_queue = max_batch_queue
        self.active_batch = 0
        self.active_batch_tokens = 0
        self.admitted_batch = 0
        self.overdue_batch = 0  # started without spare capacity, having waited too long
        self._batch: deque[tuple[int, Ticket]] = deque()
        self.clock = clock
        self.active = 0
        self._heap: list[tuple[float, int, Ticket]] = []
        self._seq = itertools.count()
        self.admitted = 0
        self.queued = 0
        self.promoted = 0  # queued batch calls an interactive client joined
        self.shed = {"queue_full": 0, "deadline": 0}
        self.max_queue_depth = 0
        self.wait_seconds = 0.0

    @property
    def queue_depth(self) -> int:
        return sum(1 for _, seq, t in self._heap if t.seq == seq)

    @property
    def batch_queue_depth(self) -> int:
        return sum(1 for seq, t in self._batch if t.seq == seq)

    @property
    def batch_oldest_wait(self) -> float:
        """How long the batch call next in line has waited, in seconds."""
        while self._batch and self._batch[0][1].seq != self._batch[0][0]:
            self._batch.popleft()  # it moved, or its client was cancelled
        return self.clock() - self._batch[0][1].since if self._batch else 0.0

    @property
    def batch_limit(self) -> int:
        """Most slots batch work may hold: all but the reserved ones."""
        return self.max_concurrency - self.batch_reserve

    @property
    def chatting(self) -> bool:
        """Whether an interactive call runs, or one ended a moment ago."""
        return self.active > self.active_batch or self.clock() - self._chat_ended < CHAT_QUIET_S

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
            "active_batch_tokens": self.active_batch_tokens,
            "batch_queue_depth": self.batch_queue_depth,
            "admitted_batch": self.admitted_batch,
            "batch_min_slots": self.batch_min_slots,
            "batch_beside_chat": self.batch_beside_chat,
            "batch_chat_tokens": self.batch_chat_tokens,
            "batch_oldest_wait_seconds": round(self.batch_oldest_wait, 3),
            "overdue_batch": self.overdue_batch,
            "promoted": self.promoted,
        }

    def _due(self, deadline: float | None, priority: str) -> float:
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority {priority!r}")
        due = math.inf if deadline is None else deadline
        if due <= self.clock():
            self.shed["deadline"] += 1
            raise Overloaded("deadline")
        return due

    def enqueue(
        self, deadline: float | None = None, priority: str = "interactive", tokens: int = 0
    ) -> Claim:
        """Queue one backend call, or start it at once if a slot is free, and
        return its first claim. ``deadline`` is on the scheduler clock;
        ``None`` means no deadline (served after every request that has one).
        ``priority="batch"`` waits for spare capacity instead (see module doc),
        and ``tokens`` is then the length of its prompt.
        Raises :class:`Overloaded` if the deadline has passed or the queue is full."""
        due = self._due(deadline, priority)
        if priority == "batch":
            depth, limit = self.batch_queue_depth, self.max_batch_queue
            can_start = self._batch_can_start(tokens) and not depth
        else:
            depth, limit = self.queue_depth, self.max_queue
            can_start = self.active < self.max_concurrency and not depth
        if not can_start and limit is not None and depth >= limit:
            self.shed["queue_full"] += 1
            raise Overloaded("queue_full")
        ticket = Ticket(self, tokens)
        claim = Claim(ticket, due, priority)
        ticket.claims.append(claim)
        ticket.payer = claim
        ticket._refresh()
        if can_start:
            self._start(ticket)
        else:
            self._push(ticket)
            if priority != "batch":
                self.queued += 1
        return claim

    async def acquire(
        self, deadline: float | None = None, priority: str = "interactive", tokens: int = 0
    ) -> None:
        """Wait for a backend slot of one's own (:meth:`enqueue` for a call
        nobody else can join); free it with ``release(priority, tokens)``."""
        claim = self.enqueue(deadline, priority, tokens)
        try:
            await claim.wait()
        except asyncio.CancelledError:
            if claim.ticket.state == "started":
                self.release(priority, tokens)  # slot was handed over just as we were cancelled
            else:
                self._settle(claim.ticket, "withdrawn")
            raise

    def _join(self, ticket: Ticket, deadline: float | None, priority: str) -> Claim:
        if ticket.state == "started":
            claim = Claim(ticket, math.inf if deadline is None else deadline, priority)
            claim._future.set_result(None)
            return claim
        if ticket.state != "queued":
            raise ValueError(f"cannot join a {ticket.state} call")
        claim = Claim(ticket, self._due(deadline, priority), priority)
        ticket.claims.append(claim)
        before = (ticket.priority, ticket.due)
        ticket._refresh()
        if (ticket.priority, ticket.due) != before:
            self.promoted += before[0] == "batch"
            self._push(ticket)
            self._dispatch()  # a promoted call may use a reserved slot right away
        return claim

    def _push(self, ticket: Ticket, front: bool = False) -> None:
        """(Re)queue a ticket; any earlier entry of it becomes stale."""
        ticket.seq = next(self._seq)
        if ticket.priority != "batch":
            heapq.heappush(self._heap, (ticket.due, ticket.seq, ticket))
            self.max_queue_depth = max(self.max_queue_depth, self.queue_depth)
        elif front:
            self._batch.appendleft((ticket.seq, ticket))
        else:
            self._batch.append((ticket.seq, ticket))

    def _settle(self, ticket: Ticket, state: str) -> None:
        ticket.state = state
        ticket.seq = -1

    def _batch_can_start(self, tokens: int) -> bool:
        if self.active >= self.batch_limit or self.queue_depth:
            return False
        if not self.active_batch or not self.chatting:
            return True
        slots, most = self.batch_beside_chat, self.batch_chat_tokens
        return (slots is None or self.active_batch < slots) and (
            most is None or self.active_batch_tokens + tokens <= most
        )

    def _batch_overdue(self) -> bool:
        """Whether the oldest batch call may go ahead of interactive ones."""
        if self.active_batch >= self.batch_min_slots or self.active >= self.max_concurrency:
            return False
        waited = self.batch_oldest_wait  # also drops stale entries
        return bool(self._batch) and waited >= self.batch_patience

    def _start(self, ticket: Ticket) -> None:
        self._settle(ticket, "started")
        self.active += 1
        self.admitted += 1
        if ticket.priority == "batch":
            self.active_batch += 1
            self.active_batch_tokens += ticket.tokens
            self.admitted_batch += 1
        for future in (ticket._granted, *(c._future for c in ticket.claims)):
            if not future.done():
                future.set_result(None)

    def _start_or_shed(self, ticket: Ticket) -> None:
        """A ticket's turn has come: shed its expired claims, then start it,
        or requeue it if the claims left are less urgent."""
        now = self.clock()
        expired = [c for c in ticket.claims if c.due <= now]
        if not expired:
            self._start(ticket)
            return
        for claim in expired:
            self.shed["deadline"] += 1
            _fail(claim._future, Overloaded("deadline"))
        ticket.claims = [c for c in ticket.claims if c.due > now]
        if not ticket.claims:
            self._settle(ticket, "shed")
            _fail(ticket._granted, Overloaded("deadline"))
            return
        if ticket.payer in expired:
            ticket.payer = ticket.claims[0]
        before = (ticket.priority, ticket.due)
        ticket._refresh()
        if (ticket.priority, ticket.due) == before:
            self._start(ticket)
        else:
            self._push(ticket, front=True)

    def release(self, priority: str = "interactive", tokens: int = 0) -> None:
        """Free a slot and hand it on: to the oldest batch waiter if it is
        overdue, else to the earliest-deadline interactive waiter, else to the
        oldest batch waiter if spare capacity remains."""
        self.active -= 1
        if priority == "batch":
            self.active_batch -= 1
            self.active_batch_tokens -= tokens
        else:
            self._chat_ended = self.clock()
        self._dispatch()

    def _dispatch(self) -> None:
        while self._batch_overdue():
            _, ticket = self._batch.popleft()
            self.overdue_batch += not self._batch_can_start(ticket.tokens)
            self._start_or_shed(ticket)
        while self._heap and self.active < self.max_concurrency:
            _, seq, ticket = heapq.heappop(self._heap)
            if ticket.seq == seq:  # else it moved, or its client was cancelled
                self._start_or_shed(ticket)
        while self._batch:
            seq, ticket = self._batch[0]
            if ticket.seq == seq and not self._batch_can_start(ticket.tokens):
                break
            self._batch.popleft()
            if ticket.seq == seq:
                self._start_or_shed(ticket)

    @asynccontextmanager
    async def slot(
        self, deadline: float | None = None, priority: str = "interactive", tokens: int = 0
    ) -> AsyncIterator[None]:
        await self.acquire(deadline, priority, tokens)
        try:
            yield
        finally:
            self.release(priority, tokens)

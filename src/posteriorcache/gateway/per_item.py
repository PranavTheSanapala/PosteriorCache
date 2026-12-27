"""A cache in front of calls that work on a list of independent items.

An embeddings request holds many inputs and a rerank request many documents.
Keyed as a whole, one new item makes the whole request a miss. Here each item
has a key of its own: a request is split into hits, items another request is
already computing (awaited, not sent again), duplicates and misses, and only
the misses go upstream, in one call.

:class:`ItemCache` keeps the values and :class:`ItemService` does the
splitting; ``embeddings.py`` and ``rerank.py`` say what an item is.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .scheduler import Claim, Ticket
from .snapshot_file import Snapshot, write_snapshot

V = TypeVar("V")
BackendFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
QueuedBackendFn = Callable[[dict[str, Any], Ticket | None], Awaitable[dict[str, Any]]]
# Computes the values of some items, in order, and the tokens it took (None: unknown).
SendFn = Callable[[list[Any], Ticket | None], Awaitable[tuple[list[V], int | None]]]


class ItemCache(Generic[V]):
    """LRU map from an item's key to ``(value, tokens)``, bounded by entries."""

    KIND = "items"  # names the snapshot file's contents
    SNAPSHOT_VERSION = 1

    def __init__(self, capacity: int = 100_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._entries: OrderedDict[str, tuple[V, int]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def dump_value(self, value: V) -> dict[str, Any]:
        """The snapshot fields that hold ``value``."""
        return {"value": value}

    def load_value(self, entry: dict[str, Any]) -> V:
        return entry["value"]

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> tuple[V, int] | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(self, key: str, value: V, tokens: int) -> None:
        self._entries[key] = (value, tokens)
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1

    def snapshot(self) -> Snapshot:
        """Every entry as of now (LRU first), ready to be written as JSON
        lines."""
        entries = list(self._entries.items())

        def lines() -> Iterator[str]:
            yield json.dumps({"version": self.SNAPSHOT_VERSION, "kind": self.KIND})
            for key, (value, tokens) in entries:
                line = {"key": key, "tokens": tokens, **self.dump_value(value)}
                yield json.dumps(line, separators=(",", ":"))

        return Snapshot(len(entries), lines())

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically. Returns the number
        of entries written."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str]) -> int:
        """Restore entries written by :meth:`save`, keeping LRU order; entries
        already in the cache win. A missing file loads nothing. Returns the
        number of entries restored (after trimming to capacity)."""
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        restored = 0
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != self.SNAPSHOT_VERSION or header.get("kind") != self.KIND:
                raise ValueError(f"not a snapshot of {self.KIND} (version {header.get('version')!r})")
            fresh = OrderedDict(self._entries)
            self._entries.clear()
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry["key"] in fresh:
                    continue
                self._entries[entry["key"]] = (self.load_value(entry), int(entry["tokens"]))
                restored += 1
            self._entries.update(fresh)  # live entries are the most recent
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            restored -= 1
        return max(0, restored)


@dataclass
class ItemOutcome:
    """How one request's items were served."""

    inputs: int = 0
    hits: int = 0  # answered from the cache
    coalesced: int = 0  # awaited another request's upstream call
    duplicates: int = 0  # repeated earlier in the same request
    upstream: int = 0  # sent upstream by this request
    upstream_tokens: int = 0

    @property
    def label(self) -> str:
        """``X-PosteriorCache`` value: hit, coalesced, miss or partial."""
        if self.upstream == 0:
            return "coalesced" if self.coalesced else "hit"
        return "miss" if self.upstream + self.duplicates == self.inputs else "partial"


@dataclass
class _Pending:
    """An item some request's upstream call is computing."""

    value: asyncio.Future[tuple[Any, int]]
    ticket: Ticket | None  # the call's place in the scheduler queue
    out: ItemOutcome  # of the request that started the call

    @property
    def joinable(self) -> bool:
        """False in the instant between the call being shed and its removal."""
        return self.ticket is None or self.ticket.state != "shed"


class ItemService(Generic[V]):
    """Answers requests from an :class:`ItemCache`, sending only the items
    nobody has (or is) computing upstream."""

    def __init__(self, cache: ItemCache[V]):
        self.cache = cache
        self._inflight: dict[str, _Pending] = {}
        self.requests = 0
        self.upstream_calls = 0
        self.totals = ItemOutcome()

    async def resolve(
        self,
        keys: list[str],
        items: list[Any],
        send: SendFn[V],
        weigh: Callable[[Any], int],
        use_cache: bool = True,
        admit: Callable[[], Claim | None] | None = None,
        join: Callable[[Ticket], Claim] | None = None,
    ) -> tuple[dict[str, tuple[V, int]], ItemOutcome]:
        """The value and token count of every key. ``send`` computes the
        missing items; the tokens it reports are shared out among them in
        proportion to ``weigh(item)``. ``use_cache=False`` sends every item
        upstream and stores nothing.

        The gateway queues calls for a scheduler slot: ``admit`` checks the
        budget and queues this request's own call (only when some item is
        missing; what it raises reaches this request alone), its ticket is
        passed to ``send``, and ``join`` adds this request to the ticket of
        another call that is already computing one of the items."""
        out = ItemOutcome(inputs=len(items))
        found: dict[str, tuple[V, int]] = {}
        waits: dict[str, _Pending] = {}
        missing: dict[str, Any] = {}
        for key, item in zip(keys, items, strict=True):
            if key in found or key in waits or key in missing:
                out.duplicates += 1
                continue
            entry = self.cache.get(key) if use_cache else None
            if entry is not None:
                found[key] = entry
                out.hits += 1
            elif use_cache and key in self._inflight and self._inflight[key].joinable:
                waits[key] = self._inflight[key]
                out.coalesced += 1
            else:
                missing[key] = item
        # one claim per queued call of another request, however many inputs it shares
        joined: dict[int, tuple[Claim, _Pending]] = {}
        for pending in waits.values():
            if join is not None and pending.ticket is not None and id(pending.ticket) not in joined:
                joined[id(pending.ticket)] = (join(pending.ticket), pending)
        claims = [claim for claim, _ in joined.values()]
        if missing:
            own = admit() if admit is not None else None
            ticket = None if own is None else own.ticket
            if own is not None:
                claims.append(own)
            loop = asyncio.get_running_loop()
            futures = {k: loop.create_future() for k in missing}
            if use_cache:  # before the task starts, so the next request sees them
                self._inflight.update({k: _Pending(fut, ticket, out) for k, fut in futures.items()})
            # A task of its own: if this request is cancelled, the requests
            # waiting on its items still get their values.
            call = asyncio.create_task(
                self._fetch(send, weigh, ticket, missing, futures, out, use_cache)
            )
            # if this request is shed below, nobody awaits the call: its error
            # has already reached the futures
            call.add_done_callback(lambda done: done.cancelled() or done.exception())
        for claim in claims:
            await claim.wait()
        if missing:
            found.update(await (asyncio.shield(call) if use_cache else call))
        for key, pending in waits.items():
            found[key] = await asyncio.shield(pending.value)
        for claim, pending in joined.values():
            if claim.pays:  # the request that started the call was shed
                shared = sum(1 for p in waits.values() if p.ticket is claim.ticket)
                out.coalesced -= shared
                out.upstream += shared
                out.upstream_tokens += pending.out.upstream_tokens
        return found, out

    async def _fetch(
        self,
        send: SendFn[V],
        weigh: Callable[[Any], int],
        ticket: Ticket | None,
        missing: dict[str, Any],
        futures: dict[str, asyncio.Future[tuple[V, int]]],
        out: ItemOutcome,
        use_cache: bool,
    ) -> dict[str, tuple[V, int]]:
        try:
            values, used = await send(list(missing.values()), ticket)
            if len(values) != len(missing):
                raise ValueError(f"{len(values)} values for {len(missing)} items")
            weights = [weigh(item) for item in missing.values()]
            total = int(used) if used is not None else sum(weights)
        except Exception as exc:
            for fut in futures.values():
                fut.set_exception(exc)
                fut.exception()  # mark retrieved: waiters own the error
            raise
        finally:
            if use_cache:
                for k, fut in futures.items():
                    if k in self._inflight and self._inflight[k].value is fut:
                        del self._inflight[k]
        self.upstream_calls += 1
        out.upstream = len(missing)  # before the futures: a joined request may read these
        out.upstream_tokens = total
        scale = total / max(1, sum(weights))
        result = {}
        for (key, _), value, weight in zip(missing.items(), values, weights, strict=True):
            entry = (value, max(1, round(weight * scale)))
            result[key] = entry
            futures[key].set_result(entry)
            if use_cache:
                self.cache.put(key, value, entry[1])
        return result

    def _tally(self, out: ItemOutcome) -> None:
        t = self.totals
        t.inputs += out.inputs
        t.hits += out.hits
        t.coalesced += out.coalesced
        t.duplicates += out.duplicates
        t.upstream += out.upstream
        t.upstream_tokens += out.upstream_tokens

    def stats(self) -> dict[str, Any]:
        t = self.totals
        return {
            "requests": self.requests,
            "inputs": t.inputs,
            "hits": t.hits,
            "coalesced": t.coalesced,
            "duplicates": t.duplicates,
            "upstream_inputs": t.upstream,
            "upstream_calls": self.upstream_calls,
            "upstream_tokens": t.upstream_tokens,
            "entries": len(self.cache),
            "evictions": self.cache.evictions,
            "input_hit_rate": (t.inputs - t.upstream) / t.inputs if t.inputs else 0.0,
        }

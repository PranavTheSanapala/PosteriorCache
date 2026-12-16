"""Spread gateway misses over several backend replicas.

A ``ReplicaRouter`` is itself a :class:`~.backends.Backend`, so the gateway
app does not need to know whether one server or a fleet sits behind it.

Policies:

* ``round_robin``: the classic load balancer, blind to prompts.
* ``least_loaded``: send to the replica with the fewest requests in flight.
* ``cache_aware``: SGLang-router style. The router keeps an approximate copy
  of each replica's KV prefix cache (the chained block hashes of the prompts
  it sent there, LRU-bounded) and sends a prompt to the replica that already
  holds its longest prefix, so the replica skips that prefill. When no replica
  matches at least ``cache_threshold`` of the prompt, or the fleet is
  imbalanced (max in-flight minus min above ``balance_abs`` and above
  ``balance_rel`` times min), it falls back to least loaded (ties to the
  replica with the smallest cached tree), which spreads new prefixes over the
  fleet and keeps one hot prefix from piling onto a single replica.
"""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .backends import Backend, ChatRequest, ChatResponse, prefix_blocks, prompt_text

POLICIES = ("round_robin", "least_loaded", "cache_aware")


class _ReplicaState:
    def __init__(self, max_blocks: int):
        self.max_blocks = max_blocks
        self.blocks: OrderedDict[str, None] = OrderedDict()
        self.in_flight = 0
        self.requests = 0

    def match(self, blocks: list[str]) -> int:
        n = 0
        for h in blocks:
            if h not in self.blocks:
                break
            n += 1
        return n

    def insert(self, blocks: list[str]) -> None:
        for h in blocks:
            self.blocks[h] = None
            self.blocks.move_to_end(h)
        while len(self.blocks) > self.max_blocks:
            self.blocks.popitem(last=False)


class ReplicaRouter:
    def __init__(
        self,
        backends: Sequence[Backend],
        policy: str = "cache_aware",
        cache_threshold: float = 0.3,
        balance_abs: int = 4,
        balance_rel: float = 1.5,
        tree_blocks: int = 50_000,
    ):
        if not backends:
            raise ValueError("ReplicaRouter needs at least one backend")
        if policy not in POLICIES:
            raise ValueError(f"unknown routing policy {policy!r}; pick one of {POLICIES}")
        self.backends = list(backends)
        self.policy = policy
        self.cache_threshold = cache_threshold
        self.balance_abs = balance_abs
        self.balance_rel = balance_rel
        self.replicas = [_ReplicaState(tree_blocks) for _ in self.backends]
        self._rr = itertools.cycle(range(len(self.backends)))
        self.affinity_routes = 0
        self.balanced_routes = 0

    def _least_loaded(self, by_cache: bool = False) -> int:
        """Fewest in-flight requests; ties go to the replica with the smallest
        cached tree (``by_cache``, so new prefixes spread out over the fleet)
        or else the fewest requests served."""

        def key(i: int) -> tuple[int, int, int]:
            r = self.replicas[i]
            return (r.in_flight, len(r.blocks) if by_cache else r.requests, i)

        return min(range(len(self.replicas)), key=key)

    def _imbalanced(self) -> bool:
        loads = [r.in_flight for r in self.replicas]
        lo, hi = min(loads), max(loads)
        return hi - lo > self.balance_abs and hi > self.balance_rel * lo

    def choose(self, body: ChatRequest) -> tuple[int, list[str]]:
        """Pick a replica index for ``body``; also return its block hashes."""
        if self.policy == "round_robin":
            return next(self._rr), []
        if self.policy == "least_loaded":
            return self._least_loaded(), []
        blocks = prefix_blocks(prompt_text(body))
        if blocks and not self._imbalanced():
            matches = [r.match(blocks) for r in self.replicas]
            best = max(matches)
            if best / len(blocks) >= self.cache_threshold:
                # Ties on the longest match go to the less loaded replica.
                i = min(
                    (i for i, m in enumerate(matches) if m == best),
                    key=lambda i: (self.replicas[i].in_flight, i),
                )
                self.affinity_routes += 1
                return i, blocks
        self.balanced_routes += 1
        return self._least_loaded(by_cache=True), blocks

    def _start(self, body: ChatRequest) -> int:
        i, blocks = self.choose(body)
        r = self.replicas[i]
        r.in_flight += 1
        r.requests += 1
        if blocks:
            r.insert(blocks)
        return i

    async def complete(self, body: ChatRequest) -> ChatResponse:
        i = self._start(body)
        try:
            return await self.backends[i].complete(body)
        finally:
            self.replicas[i].in_flight -= 1

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        i = self._start(body)
        try:
            async for chunk in self.backends[i].stream(body):
                yield chunk
        finally:
            self.replicas[i].in_flight -= 1

    def stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "affinity_routes": self.affinity_routes,
            "balanced_routes": self.balanced_routes,
            "replicas": [
                {"requests": r.requests, "in_flight": r.in_flight} for r in self.replicas
            ],
        }

    async def aclose(self) -> None:
        for b in self.backends:
            close = getattr(b, "aclose", None)
            if close is not None:
                await close()

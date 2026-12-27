"""Least-frequently-used prefix cache, a baseline for comparison.

Liu et al. ("When Fancy Eviction Fails", arXiv 2609.28870) argue that LFU
underperforms LRU for LLM prefixes because access counts track how long a
session ran, not when the prefix will be needed next. This class lets the
simulator test that claim.
"""

from __future__ import annotations

import itertools

from ..workload import Request


class LFUPrefixCache:
    """Caches whole shared prefixes; evicts the lowest hit count (ties: oldest)."""

    def __init__(self, capacity_tokens: int):
        if capacity_tokens < 0:
            raise ValueError("capacity_tokens must be non-negative")
        self.capacity_tokens = capacity_tokens
        self.used_tokens = 0
        self.evictions = 0
        self._size: dict[int, int] = {}
        self._freq: dict[int, int] = {}  # survives eviction, like classic LFU
        self._last: dict[int, int] = {}
        self._clock = itertools.count()

    def __contains__(self, prefix_id: int) -> bool:
        return prefix_id in self._size

    def __len__(self) -> int:
        return len(self._size)

    def lookup(self, request: Request, now: float) -> int:
        pid = request.prefix_id
        self._freq[pid] = self._freq.get(pid, 0) + 1
        self._last[pid] = next(self._clock)
        size = self._size.get(pid)
        if size is None or size < request.prefix_len:
            return 0
        return request.prefix_len

    def insert(self, request: Request, now: float) -> None:
        pid, size = request.prefix_id, request.prefix_len
        if size > self.capacity_tokens or pid in self._size:
            return
        while self.used_tokens + size > self.capacity_tokens:
            victim = min(self._size, key=lambda k: (self._freq.get(k, 0), self._last.get(k, 0)))
            self.used_tokens -= self._size.pop(victim)
            self.evictions += 1
        self._size[pid] = size
        self.used_tokens += size

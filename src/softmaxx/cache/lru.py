"""Least-recently-used prefix cache with a token-capacity budget."""

from __future__ import annotations

from collections import OrderedDict

from ..workload import Request


class LRUPrefixCache:
    """Caches whole shared prefixes; evicts the least recently used one when full.

    Capacity is measured in tokens, a proxy for the GPU memory the prefix's KV
    cache occupies.
    """

    def __init__(self, capacity_tokens: int):
        if capacity_tokens < 0:
            raise ValueError("capacity_tokens must be non-negative")
        self.capacity_tokens = capacity_tokens
        self._entries: OrderedDict[int, int] = OrderedDict()  # prefix_id -> tokens
        self.used_tokens = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __contains__(self, prefix_id: int) -> bool:
        return prefix_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, request: Request, now: float) -> int:
        tokens = self._entries.get(request.prefix_id)
        if tokens is None or tokens < request.prefix_len:
            self.misses += 1
            return 0
        self._entries.move_to_end(request.prefix_id)
        self.hits += 1
        return request.prefix_len

    def insert(self, request: Request, now: float) -> None:
        pid, size = request.prefix_id, request.prefix_len
        if size > self.capacity_tokens:
            return
        if pid in self._entries:
            self.used_tokens -= self._entries.pop(pid)
        while self.used_tokens + size > self.capacity_tokens:
            _, evicted = self._entries.popitem(last=False)
            self.used_tokens -= evicted
            self.evictions += 1
        self._entries[pid] = size
        self.used_tokens += size

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

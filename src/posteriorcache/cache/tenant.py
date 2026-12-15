"""Multi-tenant prefix cache that stops noisy neighbours from evicting warm tenants.

With one shared LRU, a tenant flooding the cache with new prefixes (a batch
job, a scraper) evicts every other tenant's hot system prompts: the tenant
that caused the eviction is not the one that pays for it. Following the
admission-responsibility idea of PrefixShield (Wang & Buyya,
arXiv 2608.01657), each tenant is entitled to a fair share of capacity, and
when room is needed the victim is taken from the tenant furthest over its
share, starting with the inserting tenant itself. Idle capacity is still
usable by anyone (shares are only enforced under pressure).
"""

from __future__ import annotations

from collections import OrderedDict

from ..workload import Request


class TenantFairCache:
    def __init__(self, capacity_tokens: int, weights: dict[str, float] | None = None):
        if capacity_tokens < 0:
            raise ValueError("capacity_tokens must be non-negative")
        self.capacity_tokens = capacity_tokens
        self.weights = weights or {}
        # tenant -> LRU of prefix_id -> tokens
        self._lru: dict[str, OrderedDict[int, int]] = {}
        self._usage: dict[str, int] = {}
        self.used_tokens = 0
        self.evictions_by_tenant: dict[str, int] = {}

    def __contains__(self, prefix_id: int) -> bool:
        return any(prefix_id in lru for lru in self._lru.values())

    def share(self, tenant: str) -> float:
        tenants = set(self._lru) | {tenant}
        total = sum(self.weights.get(t, 1.0) for t in tenants)
        return self.capacity_tokens * self.weights.get(tenant, 1.0) / total

    def lookup(self, request: Request, now: float) -> int:
        lru = self._lru.get(request.tenant)
        if lru is None or lru.get(request.prefix_id, 0) < request.prefix_len:
            return 0
        lru.move_to_end(request.prefix_id)
        return request.prefix_len

    def insert(self, request: Request, now: float) -> None:
        tenant, pid, size = request.tenant, request.prefix_id, request.prefix_len
        if size > self.capacity_tokens:
            return
        lru = self._lru.setdefault(tenant, OrderedDict())
        self._usage.setdefault(tenant, 0)
        if pid in lru:
            lru.move_to_end(pid)
            return
        while self.used_tokens + size > self.capacity_tokens:
            victim = self._victim_tenant(tenant, size)
            _, freed = self._lru[victim].popitem(last=False)
            self._usage[victim] -= freed
            self.used_tokens -= freed
            self.evictions_by_tenant[victim] = self.evictions_by_tenant.get(victim, 0) + 1
        lru[pid] = size
        self._usage[tenant] += size
        self.used_tokens += size

    def _victim_tenant(self, inserting: str, size: int) -> str:
        # The inserting tenant pays first if this insert puts it over its share.
        if self._lru[inserting] and self._usage[inserting] + size > self.share(inserting):
            return inserting
        candidates = [t for t, lru in self._lru.items() if lru]
        return max(candidates, key=lambda t: self._usage[t] - self.share(t))

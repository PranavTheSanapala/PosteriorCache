"""Workload-aware eviction: evict the prefix least likely to be reused soon.

LRU treats every entry alike: an idle chat prefix and an idle one-shot batch
prompt age at the same rate. Wang et al. ("KVCache Cache in the Wild", USENIX
ATC 2025) find that reuse probability and reuse gap differ sharply by request
category, and that eviction keyed on per-category reuse distributions beats
LRU. :class:`PosteriorEvictionCache` does that with the same Beta-Bernoulli
:class:`~posteriorcache.cache.posterior.ReuseModel` used for admission:

* ``p`` = posterior probability that the key is reused within the horizon
  (key history shrunk toward its category's rate).
* Reuse gaps of a category are modelled as exponential with the category's
  observed mean gap ``g``, so after ``age`` seconds idle the entry is still
  "live" with probability ``p S / (p S + 1 - p)`` where ``S = exp(-age / g)``.
* Score = P(live) * P(next hit within the horizon | live)
  = ``p_live * (1 - exp(-horizon / g))``. The lowest score is evicted; ties
  go to the least recently used entry.

Each hit saves as many tokens as the entry occupies, so the score is already
per token and needs no size normalization.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable

from ..workload import Request
from .posterior import ReuseModel, prefix_key


class PosteriorEvictionCache:
    """Whole-prefix cache with per-category posterior eviction."""

    def __init__(
        self,
        capacity_tokens: int,
        *,
        horizon: float = 60.0,
        prior_strength: float = 4.0,
        key: Callable[[Request], Hashable] = prefix_key,
    ):
        if capacity_tokens < 0:
            raise ValueError("capacity_tokens must be non-negative")
        self.capacity_tokens = capacity_tokens
        self.key = key
        self.model = ReuseModel(horizon, prior_strength)
        self.used_tokens = 0
        self.evictions = 0
        self.hits = 0
        self.misses = 0
        self._size: dict[int, int] = {}  # prefix_id -> tokens
        self._meta: dict[int, tuple[Hashable, str]] = {}  # prefix_id -> (key, category)
        self._last: dict[int, tuple[float, int]] = {}  # prefix_id -> (time, tiebreak)
        self._clock = itertools.count()

    def __contains__(self, prefix_id: int) -> bool:
        return prefix_id in self._size

    def __len__(self) -> int:
        return len(self._size)

    def lookup(self, request: Request, now: float) -> int:
        self.model.observe(self.key(request), request.category, now)
        pid = request.prefix_id
        size = self._size.get(pid)
        if size is None or size < request.prefix_len:
            self.misses += 1
            return 0
        self._last[pid] = (now, next(self._clock))
        self.hits += 1
        return request.prefix_len

    def score(self, prefix_id: int, now: float) -> float:
        """Probability the cached entry is hit again within the horizon."""
        key, category = self._meta[prefix_id]
        p = self.model.probability(key, category).mean
        gap = self.model.mean_gap(category)
        age = max(now - self._last[prefix_id][0], 0.0)
        survive = p * math.exp(-age / gap)
        p_live = survive / (survive + (1 - p)) if survive > 0 else 0.0
        return p_live * (1 - math.exp(-self.model.horizon / gap))

    def insert(self, request: Request, now: float) -> None:
        pid, size = request.prefix_id, request.prefix_len
        if size > self.capacity_tokens:
            return
        if pid in self._size:
            self.used_tokens -= self._size.pop(pid)
        while self.used_tokens + size > self.capacity_tokens:
            victim = min(self._size, key=lambda k: (self.score(k, now), self._last[k][1]))
            self.used_tokens -= self._size.pop(victim)
            del self._meta[victim], self._last[victim]
            self.evictions += 1
        self._size[pid] = size
        self._meta[pid] = (self.key(request), request.category)
        self._last[pid] = (now, next(self._clock))
        self.used_tokens += size

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

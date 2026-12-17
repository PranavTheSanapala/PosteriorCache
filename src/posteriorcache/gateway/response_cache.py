"""Exact-match response cache for the gateway, with posterior-driven admission.

Only deterministic requests are cacheable (temperature 0 and no sampling
seed tricks). Keys are a hash of the canonical JSON of the fields that change
the output, so key order in the client's JSON does not matter.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Callable

from ..cache.posterior import ReuseModel
from .backends import ChatRequest, ChatResponse

# Fields that affect the completion; everything else (user, metadata) is ignored.
KEY_FIELDS = (
    "model", "messages", "max_tokens", "temperature", "top_p", "stop", "tools",
    "tool_choice", "response_format", "seed", "n",
)


def is_cacheable(body: ChatRequest) -> bool:
    """Deterministic requests can be cached. ``stream`` is not part of the
    key: a streamed request and a plain one share the same cache entry."""
    if body.get("n", 1) != 1:
        return False
    return body.get("temperature", 1.0) == 0


def request_key(body: ChatRequest) -> str:
    canonical = json.dumps(
        {k: body[k] for k in KEY_FIELDS if k in body}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class ResponseCache:
    """LRU response cache with optional Bayesian admission.

    With ``admission_threshold`` set, a response is stored only if the
    posterior probability that its request repeats within ``horizon`` seconds
    clears the threshold; the prior is learned per category (for example the
    API key or an ``X-PosteriorCache-Category`` header).

    Every entry has an ``owner`` (the tenant that paid for it). With
    ``fair_share`` on, a full cache evicts the least recently used entry of
    the owner holding the most entries, so one tenant's flood of one-off
    prompts cannot push every other tenant's hot answers out; without it,
    eviction is plain global LRU.
    """

    def __init__(
        self,
        max_entries: int = 10_000,
        ttl_s: float = 3600.0,
        admission_threshold: float | None = None,
        horizon: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        fair_share: bool = False,
    ):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.admission_threshold = admission_threshold
        self.model = ReuseModel(horizon=horizon)
        self.clock = clock
        self.fair_share = fair_share
        self._entries: OrderedDict[str, tuple[float, ChatResponse, str]] = OrderedDict()
        self._by_owner: dict[str, OrderedDict[str, None]] = {}
        self.hits = self.misses = self.admitted = self.rejected = self.evicted = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str, category: str = "default") -> ChatResponse | None:
        now = self.clock()
        self.model.observe(key, category, now)
        entry = self._entries.get(key)
        if entry is None or now - entry[0] > self.ttl_s:
            if entry is not None:
                self._remove(key)
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self._by_owner[entry[2]].move_to_end(key)
        self.hits += 1
        return entry[1]

    def put(
        self, key: str, response: ChatResponse, category: str = "default", owner: str = "default"
    ) -> bool:
        if self.admission_threshold is not None:
            p = self.model.probability(key, category).mean
            if p < self.admission_threshold:
                self.rejected += 1
                return False
        if key in self._entries:
            self._remove(key)
        self._entries[key] = (self.clock(), response, owner)
        self._by_owner.setdefault(owner, OrderedDict())[key] = None
        while len(self._entries) > self.max_entries:
            self._evict_one()
        self.admitted += 1
        return True

    def _remove(self, key: str) -> None:
        _, _, owner = self._entries.pop(key)
        keys = self._by_owner[owner]
        del keys[key]
        if not keys:
            del self._by_owner[owner]

    def _evict_one(self) -> None:
        if self.fair_share:
            # Largest owner pays; ties go to the owner whose oldest entry is oldest.
            biggest = max(len(keys) for keys in self._by_owner.values())
            for key in self._entries:  # global LRU order
                if len(self._by_owner[self._entries[key][2]]) == biggest:
                    break
        else:
            key = next(iter(self._entries))
        self._remove(key)
        self.evicted += 1

    def owner_entries(self) -> dict[str, int]:
        return {owner: len(keys) for owner, keys in sorted(self._by_owner.items())}

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "evicted": self.evicted,
            "fair_share": self.fair_share,
            "owners": self.owner_entries(),
        }

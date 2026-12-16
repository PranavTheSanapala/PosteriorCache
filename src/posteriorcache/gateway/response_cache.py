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
    """

    def __init__(
        self,
        max_entries: int = 10_000,
        ttl_s: float = 3600.0,
        admission_threshold: float | None = None,
        horizon: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.admission_threshold = admission_threshold
        self.model = ReuseModel(horizon=horizon)
        self.clock = clock
        self._entries: OrderedDict[str, tuple[float, ChatResponse]] = OrderedDict()
        self.hits = self.misses = self.admitted = self.rejected = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str, category: str = "default") -> ChatResponse | None:
        now = self.clock()
        self.model.observe(key, category, now)
        entry = self._entries.get(key)
        if entry is None or now - entry[0] > self.ttl_s:
            if entry is not None:
                del self._entries[key]
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[1]

    def put(self, key: str, response: ChatResponse, category: str = "default") -> bool:
        if self.admission_threshold is not None:
            p = self.model.probability(key, category).mean
            if p < self.admission_threshold:
                self.rejected += 1
                return False
        self._entries[key] = (self.clock(), response)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self.admitted += 1
        return True

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
            "admitted": self.admitted,
            "rejected": self.rejected,
        }

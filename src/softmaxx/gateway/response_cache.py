"""Exact-match response cache for the gateway, with posterior-driven admission.

Only deterministic requests are cacheable (temperature 0 and no sampling
seed tricks). Keys are a hash of the canonical JSON of the fields that change
the output, so key order in the client's JSON does not matter.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

from ..cache.posterior import BetaPosterior, ReuseModel
from .backends import ChatRequest, ChatResponse
from .snapshot_file import Snapshot, write_snapshot

# Fields that cannot change the completion. Everything else is part of the key,
# so an option this gateway has never heard of costs a miss, not a wrong answer.
IGNORED_FIELDS = frozenset({
    "stream", "stream_options", "user", "metadata", "store", "service_tier",
    "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options",
})

SNAPSHOT_VERSION = 1
# Questions whose repeats are remembered, for each answer kept. A few hundred bytes each.
KEYS_PER_ENTRY = 10
# Categories are named by a request header. One that was not used for longest is forgotten.
MAX_CATEGORIES = 1000


def is_cacheable(body: ChatRequest) -> bool:
    """Deterministic requests can be cached. ``stream`` is not part of the
    key: a streamed request and a plain one share the same cache entry."""
    if body.get("n") not in (None, 1):
        return False
    return body.get("temperature", 1.0) == 0


def key_fields(body: ChatRequest) -> dict[str, Any]:
    """The part of a request that decides its answer. ``max_completion_tokens``
    is the current name of ``max_tokens``; both spellings give the same key.
    An explicit null means the default, as if the field were absent."""
    out = {k: v for k, v in body.items() if k not in IGNORED_FIELDS and v is not None}
    if "max_completion_tokens" in out:
        out["max_tokens"] = out.pop("max_completion_tokens")
    if out.get("n") == 1:
        del out["n"]  # the default
    return out


def request_key(body: ChatRequest) -> str:
    canonical = json.dumps(key_fields(body), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class ResponseCache:
    """LRU response cache with optional Bayesian admission.

    With ``admission_threshold`` set, a response is stored only if the
    posterior probability that its request repeats within ``horizon`` seconds
    clears the threshold; the prior is learned per category (for example the
    API key or an ``X-Softmaxx-Category`` header).

    Every entry has an ``owner`` (the tenant that paid for it). With
    ``fair_share`` on, a full cache evicts the least recently used entry of
    the owner holding the most entries, so one tenant's flood of one-off
    prompts cannot push every other tenant's hot answers out; without it,
    eviction is plain global LRU.

    Entries live for ``ttl_s`` seconds unless :meth:`put` is given a shorter
    per-entry ``ttl``. :meth:`lookup` can also demand freshness per request
    (``max_age``): an older entry is a miss for that caller only and stays
    cached for callers that accept it.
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
        self.model = ReuseModel(
            horizon=horizon, max_keys=KEYS_PER_ENTRY * max_entries, max_categories=MAX_CATEGORIES
        )
        self.clock = clock
        self.fair_share = fair_share
        # key -> (stored at, response, owner, ttl seconds)
        self._entries: OrderedDict[str, tuple[float, ChatResponse, str, float]] = OrderedDict()
        self._by_owner: dict[str, OrderedDict[str, None]] = {}
        self.hits = self.misses = self.admitted = self.rejected = self.evicted = 0
        self.stale = 0  # misses only because the caller's max_age was exceeded

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str, category: str = "default") -> ChatResponse | None:
        found = self.lookup(key, category)
        return None if found is None else found[0]

    def lookup(
        self, key: str, category: str = "default", max_age: float | None = None
    ) -> tuple[ChatResponse, float] | None:
        """(response, age in seconds) for a live entry, else None.

        With ``max_age`` set, an entry older than that is a miss for this
        call (counted as ``stale``) but is kept for other callers."""
        now = self.clock()
        self.model.observe(key, category, now)
        entry = self._entries.get(key)
        if entry is None or now - entry[0] > entry[3]:
            if entry is not None:
                self._remove(key)
            self.misses += 1
            return None
        age = now - entry[0]
        if max_age is not None and age > max_age:
            self.misses += 1
            self.stale += 1
            return None
        self._entries.move_to_end(key)
        self._by_owner[entry[2]].move_to_end(key)
        self.hits += 1
        return entry[1], age

    def peek(self, key: str, max_age: float | None = None) -> float | None:
        """Age in seconds of what :meth:`glance` finds, else None."""
        found = self.glance(key, max_age)
        return None if found is None else found[1]

    def glance(self, key: str, max_age: float | None = None) -> tuple[ChatResponse, float] | None:
        """What ``lookup`` would serve for ``key``. Read-only: no counters, no
        recency update and no reuse evidence, so previews never inflate hit
        rates or admission."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        age = self.clock() - entry[0]
        if age > entry[3] or (max_age is not None and age > max_age):
            return None
        return entry[1], age

    def put(
        self,
        key: str,
        response: ChatResponse,
        category: str = "default",
        owner: str = "default",
        ttl: float | None = None,
        age: float = 0.0,
    ) -> bool:
        """Offer a response to the cache. ``ttl`` shortens this entry's
        lifetime below the cache-wide ``ttl_s`` (it can never extend it).
        ``age`` is how old the response already is, if it was not just made."""
        if self.admission_threshold is not None:
            p = self.model.probability(key, category).mean
            if p < self.admission_threshold:
                self.rejected += 1
                return False
        if key in self._entries:
            self._remove(key)
        lifetime = self.ttl_s if ttl is None else max(0.0, min(ttl, self.ttl_s))
        self._entries[key] = (self.clock() - age, response, owner, lifetime)
        self._by_owner.setdefault(owner, OrderedDict())[key] = None
        while len(self._entries) > self.max_entries:
            self._evict_one()
        self.admitted += 1
        return True

    def _remove(self, key: str) -> None:
        owner = self._entries.pop(key)[2]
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

    def snapshot(self) -> Snapshot:
        """The live entries and the learned per-category reuse priors as of
        now, ready to be written as JSON lines.

        Entries keep their age rather than their timestamp, because the cache
        clock is monotonic and does not survive a restart."""
        now = self.clock()
        header = json.dumps(
            {
                "version": SNAPSHOT_VERSION,
                "priors": {
                    cat: [post.alpha, post.beta] for cat, post in self.model.categories.items()
                },
            },
            separators=(",", ":"),
        )
        live = [(k, e) for k, e in self._entries.items() if now - e[0] <= e[3]]  # LRU first

        def lines() -> Iterator[str]:
            yield header
            for key, (stored, response, owner, ttl) in live:
                line = {"key": key, "age": now - stored, "owner": owner, "response": response}
                if ttl != self.ttl_s:
                    line["ttl"] = ttl
                yield json.dumps(line, separators=(",", ":"))

        return Snapshot(len(live), lines())

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically. Returns the number
        of entries written."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str]) -> int:
        """Restore a snapshot written by :meth:`save`, keeping LRU order and
        ages, skipping entries that have expired and the posterior admission
        check (they were admitted before). A missing file loads nothing.
        Returns the number of entries restored."""
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        now = self.clock()
        restored = 0
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != SNAPSHOT_VERSION:
                raise ValueError(f"unsupported cache snapshot version: {header.get('version')!r}")
            for cat, (alpha, beta) in header.get("priors", {}).items():
                self.model.categories.use(cat, partial(BetaPosterior, alpha, beta))
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                age = float(entry["age"])
                ttl = min(float(entry.get("ttl", self.ttl_s)), self.ttl_s)
                if age > ttl or entry["key"] in self._entries:
                    continue
                owner = entry.get("owner", "default")
                self._entries[entry["key"]] = (now - age, entry["response"], owner, ttl)
                self._by_owner.setdefault(owner, OrderedDict())[entry["key"]] = None
                restored += 1
        while len(self._entries) > self.max_entries:
            self._evict_one()
        return restored

    def owner_entries(self) -> dict[str, int]:
        return {owner: len(keys) for owner, keys in sorted(self._by_owner.items())}

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "stale": self.stale,
            "hit_rate": self.hits / total if total else 0.0,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "evicted": self.evicted,
            "fair_share": self.fair_share,
            "owners": self.owner_entries(),
            "reuse_records": self.model.records,
        }

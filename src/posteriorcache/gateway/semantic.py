"""Semantic cache: serve near-duplicate prompts from a cached response.

Users often ask the same question in slightly different words ("how do I
reset my password?" / "how can I reset my password"). An exact-match cache
misses these. The semantic cache embeds the final user message and returns a
cached response when cosine similarity to a previous message clears a
threshold, but only among requests whose everything-else (model, system prompt,
earlier turns, sampling settings) is identical.

The default embedder is a dependency-free hashed character n-gram vector,
which catches rewordings and typos but not true paraphrases; pass any
``Embedder`` (for example a sentence-transformers model) for that.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from typing import Protocol, Sequence

from .backends import ChatRequest, ChatResponse
from .response_cache import KEY_FIELDS

Vector = dict[int, float]


class Embedder(Protocol):
    def __call__(self, text: str) -> Vector: ...


class NgramEmbedder:
    """L2-normalised hashed character n-gram counts (a sparse vector)."""

    def __init__(self, n: int = 3, dims: int = 1 << 18):
        self.n = n
        self.dims = dims

    def __call__(self, text: str) -> Vector:
        text = " " + re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip() + " "
        text = re.sub(r"\s+", " ", text)
        vec: Vector = {}
        for i in range(max(1, len(text) - self.n + 1)):
            gram = text[i : i + self.n]
            h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
            idx = h % self.dims
            vec[idx] = vec.get(idx, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}


def cosine(a: Vector, b: Vector) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _scoped(parts: tuple[str, str] | None, namespace: str) -> tuple[str, str] | None:
    if parts is None or not namespace:
        return parts
    return f"{namespace}\x00{parts[0]}", parts[1]


def split_request(body: ChatRequest) -> tuple[str, str] | None:
    """Return (context key, last user message), or None if not applicable."""
    messages: Sequence[dict] = body.get("messages") or []
    if not messages or messages[-1].get("role") != "user":
        return None
    last = messages[-1].get("content")
    if not isinstance(last, str):
        return None
    context = {k: body[k] for k in KEY_FIELDS if k in body and k != "messages"}
    context["history"] = list(messages[:-1])
    key = hashlib.sha256(
        json.dumps(context, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return key, last


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.9,
        max_entries: int = 5_000,
        embedder: Embedder | None = None,
    ):
        self.threshold = threshold
        self.max_entries = max_entries
        self.embed = embedder or NgramEmbedder()
        # (context key, message) -> (vector, response), in LRU order
        self._entries: OrderedDict[tuple[str, str], tuple[Vector, ChatResponse]] = OrderedDict()
        self._by_context: dict[str, set[tuple[str, str]]] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, body: ChatRequest, namespace: str = "") -> tuple[ChatResponse, float] | None:
        """``namespace`` (for example a tenant id) partitions the cache: a
        lookup only matches entries stored under the same namespace."""
        parts = _scoped(split_request(body), namespace)
        if parts is None:
            return None
        context, message = parts
        query = self.embed(message)
        best, best_sim = None, self.threshold
        for entry_key in self._by_context.get(context, ()):
            vec, _ = self._entries[entry_key]
            sim = cosine(query, vec)
            if sim >= best_sim:
                best, best_sim = entry_key, sim
        if best is None:
            self.misses += 1
            return None
        self._entries.move_to_end(best)
        self.hits += 1
        return self._entries[best][1], best_sim

    def put(self, body: ChatRequest, response: ChatResponse, namespace: str = "") -> None:
        parts = _scoped(split_request(body), namespace)
        if parts is None:
            return
        self._entries[parts] = (self.embed(parts[1]), response)
        self._entries.move_to_end(parts)
        self._by_context.setdefault(parts[0], set()).add(parts)
        while len(self._entries) > self.max_entries:
            old, _ = self._entries.popitem(last=False)
            bucket = self._by_context[old[0]]
            bucket.discard(old)
            if not bucket:
                del self._by_context[old[0]]

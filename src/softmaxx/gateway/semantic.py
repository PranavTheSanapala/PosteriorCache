"""Semantic cache: serve near-duplicate prompts from a cached response.

Users often ask the same question in slightly different words ("how do I
reset my password?" / "how can I reset my password"). An exact-match cache
misses these. The semantic cache embeds the final user message and returns a
cached response when cosine similarity to a previous message clears a
threshold, but only among requests whose everything-else (model, system prompt,
earlier turns, sampling settings, attached images) is identical.

The default embedder is a dependency-free hashed character n-gram vector,
which catches rewordings and typos but not true paraphrases; pass any
``Embedder`` (for example a sentence-transformers model) for that.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol

from .backends import ChatRequest, ChatResponse
from .media import is_text, part_digest
from .response_cache import key_fields
from .snapshot_file import Snapshot, write_snapshot
from .verified import VerifiedThreshold

Vector = dict[int, float]
SEMANTIC_SNAPSHOT_VERSION = 1


class Embedder(Protocol):
    """Text to a sparse vector of length 1, so that a dot product is a cosine."""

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
    # fsum is exactly rounded, so the result does not change with Python's
    # sum() implementation (3.12+ compensates, 3.10/3.11 do not).
    return math.fsum(v * b.get(k, 0.0) for k, v in a.items())


def _scoped(parts: tuple[str, str] | None, namespace: str) -> tuple[str, str] | None:
    if parts is None or not namespace:
        return parts
    return f"{namespace}\x00{parts[0]}", parts[1]


# From the first document to the last. What lies between two of them is taken
# along: better to miss a reworded question than to mix up documents.
DOCUMENTS = re.compile(r"<(document|search_result)>.*</(document|search_result)>", re.DOTALL)


def split_request(body: ChatRequest) -> tuple[str, str] | None:
    """Return (context key, last user message), or None if not applicable.

    Images and other media in the last message belong to the context: only
    the wording of a question may differ, never the picture it is about. So do
    documents in ``<document>`` tags, as the gateway writes them: next to a
    long document, two different questions look nearly the same."""
    messages: Sequence[dict] = body.get("messages") or []
    if not messages or messages[-1].get("role") != "user":
        return None
    last, layout = messages[-1].get("content"), None
    if isinstance(last, list):
        texts = [p.get("text") for p in last if is_text(p)]
        if not texts or not all(isinstance(t, str) for t in texts):
            return None
        # where the text goes among the media, and options set on a text part
        layout = [
            {k: v for k, v in p.items() if k != "text"} if is_text(p) else part_digest(p) for p in last
        ]
        last = "\n".join(texts)
    if not isinstance(last, str):
        return None
    documents = DOCUMENTS.search(last)
    if documents:
        last = (last[: documents.start()] + last[documents.end() :]).strip()
        if not last:
            return None
    context = {k: v for k, v in key_fields(body).items() if k != "messages"}
    context["history"] = list(messages[:-1])
    if documents:
        context["documents"] = documents.group()
    if layout is not None and any(p != {"type": "text"} for p in layout):
        context["layout"] = layout  # plain text in parts is the same as a string
    key = hashlib.sha256(
        json.dumps(context, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return key, last


class _Bucket:
    """The vectors of one context, searched for the nearest to a query.

    Comparing the query with every stored vector takes milliseconds per
    thousand entries, on the event loop that serves everyone else. Sparse
    vectors share few dimensions, so past ``INDEX_FROM`` entries the bucket
    keeps, per dimension, the entries that use it, and only touches those."""

    INDEX_FROM = 32

    def __init__(self) -> None:
        self.vectors: dict[str, Vector] = {}
        self._index: dict[int, dict[str, float]] | None = None

    def __len__(self) -> int:
        return len(self.vectors)

    def add(self, message: str, vector: Vector) -> None:
        self.remove(message)
        self.vectors[message] = vector
        if self._index is not None:
            self._post(message, vector)
        elif len(self.vectors) >= self.INDEX_FROM:
            self._index = {}
            for m, v in self.vectors.items():
                self._post(m, v)

    def _post(self, message: str, vector: Vector) -> None:
        assert self._index is not None
        for dim, weight in vector.items():
            self._index.setdefault(dim, {})[message] = weight

    def remove(self, message: str) -> None:
        vector = self.vectors.pop(message, None)
        if vector is None or self._index is None:
            return
        for dim in vector:
            posting = self._index[dim]
            del posting[message]
            if not posting:
                del self._index[dim]

    def nearest(self, query: Vector, floor: float) -> tuple[str, float] | None:
        """The message closest to ``query``, if its cosine is ``floor`` or more."""
        candidates: Iterable[str] = self.vectors
        if self._index is not None:
            scores: dict[str, float] = {}
            for dim, q in query.items():
                for message, weight in self._index.get(dim, {}).items():
                    scores[message] = scores.get(message, 0.0) + q * weight
            # These sums carry rounding errors, so they only pick who is compared
            # exactly. What shares no dimension with the query scores 0.
            cut = max(floor, max(scores.values(), default=0.0)) - 1e-9
            if cut > 0:
                candidates = [m for m, score in scores.items() if score >= cut]
        best, best_sim = None, floor
        for message in candidates:
            sim = cosine(query, self.vectors[message])
            if sim >= best_sim:
                best, best_sim = message, sim
        return None if best is None else (best, best_sim)


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.9,
        max_entries: int = 5_000,
        embedder: Embedder | None = None,
        verifier: VerifiedThreshold | None = None,
        max_pending: int = 4_096,
    ):
        """With a ``verifier``, ``threshold`` is ignored: candidates down to
        ``verifier.min_sim`` are considered and the verifier decides which
        are served (see verified.py)."""
        self.threshold = threshold
        self.verifier = verifier
        self.max_pending = max_pending
        # request (scoped context, message) -> (category, sim, cached answer)
        # waiting for the backend's answer to label the candidate
        self._pending: OrderedDict[tuple[str, str], tuple[str, float, ChatResponse, str]] = OrderedDict()
        self.max_entries = max_entries
        self.embed = embedder or NgramEmbedder()
        # (context key, message) -> (vector, response), in LRU order
        self._entries: OrderedDict[tuple[str, str], tuple[Vector, ChatResponse]] = OrderedDict()
        self._by_context: dict[str, _Bucket] = {}
        self.hits = 0
        self.misses = 0
        self.verifier_bins_restored = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(
        self, body: ChatRequest, namespace: str = "", category: str = "default"
    ) -> tuple[ChatResponse, float] | None:
        """``namespace`` (for example a tenant id) partitions the cache: a
        lookup only matches entries stored under the same namespace.
        ``category`` selects the verifier's posterior."""
        parts = _scoped(split_request(body), namespace)
        if parts is None:
            return None
        context, message = parts
        query = self.embed(message)
        floor = self.verifier.min_sim if self.verifier is not None else self.threshold
        bucket = self._by_context.get(context)
        nearest = bucket.nearest(query, floor) if bucket is not None else None
        if nearest is None:
            self.misses += 1
            return None
        best, best_sim = (context, nearest[0]), nearest[1]
        self._entries.move_to_end(best)
        cached = self._entries[best][1]
        if self.verifier is not None and self.verifier.decide(category, best_sim) != "serve":
            # treat as a miss; put() labels the candidate with the fresh answer
            self._pending[parts] = (category, best_sim, cached, best[1])
            self._pending.move_to_end(parts)
            while len(self._pending) > self.max_pending:
                self._pending.popitem(last=False)
            self.misses += 1
            return None
        self.hits += 1
        return cached, best_sim

    def stats(self) -> dict:
        out = {"entries": len(self._entries), "hits": self.hits, "misses": self.misses}
        if self.verifier is not None:
            out["verifier"] = self.verifier.stats()
            out["pending"] = len(self._pending)
        else:
            out["threshold"] = self.threshold
        return out

    def put(self, body: ChatRequest, response: ChatResponse, namespace: str = "") -> None:
        parts = _scoped(split_request(body), namespace)
        if parts is None:
            return
        waiting = self._pending.pop(parts, None)
        if waiting is not None and self.verifier is not None:
            category, sim, cached, cached_prompt = waiting
            self.verifier.observe(category, sim, cached, response, prompts=(cached_prompt, parts[1]))
        vector = self.embed(parts[1])
        self._entries[parts] = (vector, response)
        self._entries.move_to_end(parts)
        self._by_context.setdefault(parts[0], _Bucket()).add(parts[1], vector)
        while len(self._entries) > self.max_entries:
            old, _ = self._entries.popitem(last=False)
            bucket = self._by_context[old[0]]
            bucket.remove(old[1])
            if not bucket:
                del self._by_context[old[0]]

    def snapshot(self) -> Snapshot:
        """The entries (LRU first) and the verifier's labels as of now, ready
        to be written as JSON lines. Vectors are not stored: they are
        recomputed on load, so a new embedder applies to old entries. Pending
        (not yet labelled) candidates are dropped."""
        header = json.dumps({
            "version": SEMANTIC_SNAPSHOT_VERSION,
            "kind": "semantic",
            "verifier": self.verifier.state_dict() if self.verifier is not None else None,
        })
        entries = list(self._entries.items())

        def lines() -> Iterator[str]:
            yield header
            for (context, message), (_, response) in entries:
                line = {"ctx": context, "msg": message, "resp": response}
                yield json.dumps(line, separators=(",", ":"))

        return Snapshot(len(entries), lines())

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically. Returns the number
        of entries."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str], verifier_weight: float = 1.0) -> int:
        """Restore what :meth:`save` wrote; entries already cached win. The
        verifier's labels are added at ``verifier_weight`` (see
        ``VerifiedThreshold.load_state``); labels saved on another bin grid
        are skipped. A missing file loads nothing. Returns entries restored."""
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != SEMANTIC_SNAPSHOT_VERSION or header.get("kind") != "semantic":
                raise ValueError(f"not a semantic cache snapshot (version {header.get('version')!r})")
            loaded: OrderedDict[tuple[str, str], tuple[Vector, ChatResponse]] = OrderedDict()
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                parts = (str(entry["ctx"]), str(entry["msg"]))
                if parts not in self._entries:
                    loaded[parts] = (self.embed(parts[1]), entry["resp"])
            state = header.get("verifier")
            if self.verifier is not None and state:
                try:
                    self.verifier_bins_restored = self.verifier.load_state(state, verifier_weight)
                except ValueError:
                    self.verifier_bins_restored = 0
        live = list(self._entries.items())
        restored = len(loaded)
        self._entries = loaded
        self._entries.update(live)  # live entries are the most recent
        self._by_context = {}
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)  # oldest first: restored before live
            restored = max(0, restored - 1)
        for (context, message), (vector, _) in self._entries.items():
            self._by_context.setdefault(context, _Bucket()).add(message, vector)
        return restored

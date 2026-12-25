"""Per-input embedding cache for OpenAI's ``/v1/embeddings``.

RAG pipelines re-embed the same chunks over and over: re-indexing a corpus
after a few documents change, or embedding the same popular queries. A chat
response cache keys on the whole request, so one new chunk in a batch of 100
makes the whole batch a miss. Embeddings are a pure function of
``(model, dimensions, input)``, so the cache here keys each *input* on its
own: a batch is split into hits and misses, only the misses go upstream (in
one call), and the reply is reassembled in the original order.

Identical inputs are also deduplicated within a request and coalesced across
concurrent requests: an input already being embedded by another request is
awaited instead of sent again.

Vectors are cached as floats. ``encoding_format: "base64"`` replies are
encoded here (little-endian float32, as OpenAI does), so float and base64
clients share entries.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import struct
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .backends import approx_tokens
from .scheduler import Claim, Ticket
from .snapshot_file import Snapshot, write_snapshot

EmbedInput = str | list[int]
EMBEDDING_SNAPSHOT_VERSION = 1
EmbedFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
QueuedEmbedFn = Callable[[dict[str, Any], Ticket | None], Awaitable[dict[str, Any]]]


class BadEmbeddingRequest(ValueError):
    """The request's ``input`` is missing or malformed (a 400)."""


def normalize_inputs(raw: Any) -> list[EmbedInput]:
    """OpenAI accepts a string, a list of strings, a token array or a list of
    token arrays; return a list of items (strings or token lists)."""
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and raw:
        if all(isinstance(t, int) and not isinstance(t, bool) for t in raw):
            return [list(raw)]
        items: list[EmbedInput] = []
        for item in raw:
            if isinstance(item, str):
                items.append(item)
            elif (
                isinstance(item, list)
                and item
                and all(isinstance(t, int) and not isinstance(t, bool) for t in item)
            ):
                items.append(list(item))
            else:
                raise BadEmbeddingRequest("input items must be strings or token arrays")
        return items
    raise BadEmbeddingRequest("input must be a non-empty string, list of strings or token array")


def item_tokens(item: EmbedInput) -> int:
    return len(item) if isinstance(item, list) else approx_tokens(item)


def input_key(model: str, dimensions: Any, item: EmbedInput, namespace: str = "") -> str:
    """Cache key of one input under a model and output size."""
    blob = json.dumps([namespace, model, dimensions, item], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def encode_base64(vector: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()


def decode_base64(data: str) -> list[float]:
    raw = base64.b64decode(data)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


class EmbeddingCache:
    """LRU map from input key to ``(vector, tokens)``, bounded by entries."""

    def __init__(self, capacity: int = 100_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._entries: OrderedDict[str, tuple[list[float], int]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> tuple[list[float], int] | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(self, key: str, vector: list[float], tokens: int) -> None:
        self._entries[key] = (vector, tokens)
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1

    def snapshot(self) -> Snapshot:
        """Every entry as of now (LRU first), ready to be written as JSON
        lines. Vectors are stored as base64 float32, about a third of the
        size of JSON floats."""
        entries = list(self._entries.items())

        def lines() -> Iterator[str]:
            yield json.dumps({"version": EMBEDDING_SNAPSHOT_VERSION, "kind": "embeddings"})
            for key, (vector, tokens) in entries:
                line = {"key": key, "tokens": tokens, "vec": encode_base64(vector)}
                yield json.dumps(line, separators=(",", ":"))

        return Snapshot(len(entries), lines())

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically. Returns the number
        of entries written."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str]) -> int:
        """Restore entries written by :meth:`save`, keeping LRU order; entries
        already in the cache win. A missing file loads nothing. Returns the
        number of entries restored (after trimming to capacity)."""
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        restored = 0
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != EMBEDDING_SNAPSHOT_VERSION or header.get("kind") != "embeddings":
                raise ValueError(f"not an embedding snapshot (version {header.get('version')!r})")
            fresh = OrderedDict(self._entries)
            self._entries.clear()
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry["key"] in fresh:
                    continue
                self._entries[entry["key"]] = (decode_base64(entry["vec"]), int(entry["tokens"]))
                restored += 1
            self._entries.update(fresh)  # live entries are the most recent
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            restored -= 1
        return max(0, restored)


@dataclass
class EmbedOutcome:
    """How one request's inputs were served."""

    inputs: int = 0
    hits: int = 0  # answered from the cache
    coalesced: int = 0  # awaited another request's upstream call
    duplicates: int = 0  # repeated earlier in the same request
    upstream: int = 0  # sent upstream by this request
    upstream_tokens: int = 0

    @property
    def label(self) -> str:
        """``X-PosteriorCache`` value: hit, coalesced, miss or partial."""
        if self.upstream == 0:
            return "coalesced" if self.coalesced else "hit"
        return "miss" if self.upstream + self.duplicates == self.inputs else "partial"


@dataclass
class _Pending:
    """An input some request's upstream call is computing."""

    vector: asyncio.Future[tuple[list[float], int]]
    ticket: Ticket | None  # the call's place in the scheduler queue
    out: EmbedOutcome  # of the request that started the call

    @property
    def joinable(self) -> bool:
        """False in the instant between the call being shed and its removal."""
        return self.ticket is None or self.ticket.state != "shed"


class EmbeddingService:
    """Serves embedding requests from an :class:`EmbeddingCache`, sending only
    the inputs nobody has (or is) embedding to ``embed`` (the backend)."""

    def __init__(self, embed: EmbedFn, cache: EmbeddingCache | None = None):
        self._embed = embed
        self.cache = cache if cache is not None else EmbeddingCache()
        self._inflight: dict[str, _Pending] = {}
        self.requests = 0
        self.upstream_calls = 0
        self.totals = EmbedOutcome()

    async def embed(
        self,
        body: dict[str, Any],
        namespace: str = "",
        use_cache: bool = True,
        upstream: QueuedEmbedFn | None = None,
        admit: Callable[[], Claim | None] | None = None,
        join: Callable[[Ticket], Claim] | None = None,
    ) -> tuple[dict[str, Any], EmbedOutcome]:
        """Serve one request. ``namespace`` partitions the cache (per tenant);
        ``use_cache=False`` sends every input upstream and stores nothing;
        ``upstream`` replaces the backend call for this request.

        The gateway queues calls for a scheduler slot: ``admit`` checks the
        budget and queues this request's own call (only when some input is
        missing; what it raises reaches this request alone), its ticket is
        passed to ``upstream``, and ``join`` adds this request to the ticket
        of another call that is already computing one of the inputs."""
        items = normalize_inputs(body.get("input"))
        model = str(body.get("model", ""))
        dims = body.get("dimensions")
        fmt = body.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            raise BadEmbeddingRequest("encoding_format must be 'float' or 'base64'")
        self.requests += 1
        out = EmbedOutcome(inputs=len(items))
        keys = [input_key(model, dims, item, namespace) for item in items]
        found: dict[str, tuple[list[float], int]] = {}
        waits: dict[str, _Pending] = {}
        missing: dict[str, EmbedInput] = {}
        for key, item in zip(keys, items, strict=True):
            if key in found or key in waits or key in missing:
                out.duplicates += 1
                continue
            entry = self.cache.get(key) if use_cache else None
            if entry is not None:
                found[key] = entry
                out.hits += 1
            elif use_cache and key in self._inflight and self._inflight[key].joinable:
                waits[key] = self._inflight[key]
                out.coalesced += 1
            else:
                missing[key] = item
        # one claim per queued call of another request, however many inputs it shares
        joined: dict[int, tuple[Claim, _Pending]] = {}
        for pending in waits.values():
            if join is not None and pending.ticket is not None and id(pending.ticket) not in joined:
                joined[id(pending.ticket)] = (join(pending.ticket), pending)
        claims = [claim for claim, _ in joined.values()]
        if missing:
            own = admit() if admit is not None else None
            ticket = None if own is None else own.ticket
            if own is not None:
                claims.append(own)
            loop = asyncio.get_running_loop()
            futures = {k: loop.create_future() for k in missing}
            if use_cache:  # before the task starts, so the next request sees them
                self._inflight.update({k: _Pending(fut, ticket, out) for k, fut in futures.items()})
            # A task of its own: if this request is cancelled, the requests
            # waiting on its inputs still get their vectors.
            call = asyncio.create_task(
                self._fetch(upstream, ticket, body, missing, futures, out, use_cache)
            )
            # if this request is shed below, nobody awaits the call: its error
            # has already reached the futures
            call.add_done_callback(lambda done: done.cancelled() or done.exception())
        for claim in claims:
            await claim.wait()
        if missing:
            found.update(await (asyncio.shield(call) if use_cache else call))
        for key, pending in waits.items():
            found[key] = await asyncio.shield(pending.vector)
        for claim, pending in joined.values():
            if claim.pays:  # the request that started the call was shed
                shared = sum(1 for p in waits.values() if p.ticket is claim.ticket)
                out.coalesced -= shared
                out.upstream += shared
                out.upstream_tokens += pending.out.upstream_tokens
        model_out = body.get("model", model)
        data = []
        for i, key in enumerate(keys):
            vector = found[key][0]
            data.append(
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": encode_base64(vector) if fmt == "base64" else vector,
                }
            )
        tokens = sum(found[k][1] for k in keys)
        self._tally(out)
        reply = {
            "object": "list",
            "data": data,
            "model": model_out,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return reply, out

    async def _fetch(
        self,
        upstream: QueuedEmbedFn | None,
        ticket: Ticket | None,
        body: dict[str, Any],
        missing: dict[str, EmbedInput],
        futures: dict[str, asyncio.Future[tuple[list[float], int]]],
        out: EmbedOutcome,
        use_cache: bool,
    ) -> dict[str, tuple[list[float], int]]:
        upstream_body = {**body, "input": list(missing.values()), "encoding_format": "float"}
        try:
            if upstream is None:
                resp = await self._embed(upstream_body)
            else:
                resp = await upstream(upstream_body, ticket)
            vectors = _vectors(resp, len(missing))
            usage = (resp.get("usage") or {}).get("prompt_tokens")
            approx = [item_tokens(item) for item in missing.values()]
            total = int(usage) if usage is not None else sum(approx)
        except Exception as exc:
            for fut in futures.values():
                fut.set_exception(exc)
                fut.exception()  # mark retrieved: waiters own the error
            raise
        finally:
            if use_cache:
                for k, fut in futures.items():
                    if k in self._inflight and self._inflight[k].vector is fut:
                        del self._inflight[k]
        self.upstream_calls += 1
        out.upstream = len(missing)  # before the futures: a joined request may read these
        out.upstream_tokens = total
        scale = total / max(1, sum(approx))
        result = {}
        for (key, _), vector, est in zip(missing.items(), vectors, approx, strict=True):
            entry = (vector, max(1, round(est * scale)))
            result[key] = entry
            futures[key].set_result(entry)
            if use_cache:
                self.cache.put(key, vector, entry[1])
        return result

    def _tally(self, out: EmbedOutcome) -> None:
        t = self.totals
        t.inputs += out.inputs
        t.hits += out.hits
        t.coalesced += out.coalesced
        t.duplicates += out.duplicates
        t.upstream += out.upstream
        t.upstream_tokens += out.upstream_tokens

    def stats(self) -> dict[str, Any]:
        t = self.totals
        return {
            "requests": self.requests,
            "inputs": t.inputs,
            "hits": t.hits,
            "coalesced": t.coalesced,
            "duplicates": t.duplicates,
            "upstream_inputs": t.upstream,
            "upstream_calls": self.upstream_calls,
            "upstream_tokens": t.upstream_tokens,
            "entries": len(self.cache),
            "evictions": self.cache.evictions,
            "input_hit_rate": (t.inputs - t.upstream) / t.inputs if t.inputs else 0.0,
        }


def _vectors(resp: dict[str, Any], n: int) -> list[list[float]]:
    """Float vectors of an upstream reply, in input order."""
    data = sorted(resp.get("data") or [], key=lambda d: d.get("index", 0))
    if len(data) != n:
        raise ValueError(f"upstream returned {len(data)} embeddings for {n} inputs")
    vectors = []
    for d in data:
        emb = d.get("embedding")
        vectors.append(decode_base64(emb) if isinstance(emb, str) else list(emb))
    return vectors

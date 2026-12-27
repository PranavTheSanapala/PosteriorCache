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

import base64
import hashlib
import json
import struct
from collections.abc import Callable
from typing import Any

from .backends import approx_tokens
from .per_item import BackendFn, ItemCache, ItemOutcome, ItemService, QueuedBackendFn
from .scheduler import Claim, Ticket

EmbedInput = str | list[int]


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


class EmbeddingCache(ItemCache[list[float]]):
    """LRU map from input key to ``(vector, tokens)``. Snapshots store vectors
    as base64 float32, about a third of the size of JSON floats."""

    KIND = "embeddings"

    def dump_value(self, value: list[float]) -> dict[str, Any]:
        return {"vec": encode_base64(value)}

    def load_value(self, entry: dict[str, Any]) -> list[float]:
        return decode_base64(entry["vec"])


class EmbeddingService(ItemService[list[float]]):
    """Serves embedding requests from an :class:`EmbeddingCache`, sending only
    the inputs nobody has (or is) embedding to ``embed`` (the backend)."""

    def __init__(self, embed: BackendFn, cache: EmbeddingCache | None = None):
        super().__init__(cache if cache is not None else EmbeddingCache())
        self._embed = embed

    async def embed(
        self,
        body: dict[str, Any],
        namespace: str = "",
        use_cache: bool = True,
        upstream: QueuedBackendFn | None = None,
        admit: Callable[[], Claim | None] | None = None,
        join: Callable[[Ticket], Claim] | None = None,
    ) -> tuple[dict[str, Any], ItemOutcome]:
        """Serve one request. ``namespace`` partitions the cache (per tenant);
        ``upstream`` replaces the backend call for this request; for the rest
        see :meth:`ItemService.resolve`."""
        items = normalize_inputs(body.get("input"))
        model = str(body.get("model", ""))
        dims = body.get("dimensions")
        fmt = body.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            raise BadEmbeddingRequest("encoding_format must be 'float' or 'base64'")
        self.requests += 1
        keys = [input_key(model, dims, item, namespace) for item in items]

        async def send(missing: list[EmbedInput], ticket: Ticket | None) -> tuple[list[list[float]], int | None]:
            up_body = {**body, "input": missing, "encoding_format": "float"}
            resp = await (self._embed(up_body) if upstream is None else upstream(up_body, ticket))
            return _vectors(resp, len(missing)), (resp.get("usage") or {}).get("prompt_tokens")

        found, out = await self.resolve(keys, items, send, item_tokens, use_cache, admit, join)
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

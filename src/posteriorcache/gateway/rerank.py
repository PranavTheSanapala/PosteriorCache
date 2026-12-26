"""Per-document score cache for ``/v1/rerank``.

Retrieval services send a query with 20 to 100 candidate documents to a
cross-encoder before they prompt the chat model. When the same question comes
back, most candidates are the same but rarely all, and rarely in the same
order, so a cache of whole requests misses. Most rerankers score each document
against the query on its own, so the cache here keys each *pair*: only
documents not yet scored for this query go upstream, and the ranking is put
together from old and new scores.

Listwise rerankers (jina-reranker-v3 for one) read all candidates together, so
a document's score depends on the others. ``mode="lists"`` caches the scores
of a whole candidate list instead, whatever ``top_n`` is.

The wire format is the one vLLM, Jina and Cohere share.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .backends import approx_tokens, prompt_tokens
from .errors import BadRequest, UnusableReply
from .per_item import BackendFn, ItemCache, ItemOutcome, ItemService, QueuedBackendFn
from .scheduler import Claim, Ticket

RERANK_MODES = ("documents", "lists", "off")
# Not part of a score's key: what is ranked, how much of the ranking to return,
# and fields that change how a request is run but not its scores.
UNKEYED_FIELDS = frozenset(
    {"query", "documents", "top_n", "return_documents", "user", "priority", "request_id"}
)


def check_rerank(body: dict[str, Any]) -> tuple[Any, list[Any], int]:
    """The query, documents and ``top_n`` of a request (all of them if unset)."""
    query, docs, top_n = body.get("query"), body.get("documents"), body.get("top_n")
    if not isinstance(query, (str, dict, list)) or not query:
        raise BadRequest("query must be a non-empty string", "invalid_input")
    if isinstance(docs, (str, dict)):  # vLLM takes a single document too
        docs = [docs]
    if not isinstance(docs, list) or not docs:
        raise BadRequest("documents must be a non-empty list", "invalid_input")
    if not all(isinstance(doc, (str, dict, list)) for doc in docs):
        raise BadRequest("each document must be a string or an object", "invalid_input")
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise BadRequest("top_n must be a whole number, 0 or more", "invalid_input")
    return query, docs, min(top_n or len(docs), len(docs))


def pair_keys(body: dict[str, Any], query: Any, items: list[Any], scope: str) -> list[str]:
    """One key per item, over the query and every option that may change a
    score. The shared part is hashed once."""
    options = {k: v for k, v in body.items() if k not in UNKEYED_FIELDS and v is not None}
    shared = hashlib.sha256(json.dumps([scope, options, query], sort_keys=True).encode())
    keys = []
    for item in items:
        h = shared.copy()
        h.update(json.dumps(item, sort_keys=True).encode())
        keys.append(h.hexdigest())
    return keys


def text_tokens(content: Any) -> int:
    """Estimated tokens of a query or document, pictures included."""
    if isinstance(content, str):
        return approx_tokens(content)
    if isinstance(content, dict):
        if isinstance(content.get("content"), list):  # vLLM's multimodal documents
            content = content["content"]
        elif "type" in content:
            content = [content]
        elif isinstance(content.get("text"), str):
            return approx_tokens(content["text"])
        else:  # Cohere's documents with fields of their own
            return approx_tokens(json.dumps(content))
    parts = [part if isinstance(part, dict) else {"type": "text", "text": str(part)} for part in content]
    return prompt_tokens({"messages": [{"role": "user", "content": parts}]})


def echo_document(doc: Any) -> dict[str, Any]:
    """A document as ``return_documents`` shows it."""
    if isinstance(doc, str):
        return {"text": doc}
    if isinstance(doc, list):
        return {"multi_modal": doc}
    if isinstance(doc.get("content"), list):
        return {"multi_modal": doc["content"]}
    return {"multi_modal": [doc]} if "type" in doc else doc


def read_scores(resp: dict[str, Any], n: int) -> list[float]:
    """The upstream's scores in document order. All ``n`` must be there: a
    missing one would be cached as a hole in every later ranking."""
    scores: dict[int, float] = {}
    try:
        for result in resp["results"]:
            scores[int(result["index"])] = float(result["relevance_score"])
    except (KeyError, TypeError, ValueError):
        raise UnusableReply("the upstream's rerank reply could not be read") from None
    if scores.keys() != set(range(n)):
        raise UnusableReply(f"the upstream scored {len(scores)} of {n} documents")
    if not all(math.isfinite(score) for score in scores.values()):
        raise UnusableReply("the upstream's rerank reply has a score that is not a number")
    return [scores[i] for i in range(n)]


def used_tokens(resp: dict[str, Any]) -> int | None:
    """Tokens the call took: ``usage`` (vLLM, Jina) or ``meta`` (Cohere).
    None, for an estimate, when neither says."""
    meta = resp.get("meta")
    blocks = [resp.get("usage")]
    if isinstance(meta, dict):
        blocks += [meta.get("billed_units"), meta.get("tokens")]
    for block in blocks:
        if isinstance(block, dict):
            for field in ("total_tokens", "prompt_tokens", "input_tokens"):
                if isinstance(block.get(field), (int, float)):
                    return int(block[field])
    return None


class RerankCache(ItemCache[Any]):
    """LRU map from a (query, document) key to its score, or with
    ``mode="lists"`` from a (query, documents) key to the list of scores."""

    KIND = "rerank scores"


class RerankService(ItemService[Any]):
    """Serves rerank requests from a :class:`RerankCache`, sending only the
    documents nobody has (or is) scoring for this query to ``rerank``."""

    def __init__(self, rerank: BackendFn, cache: RerankCache | None = None, mode: str = "documents"):
        if mode not in RERANK_MODES:
            raise ValueError(f"mode must be one of {', '.join(RERANK_MODES)}")
        super().__init__(cache if cache is not None else RerankCache(200_000))
        self._rerank = rerank
        self.mode = mode

    async def rerank(
        self,
        body: dict[str, Any],
        namespace: str = "",
        use_cache: bool = True,
        show_documents: bool = True,
        upstream: QueuedBackendFn | None = None,
        admit: Callable[[], Claim | None] | None = None,
        join: Callable[[Ticket], Claim] | None = None,
    ) -> tuple[dict[str, Any], ItemOutcome]:
        """Serve one request. ``show_documents`` is the default for
        ``return_documents``; the rest is as in ``EmbeddingService.embed``."""
        query, docs, top_n = check_rerank(body)
        use_cache = use_cache and self.mode != "off"
        self.requests += 1
        whole = self.mode != "documents"
        items = [docs] if whole else docs
        keys = pair_keys(body, query, items, json.dumps([namespace, self.mode]))
        query_tokens = text_tokens(query)

        def weigh(item: Any) -> int:
            pairs = item if whole else [item]
            return sum(query_tokens + text_tokens(doc) for doc in pairs)

        async def send(missing: list[Any], ticket: Ticket | None) -> tuple[list[Any], int | None]:
            wanted = missing[0] if whole else missing
            # every score is needed for the cache, so the cut to top_n is ours
            up_body = {**{k: v for k, v in body.items() if k != "top_n"}, "documents": wanted}
            if "return_documents" in body:
                up_body["return_documents"] = False  # we have them
            resp = await (self._rerank(up_body) if upstream is None else upstream(up_body, ticket))
            scores = read_scores(resp, len(wanted))
            return ([scores] if whole else scores), used_tokens(resp)

        found, out = await self.resolve(keys, items, send, weigh, use_cache, admit, join)
        if whole:  # count documents either way
            scores = found[keys[0]][0]
            n = len(docs)
            out = replace(
                out, inputs=n, hits=out.hits * n, coalesced=out.coalesced * n, upstream=out.upstream * n
            )
        else:
            scores = [found[key][0] for key in keys]
        self._tally(out)
        if body.get("return_documents") is not None:
            show_documents = bool(body["return_documents"])
        order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_n]
        results = []
        for i in order:
            result: dict[str, Any] = {"index": i, "relevance_score": scores[i]}
            if show_documents:
                result["document"] = echo_document(docs[i])
            results.append(result)
        tokens = sum(found[key][1] for key in keys)
        reply = {
            "id": f"rerank-{uuid.uuid4().hex}",
            "model": body.get("model", ""),
            "results": results,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return reply, out

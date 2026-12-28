"""Per-document score cache for ``/v1/rerank`` and ``/v1/score``.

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

vLLM's ``/score`` runs the same models without the ranking: one query against
many documents, or a list of queries each against the document in its place. The
two routes share the cache, so a pair scored for one is free for the other.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from .backends import approx_tokens, prompt_tokens
from .errors import BadRequest, UnusableReply
from .per_item import BackendFn, ItemCache, ItemOutcome, ItemService, QueuedBackendFn
from .scheduler import Claim, Ticket

Group = tuple[Any, list[Any]]  # a query and the documents scored with it
RERANK_MODES = ("documents", "lists", "off")
# Not part of a score's key: what is ranked, how much of the ranking to return,
# and fields that change how a request is run but not its scores.
UNKEYED_FIELDS = frozenset(
    {"query", "documents", "top_n", "return_documents", "user", "priority", "request_id"}
)

# The names /score takes its two sides under, all of them vLLM's.
SCORE_FIELDS = (("queries", "documents"), ("queries", "items"), ("data_1", "data_2"), ("text_1", "text_2"))
SCORE_NAMES = tuple(dict.fromkeys(name for names in SCORE_FIELDS for name in names))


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


def check_score(body: dict[str, Any]) -> tuple[tuple[str, str], list[Any], list[Any]]:
    """The field names, queries and documents of a ``/score`` request: one
    query, or as many as there are documents."""
    if body.get("label_token_ids") is not None:
        raise BadRequest(
            "label_token_ids asks a chat model for the odds of some tokens; "
            "/v1/score here serves reranker and embedding models",
            "invalid_input",
        )
    names = tuple(name for name in SCORE_NAMES if body.get(name) is not None)
    if names not in SCORE_FIELDS:
        raise BadRequest("send queries and documents (or text_1 and text_2)", "invalid_input")
    sides = []
    for name in names:
        side = body[name] if isinstance(body[name], list) else [body[name]]
        if not side or not all(isinstance(item, (str, dict)) for item in side):
            raise BadRequest(
                f"{name} must be a string, an object or a non-empty list of them", "invalid_input"
            )
        sides.append(side)
    queries, docs = sides
    if len(queries) not in (1, len(docs)):
        raise BadRequest(
            f"{names[0]} must hold one entry or as many as {names[1]}: "
            f"got {len(queries)} and {len(docs)}",
            "invalid_input",
        )
    return names, queries, docs


def group_keys(options: dict[str, Any], groups: list[Group], scope: str, whole: bool) -> list[str]:
    """One key per group, over its query, its documents and every option that
    may change a score. The part that groups share is hashed once per query."""
    options = {k: v for k, v in options.items() if k not in UNKEYED_FIELDS and v is not None}
    shared: dict[str, Any] = {}
    keys = []
    last: Any = None
    for query, docs in groups:
        if last is None or query is not last[0]:
            text = json.dumps([scope, options, query], sort_keys=True)
            if text not in shared:
                shared[text] = hashlib.sha256(text.encode())
            last = (query, shared[text])
        h = last[1].copy()
        h.update(json.dumps(docs if whole else docs[0], sort_keys=True).encode())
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


def read_scores(
    resp: dict[str, Any], n: int, rows: str = "results", field: str = "relevance_score"
) -> list[float]:
    """The upstream's scores in document order. All ``n`` must be there: a
    missing one would be cached as a hole in every later ranking."""
    scores: dict[int, float] = {}
    try:
        for result in resp[rows]:
            scores[int(result["index"])] = float(result[field])
    except (KeyError, TypeError, ValueError):
        raise UnusableReply("the upstream's scores could not be read") from None
    if scores.keys() != set(range(n)):
        raise UnusableReply(f"the upstream scored {len(scores)} of {n} documents")
    if not all(math.isfinite(score) for score in scores.values()):
        raise UnusableReply("the upstream sent a score that is not a number")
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
    """Serves rerank and score requests from a :class:`RerankCache`, sending
    only the pairs nobody has (or is) scoring to ``rerank`` or ``score``."""

    def __init__(
        self,
        rerank: BackendFn,
        cache: RerankCache | None = None,
        mode: str = "documents",
        score: BackendFn | None = None,
    ):
        if mode not in RERANK_MODES:
            raise ValueError(f"mode must be one of {', '.join(RERANK_MODES)}")
        super().__init__(cache if cache is not None else RerankCache(200_000))
        self._rerank, self._score = rerank, score
        self.mode = mode
        self.score_requests = 0  # of ``requests``, those to /score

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

        async def send(missing: list[Group], ticket: Ticket | None) -> tuple[list[float], int | None]:
            wanted = [doc for _, group in missing for doc in group]
            # every score is needed for the cache, so the cut to top_n is ours
            up_body = {**{k: v for k, v in body.items() if k != "top_n"}, "documents": wanted}
            if "return_documents" in body:
                up_body["return_documents"] = False  # we have them
            resp = await (self._rerank(up_body) if upstream is None else upstream(up_body, ticket))
            return read_scores(resp, len(wanted)), used_tokens(resp)

        scores, tokens, out = await self._scores(
            body, [query], docs, send, namespace, use_cache, admit, join
        )
        if body.get("return_documents") is not None:
            show_documents = bool(body["return_documents"])
        order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_n]
        results = []
        for i in order:
            result: dict[str, Any] = {"index": i, "relevance_score": scores[i]}
            if show_documents:
                result["document"] = echo_document(docs[i])
            results.append(result)
        reply = {
            "id": f"rerank-{uuid.uuid4().hex}",
            "model": body.get("model", ""),
            "results": results,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return reply, out

    async def score(
        self,
        body: dict[str, Any],
        namespace: str = "",
        use_cache: bool = True,
        upstream: QueuedBackendFn | None = None,
        admit: Callable[[], Claim | None] | None = None,
        join: Callable[[Ticket], Claim] | None = None,
    ) -> tuple[dict[str, Any], ItemOutcome]:
        """Serve one ``/score`` request: a score per document, in their order."""
        names, queries, docs = check_score(body)
        if upstream is None and self._score is None:
            raise ValueError("this service was given no score function")
        options = {k: v for k, v in body.items() if k not in SCORE_NAMES}

        async def send(missing: list[Group], ticket: Ticket | None) -> tuple[list[float], int | None]:
            wanted = [doc for _, group in missing for doc in group]
            asked: Any = [query for query, _ in missing]
            # One query over many documents is less work for some models. Listwise
            # ones would read those documents together, so pairs stay pairs.
            if len(missing) == 1 or (self.mode == "documents" and all(q == asked[0] for q in asked)):
                asked = asked[0]
            up_body = {**options, names[0]: asked, names[1]: wanted}
            resp = await (self._score(up_body) if upstream is None else upstream(up_body, ticket))
            return read_scores(resp, len(wanted), "data", "score"), used_tokens(resp)

        scores, tokens, out = await self._scores(
            options, queries, docs, send, namespace, use_cache, admit, join
        )
        self.score_requests += 1
        reply = {
            "id": f"score-{uuid.uuid4().hex}",
            "object": "list",
            "created": int(time.time()),
            "model": body.get("model", ""),
            "data": [{"index": i, "object": "score", "score": s} for i, s in enumerate(scores)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return reply, out

    async def _scores(
        self,
        options: dict[str, Any],
        queries: list[Any],
        docs: list[Any],
        send: Callable[[list[Group], Ticket | None], Awaitable[tuple[list[float], int | None]]],
        namespace: str,
        use_cache: bool,
        admit: Callable[[], Claim | None] | None,
        join: Callable[[Ticket], Claim] | None,
    ) -> tuple[list[float], int, ItemOutcome]:
        """A score per document, the tokens they stand for and how they were
        served. ``queries`` holds one query for all documents or one for each;
        ``send`` has the groups it is given scored, in order."""
        self.requests += 1
        whole = self.mode != "documents"
        together = whole and len(queries) == 1  # the documents are read as one list
        groups: list[Group]
        if together:
            groups = [(queries[0], docs)]
        else:
            asked = queries if len(queries) == len(docs) else queries * len(docs)
            groups = [(query, [doc]) for query, doc in zip(asked, docs, strict=True)]
        keys = group_keys(options, groups, json.dumps([namespace, self.mode]), whole)
        query_tokens = {id(query): text_tokens(query) for query in queries}

        def weigh(group: Group) -> int:
            query, group_docs = group
            return sum(query_tokens[id(query)] + text_tokens(doc) for doc in group_docs)

        async def fetch(missing: list[Group], ticket: Ticket | None) -> tuple[list[Any], int | None]:
            scores, used = await send(missing, ticket)
            if together:
                return [scores], used
            return ([[score] for score in scores] if whole else list(scores)), used

        found, out = await self.resolve(
            keys, groups, fetch, weigh, use_cache and self.mode != "off", admit, join
        )
        values = [found[key][0] for key in keys]
        if together:  # count documents either way
            n = len(docs)
            out = replace(
                out, inputs=n, hits=out.hits * n, coalesced=out.coalesced * n, upstream=out.upstream * n
            )
        self._tally(out)
        scores = [score for value in values for score in value] if whole else values
        return scores, sum(found[key][1] for key in keys), out

    def stats(self) -> dict[str, Any]:
        return {**super().stats(), "score_requests": self.score_requests}

"""Embeddings, reranking and scoring: requests whose items are cached one by one."""

from __future__ import annotations

from functools import partial

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..core import Gateway
from ..errors import UPSTREAM_ERRORS
from ..http_common import json_object, reply_headers
from ..scheduler import Claim, Ticket


def register_per_item_routes(app: FastAPI, gw: Gateway) -> None:
    async def per_item_reply(request: Request, serve, call) -> JSONResponse:
        """Answer a request whose items are cached one by one. ``serve(body,
        namespace, use_cache, upstream=, admit=, join=)`` is the service and
        ``call`` the backend method that computes missing items. The reply says
        ``X-Softmaxx: hit|coalesced|partial|miss|bypass`` and
        ``X-Softmaxx-Inputs-Cached: <served without upstream>/<inputs>``."""
        gw.begin(request)
        if gw.tenants is not None:
            request.state.tenant = gw.tenants.identify(request.headers)
            gw.tenants.admit(request.state.tenant)
        body = await json_object(request)
        gw.budget_for(request)  # a bad deadline header is refused before anything is queued
        cc = gw.directives(request)
        use_cache = cc.lookup and not cc.no_store

        def admit() -> Claim | None:
            gw.check_budget(request)
            return gw.enqueue(request)

        async def upstream(up_body: dict, ticket: Ticket | None) -> dict:
            return await gw.run_shared(lambda: gw.timed(call, up_body), ticket)

        namespace = gw.owner_of(request) if gw.cache_scope == "tenant" else ""
        try:
            resp, out = await serve(
                body, namespace, use_cache,
                upstream=upstream, admit=admit, join=lambda ticket: gw.join(ticket, request),
            )
        except UPSTREAM_ERRORS as exc:
            return gw.upstream_failed(exc)
        label = out.label if use_cache else "bypass"
        if gw.tenants is not None:
            gw.tenants.record(request.state.tenant, label, out.upstream_tokens)
        if gw.ledger is not None:
            usage = {"prompt_tokens": out.upstream_tokens, "total_tokens": out.upstream_tokens}
            gw.ledger.record(gw.owner_of(request), body.get("model"), label, usage)
        headers = reply_headers(label, None)
        headers["X-Softmaxx-Inputs-Cached"] = f"{out.inputs - out.upstream}/{out.inputs}"
        return JSONResponse(resp, headers=headers)

    def not_served(what: str) -> JSONResponse:
        error = {"message": f"the backend does not serve {what}", "type": "invalid_request_error"}
        return JSONResponse({"error": error}, status_code=404)

    @app.post("/v1/embeddings", response_model=None)
    async def create_embeddings(request: Request) -> JSONResponse:
        """OpenAI ``embeddings.create`` with a per-input cache."""
        if gw.embeddings is None:
            return not_served("embeddings")
        return await per_item_reply(request, gw.embeddings.embed, gw.backend.embed)  # type: ignore[attr-defined]

    @app.post("/rerank", response_model=None)
    @app.post("/v1/rerank", response_model=None)
    @app.post("/v2/rerank", response_model=None)
    async def create_rerank(request: Request) -> JSONResponse:
        """Rerank as vLLM, Jina and Cohere serve it, with a cache of scores
        per query and document. ``/v2`` is Cohere's, whose replies leave the
        documents out unless asked."""
        if gw.rerank is None:
            return not_served("reranking")
        serve = partial(gw.rerank.rerank, show_documents=not request.url.path.endswith("/v2/rerank"))
        return await per_item_reply(request, serve, gw.backend.rerank)  # type: ignore[attr-defined]

    @app.post("/score", response_model=None)
    @app.post("/v1/score", response_model=None)
    async def create_score(request: Request) -> JSONResponse:
        """vLLM's score API: a score per pair of texts, from the cache that
        reranking fills."""
        if gw.rerank is None or not hasattr(gw.backend, "score"):
            return not_served("scoring")
        return await per_item_reply(request, gw.rerank.score, gw.backend.score)

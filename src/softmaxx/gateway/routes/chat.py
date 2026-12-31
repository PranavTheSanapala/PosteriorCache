"""OpenAI's chat completions, their price in advance, and the prompt linter."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from ..backends import answer_count, count_prompt
from ..cache_control import parse_cache_control
from ..chat import ChatService
from ..core import Gateway
from ..http_common import chat_request
from ..lint import lint_request
from ..response_cache import is_cacheable


def register_chat_routes(app: FastAPI, gw: Gateway, chat: ChatService) -> None:
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        gw.metrics.by_api["openai"] += 1
        return await chat.answer(request)

    def bad_quote(message: str) -> JSONResponse:
        error = {"message": message, "type": "invalid_request_error", "code": "invalid_request"}
        return JSONResponse({"error": error}, status_code=400)

    @app.post("/v1/chat/completions/quote")
    async def quote_chat(request: Request) -> JSONResponse:
        """Price a chat request before sending it: prompt tokens, whether the
        same request sent now would be answered without the backend (exact
        cache ``hit`` with ``Age``, or ``coalesced`` onto an identical call in
        flight), and, with a spend ledger, the dollars it would bill (input
        exact, output at its ``max_tokens`` bound) against the tenant's daily
        cap. Read-only: nothing is booked, admitted or counted as reuse."""
        if gw.tenants is not None:
            request.state.tenant = gw.tenants.identify(request.headers)
        try:
            body = await request.json()
        except ValueError as exc:
            return bad_quote(f"invalid JSON: {exc}")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return bad_quote("body must be a chat request with messages")
        body = await gw.with_pdf_text(body, request)
        cc = parse_cache_control(request.headers)
        age = None
        if not (cc.lookup and is_cacheable(body)):
            preview = "bypass"
        else:
            key = gw.cache_key(body, request)[0]
            age = gw.cache.peek(key, max_age=cc.max_age)
            if age is not None:
                preview = "hit"
            elif chat.would_join(key, stream=bool(body.get("stream"))):
                preview = "coalesced"
            else:
                preview = "miss"
        gw.metrics.quote_preview[preview] += 1
        n_prompt, exact = await count_prompt(gw.backend, body)
        bound = body.get("max_completion_tokens", body.get("max_tokens"))
        bound = int(bound) if isinstance(bound, (int, float)) else None
        answers = answer_count(body)  # the bound is per answer
        out = {
            "object": "chat.completion.quote",
            "model": body.get("model"),
            "cache": preview,
            "prompt_tokens": n_prompt,
            "prompt_tokens_exact": exact,
            "max_completion_tokens": bound,
            "n": answers,
            "cost": None,
        }
        if age is not None:
            out["age"] = int(age)
        if gw.ledger is not None:
            out["cost"] = gw.ledger.quote(
                gw.owner_of(request), body.get("model"), n_prompt,
                None if bound is None else bound * answers,
                cached=preview in ("hit", "coalesced"),
            )
        headers = {"X-Softmaxx-Preview": preview}
        if age is not None:
            headers["Age"] = str(int(age))
        return JSONResponse(out, headers=headers)

    @app.post("/v1/lint")
    async def lint(request: Request) -> dict[str, Any]:
        """Check a chat request's layout for prefix-cache busters."""
        findings = lint_request(await chat_request(request))
        return {"findings": [f.as_dict() for f in findings], "cache_friendly": not findings}

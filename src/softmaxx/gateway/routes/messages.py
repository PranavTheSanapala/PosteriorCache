"""Anthropic's Messages API, served as chat requests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..anthropic import (
    ANTHROPIC_VERSION,
    BadMessagesRequest,
    MessageStream,
    chat_error_to_message,
    chat_to_message,
    error_body,
    event,
    messages_to_chat,
    thinking_display,
)
from ..backends import count_prompt
from ..cache_control import parse_cache_control
from ..chat import ChatService
from ..core import Gateway
from ..errors import BadRequest, UpstreamStreamingResponse, describe_failure
from ..response_cache import is_cacheable
from ..tenants import UnknownKey
from .inner import as_chat_request, ask_chat, passthrough_headers, sse_chunks


def register_message_routes(app: FastAPI, gw: Gateway, chat: ChatService, reasoning_control: str) -> None:
    async def message_events(body_iterator, model: str, thinking: str) -> AsyncIterator[bytes]:
        stream = MessageStream(model, thinking)
        async for chunk in sse_chunks(body_iterator):
            for item in stream.feed(chunk):
                yield item
        for item in stream.finish():
            yield item

    def message_refused(exc: Exception) -> JSONResponse:
        failed = gw.upstream_failed(exc)
        return JSONResponse(
            chat_error_to_message(failed.status_code, json.loads(failed.body)),
            status_code=failed.status_code, headers=passthrough_headers(failed),
        )

    @app.post("/v1/messages", response_model=None)
    async def create_message(request: Request) -> Response:
        """Anthropic Messages API: translated to a chat completion, served
        through the same caches, scheduler and router, translated back."""
        gw.metrics.by_api["anthropic"] += 1
        try:
            body = await request.json()
            chat_body = messages_to_chat(body, reasoning_control)
            thinking = thinking_display(body)
        except (ValueError, BadMessagesRequest) as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        model = body["model"]
        response = await ask_chat(chat, request, chat_body)
        headers = passthrough_headers(response) | {"anthropic-version": ANTHROPIC_VERSION}
        if isinstance(response, StreamingResponse):
            return UpstreamStreamingResponse(
                message_events(response.body_iterator, model, thinking),
                refused=message_refused,
                broken=lambda exc: event("error", chat_error_to_message(
                    describe_failure(exc).status, {"error": gw.upstream_broke(exc)}
                )),
                inner=response, media_type="text/event-stream", headers=headers,
            )
        data = json.loads(response.body)
        if response.status_code >= 400:
            out = chat_error_to_message(response.status_code, data)
        else:
            out = chat_to_message(data, model, thinking)
        return JSONResponse(out, status_code=response.status_code, headers=headers)

    @app.post("/v1/messages/count_tokens")
    async def count_message_tokens(request: Request) -> JSONResponse:
        """Anthropic ``messages.count_tokens``: ``{"input_tokens": n}`` for a
        Messages request, tools included, without running the model.
        ``X-Softmaxx-Token-Count: exact|estimate`` says whether the model server
        counted them.

        ``X-Softmaxx-Preview: hit|miss|bypass`` says whether the same
        request sent to ``/v1/messages`` now would be served from the exact
        cache (``Age`` on a hit), i.e. cost no backend tokens. The preview is
        read-only, so it never counts as reuse evidence."""
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise BadMessagesRequest("body must be a JSON object")
            # max_tokens is optional here; it still shapes the cache key.
            chat_body = messages_to_chat({"max_tokens": 1, **body}, reasoning_control)
        except (ValueError, BadMessagesRequest) as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        inner = as_chat_request(request, chat_body)
        if gw.tenants is not None:
            try:
                inner.state.tenant = gw.tenants.identify(inner.headers)
            except UnknownKey as exc:
                status = 401
                return JSONResponse(error_body(status, str(exc)), status_code=status)
        try:
            chat_body = await gw.with_pdf_text(chat_body, inner)
        except BadRequest as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        cc = parse_cache_control(request.headers)
        age = None
        if not (cc.lookup and is_cacheable(chat_body)):
            preview = "bypass"
        else:
            age = gw.cache.peek(gw.cache_key(chat_body, inner)[0], max_age=cc.max_age)
            preview = "miss" if age is None else "hit"
        gw.metrics.count_preview[preview] += 1
        headers = {"X-Softmaxx-Preview": preview}
        if age is not None:
            headers["Age"] = str(int(age))
        n_prompt, exact = await count_prompt(gw.backend, chat_body)
        headers["X-Softmaxx-Token-Count"] = "exact" if exact else "estimate"
        return JSONResponse({"input_tokens": n_prompt}, headers=headers)

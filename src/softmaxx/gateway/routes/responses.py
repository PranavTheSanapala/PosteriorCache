"""OpenAI's Responses API, served as chat requests, with stored conversations."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..chat import ChatService
from ..core import Gateway
from ..errors import UPSTREAM_ERRORS, UpstreamStreamingResponse
from ..responses import (
    BadResponsesRequest,
    ResponseStream,
    chat_to_response,
    new_id,
    resolve_references,
    responses_to_chat,
)
from ..responses import error_body as responses_error
from ..streaming import sse
from .inner import ask_chat, passthrough_headers, sse_chunks


def register_response_routes(app: FastAPI, gw: Gateway, chat: ChatService, reasoning_control: str) -> None:
    async def response_events(body_iterator, stream: ResponseStream, keep) -> AsyncIterator[bytes]:
        started = False
        try:
            async for chunk in sse_chunks(body_iterator):
                for item in stream.feed(chunk):
                    started = True
                    yield item
        except UPSTREAM_ERRORS as exc:
            if not started:  # nothing sent yet: still time for an error status
                raise
            for item in stream.fail(gw.upstream_broke(exc)["message"]):
                yield item
            return
        last = stream.finish()
        if stream.complete:  # before the client learns the id is final
            keep(stream.response)
        for item in last:
            yield item

    def response_owner(request: Request) -> str:
        return gw.tenants.identify(request.headers) if gw.tenants is not None else "default"

    @app.post("/v1/responses", response_model=None)
    async def create_response(request: Request) -> Response:
        """OpenAI Responses API: translated to a chat completion, served
        through the same caches, scheduler and router, translated back.
        ``previous_response_id`` continues a stored conversation."""
        gw.metrics.by_api["responses"] += 1
        owner = response_owner(request)
        try:
            body = await request.json()
            history = None
            previous = body.get("previous_response_id") if isinstance(body, dict) else None
            if previous:
                found = gw.responses.get(previous, owner)
                if found is None:
                    raise BadResponsesRequest(
                        f"Previous response with id '{previous}' not found.",
                        "previous_response_id", "previous_response_not_found",
                    )
                history = found.conversation
            if isinstance(body, dict) and "input" in body:
                body["input"] = resolve_references(body["input"], lambda i: gw.responses.item(i, owner))
            chat_body, conversation = responses_to_chat(body, history, reasoning_control)
        except BadResponsesRequest as exc:
            return JSONResponse(responses_error(str(exc), exc.param, exc.code), status_code=400)
        except ValueError as exc:
            return JSONResponse(responses_error(f"invalid JSON: {exc}"), status_code=400)

        def keep(response: dict) -> None:
            if body.get("store") is not False:
                gw.responses.put(response, conversation, owner)

        response_id, created = new_id("resp"), time.time()
        reply = await ask_chat(chat, request, chat_body)
        headers = passthrough_headers(reply)
        if isinstance(reply, StreamingResponse):
            return UpstreamStreamingResponse(
                response_events(reply.body_iterator, ResponseStream(body, response_id, created), keep),
                refused=gw.upstream_failed,
                broken=lambda exc: sse({"error": gw.upstream_broke(exc)}),
                inner=reply, media_type="text/event-stream", headers=headers,
            )
        data = json.loads(reply.body)
        if reply.status_code < 400:
            data = chat_to_response(data, body, response_id, created)
            keep(data)
        return JSONResponse(data, status_code=reply.status_code, headers=headers)

    def no_response(response_id: str) -> JSONResponse:
        return JSONResponse(
            responses_error(f"Response with id '{response_id}' not found."), status_code=404
        )

    @app.get("/v1/responses/{response_id}")
    async def get_response(response_id: str, request: Request) -> JSONResponse:
        found = gw.responses.get(response_id, response_owner(request))
        return no_response(response_id) if found is None else JSONResponse(found.response)

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(response_id: str, request: Request) -> JSONResponse:
        if not gw.responses.delete(response_id, response_owner(request)):
            return no_response(response_id)
        return JSONResponse({"id": response_id, "object": "response", "deleted": True})

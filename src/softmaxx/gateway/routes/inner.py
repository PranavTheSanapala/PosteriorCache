"""Serving another chat API through the chat route: the request re-addressed, the
reply's headers and streamed chunks read back."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import Request
from fastapi.responses import Response

from ..chat import ChatService
from ..streaming import parse_sse_line


def as_chat_request(request: Request, chat_body: dict, always_usage: bool = True) -> Request:
    """The same HTTP request re-addressed to the chat route with a chat
    body. Anthropic's ``x-api-key`` becomes a bearer token so tenant keys
    work unchanged; every gateway header passes through."""
    if always_usage and chat_body.get("stream"):  # these APIs report usage at the end
        chat_body = {**chat_body, "stream_options": {"include_usage": True}}
    raw = json.dumps(chat_body).encode()
    drop = {b"content-length", b"x-api-key"}
    headers = [(k, v) for k, v in request.scope["headers"] if k not in drop]
    key = request.headers.get("x-api-key")
    if key and "authorization" not in request.headers:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    headers.append((b"content-length", str(len(raw)).encode()))
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return await request.receive()
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request({**request.scope, "headers": headers}, receive)


async def ask_chat(
    chat: ChatService, request: Request, chat_body: dict, always_usage: bool = True
) -> Response:
    """The chat route's reply to ``chat_body``, sent with the headers of
    ``request``. Its exceptions become the responses the registered
    handlers would have sent (429 shed, 401, ...)."""
    inner = as_chat_request(request, chat_body, always_usage)
    try:
        return await chat.answer(inner)
    except Exception as exc:
        for cls in type(exc).__mro__:
            handler = request.app.exception_handlers.get(cls)
            if handler is not None and cls is not Exception:
                return await handler(inner, exc)
        raise


def passthrough_headers(response: Response) -> dict[str, str]:
    skip = {"content-length", "content-type"}
    return {k: v for k, v in response.headers.items() if k not in skip}


async def sse_chunks(body_iterator) -> AsyncIterator[dict]:
    """The chat chunks inside a streamed chat reply."""
    buffer = ""
    async for piece in body_iterator:
        buffer += piece.decode() if isinstance(piece, bytes) else piece
        *lines, buffer = buffer.split("\n")
        for line in lines:
            chunk = parse_sse_line(line)
            if chunk is not None:
                yield chunk

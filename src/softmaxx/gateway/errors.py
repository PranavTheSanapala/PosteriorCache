"""Turning upstream failures into the replies clients expect.

A client should see what it would have seen talking to the model server
directly: a prompt that is too long is a 400 with the server's own message and
``code``, a rate limit is a 429 with its ``Retry-After``. What it should not
see is how the gateway reaches that server, so replica addresses stay in the
gateway's log. :func:`describe_failure` makes that split.

Streams need more care, because the HTTP status is sent before the body.
:class:`UpstreamStreamingResponse` holds the status line back until the
upstream has produced its first piece: a call refused before that gets a real
error status, and one that breaks later ends with an error event instead of a
cut connection.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
from fastapi.responses import Response, StreamingResponse

log = logging.getLogger("softmaxx.gateway")

# Errors that mean the upstream (every replica tried) failed the request.
UPSTREAM_ERRORS = (httpx.HTTPError, OSError, TimeoutError)

# The gateway's own credentials were refused; the client's key is fine.
CREDENTIAL_STATUSES = (401, 403, 407)


class BadRequest(ValueError):
    """The request is malformed in a way no upstream needs to see (400)."""

    def __init__(self, message: str, code: str = "invalid_request"):
        super().__init__(message)
        self.code = code


class UpstreamStreamError(httpx.HTTPError):
    """An upstream that answered 200 and then reported an error in-band, as a
    ``data: {"error": ...}`` event. ``response`` is the equivalent plain error
    reply, so callers can treat both kinds of failure the same way."""

    def __init__(self, error: Any):
        error = error if isinstance(error, dict) else {"message": str(error)}
        super().__init__(str(error.get("message") or "upstream error"))
        code = error.get("code")
        status = code if isinstance(code, int) and 400 <= code <= 599 else 502
        self.response = httpx.Response(status, json={"error": error})


class UnreadableReply(UpstreamStreamError):
    """An upstream that answered 200 with something that is not an answer: cut
    off, not JSON, or a stream with nothing in it."""

    def __init__(self, what: str):
        super().__init__({"message": f"the upstream's reply was {what}", "code": "upstream_bad_reply"})


class UnusableReply(httpx.HTTPError):
    """An upstream that answered 200 with something the gateway cannot use."""

    def __init__(self, message: str):
        super().__init__(message)
        self.response = httpx.Response(502, json={"error": {"message": message}})


@dataclass
class Failure:
    status: int
    error: dict[str, Any]  # the OpenAI-style ``error`` object
    headers: dict[str, str] = field(default_factory=dict)


def _upstream_error(response: httpx.Response) -> dict[str, Any] | None:
    """The error object in an upstream's reply: OpenAI's ``{"error": {...}}``
    or the flat ``{"object": "error", "message": ...}`` of older vLLM."""
    try:
        body = response.json()
    except (ValueError, httpx.StreamError):  # not JSON, or never read
        return None
    if not isinstance(body, dict):
        return None
    error = body.get("error", body)
    if isinstance(error, str):
        error = {"message": error}
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        return None
    return {k: error[k] for k in ("message", "type", "param", "code") if k in error}


def describe_failure(exc: BaseException) -> Failure:
    """What to tell the client about ``exc``, one of ``UPSTREAM_ERRORS``."""
    response = getattr(exc, "response", None)
    if response is None:
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return Failure(504, _gateway_error("the upstream did not answer in time", "upstream_timeout"))
        return Failure(502, _gateway_error("could not reach the upstream", "upstream_unreachable"))
    status = response.status_code
    if status in CREDENTIAL_STATUSES:
        return Failure(
            502, _gateway_error("the upstream refused the gateway's credentials", "upstream_auth")
        )
    if status < 400:  # a redirect or the like: not an answer we can use
        return Failure(502, _gateway_error(f"the upstream answered HTTP {status}", "upstream_status"))
    error = _upstream_error(response) or {"message": f"the upstream answered HTTP {status}"}
    error["type"] = error.get("type") or "upstream_error"
    headers = {}
    if "retry-after" in response.headers:
        headers["Retry-After"] = response.headers["retry-after"]
    return Failure(status, error, headers)


def log_failure(what: str, exc: BaseException) -> None:
    """The operator's side of a failure, addresses included, on one line."""
    detail = (str(exc).splitlines() or [""])[0]  # httpx appends a help link
    log.warning("%s: %s: %s", what, type(exc).__name__, detail)


def _gateway_error(message: str, code: str) -> dict[str, Any]:
    return {"message": message, "type": "upstream_error", "code": code}


class UpstreamStreamingResponse(StreamingResponse):
    """A streamed reply whose status waits for the upstream's first piece.

    ``refused(exc)`` builds the reply to send instead when the upstream fails
    before producing anything; ``broken(exc)`` builds the final bytes when it
    fails after the status line has gone out. Only errors of the body iterator
    are handled: a failing ``send`` means the client left, and propagates.

    However it ends, the body is closed before the request is over, and so is
    that of ``inner``, the streamed reply this one translates. Left to the
    garbage collector, a client that leaves while a chunk is being sent keeps
    its place at the model server until the collector comes by.
    """

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        refused: Callable[[Exception], Response],
        broken: Callable[[Exception], bytes],
        inner: StreamingResponse | None = None,
        **kwargs: Any,
    ):
        super().__init__(content, **kwargs)
        self.refused, self.broken = refused, broken
        self.inner = inner

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                for reply in (self, self.inner):
                    aclose = getattr(getattr(reply, "body_iterator", None), "aclose", None)
                    if aclose is not None:
                        await aclose()

    async def stream_response(self, send) -> None:
        pieces = aiter(self.body_iterator)
        try:
            piece = await anext(pieces, None)
        except UPSTREAM_ERRORS as exc:
            reply = self.refused(exc)
            await _start(send, reply)
            await send({"type": "http.response.body", "body": reply.body, "more_body": False})
            return
        await _start(send, self)
        while piece is not None:
            await send({"type": "http.response.body", "body": piece, "more_body": True})
            try:
                piece = await anext(pieces, None)
            except UPSTREAM_ERRORS as exc:
                await send({"type": "http.response.body", "body": self.broken(exc), "more_body": True})
                break
        await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _start(send, reply: Response) -> None:
    await send(
        {"type": "http.response.start", "status": reply.status_code, "headers": reply.raw_headers}
    )

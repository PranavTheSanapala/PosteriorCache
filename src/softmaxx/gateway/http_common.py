"""What every route shares: the gateway's request headers, reading a JSON body,
and the shape of an error."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from .anthropic import chat_error_to_message
from .completions import PROMPT_FIELD
from .errors import BadRequest
from .message_batches import MESSAGES_ENDPOINT

CATEGORY_HEADER = "x-softmaxx-category"
DEADLINE_HEADER = "x-softmaxx-deadline-ms"
PRIORITY_HEADER = "x-softmaxx-priority"


class BadPriority(ValueError):
    """The priority header named an unknown class."""


def error_reply(request: Request, status: int, error: dict[str, Any]) -> JSONResponse:
    """An error in the shape the called API uses. The other translated APIs
    re-shape the chat route's errors themselves."""
    body: dict[str, Any] = {"error": error}
    if request.url.path.startswith(f"{MESSAGES_ENDPOINT}/batches"):
        body = chat_error_to_message(status, body)
    return JSONResponse(body, status_code=status)


async def json_object(request: Request) -> dict[str, Any]:
    """The request body, or :class:`BadRequest` if it is not a JSON object."""
    try:
        body = await request.json()
    except ValueError as exc:  # bad JSON or bad UTF-8
        raise BadRequest(f"the request body is not valid JSON: {exc}", "invalid_json") from exc
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    return body


async def chat_request(request: Request) -> dict[str, Any]:
    """A chat request whose ``messages`` the gateway can read. Everything else
    is left for the upstream to judge."""
    body = await json_object(request)
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("'messages' must be a list of message objects")
    if PROMPT_FIELD in body and not getattr(request.state, "raw_prompt", False):
        raise BadRequest(f"unknown field '{PROMPT_FIELD}'")  # set by /v1/completions only
    return body


def reply_headers(outcome: str, age: float | None) -> dict[str, str]:
    """How an answer was served, and its age if it came from a cache."""
    headers = {"X-Softmaxx": outcome}
    if age is not None:
        headers["Age"] = str(int(age))
    return headers

"""Server-sent-event helpers for streaming chat completions.

OpenAI-compatible servers stream ``chat.completion.chunk`` objects as SSE
``data:`` lines ending with ``data: [DONE]``. The gateway needs three things:

* encode chunks as SSE (``sse``, ``DONE``),
* replay a cached, complete response as a chunk stream (``response_to_chunks``)
  so streaming clients get cache hits too,
* rebuild a complete response from a streamed one (``StreamAccumulator``) so a
  streamed miss can be offered to the cache like any other response.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from .backends import ChatResponse

Chunk = dict[str, Any]
DONE = b"data: [DONE]\n\n"


def sse(chunk: Chunk) -> bytes:
    return b"data: " + json.dumps(chunk, separators=(",", ":")).encode() + b"\n\n"


def parse_sse_line(line: str) -> Chunk | None:
    """Decode one SSE line; ``None`` for blanks, comments and ``[DONE]``."""
    if not line.startswith("data:"):
        return None
    data = line[len("data:"):].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


def split_text(text: str) -> list[str]:
    """Split text into word-sized pieces that concatenate back to ``text``."""
    pieces, start = [], 0
    for i in range(1, len(text) + 1):
        if i == len(text) or (text[i] == " " and text[i - 1] != " "):
            pieces.append(text[start:i])
            start = i
    return pieces


def _chunk(response: ChatResponse, delta: dict, finish: str | None = None) -> Chunk:
    return {
        "id": response.get("id", "chatcmpl"),
        "object": "chat.completion.chunk",
        "created": response.get("created", 0),
        "model": response.get("model", ""),
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def response_to_chunks(response: ChatResponse) -> Iterator[Chunk]:
    """Turn a complete (single-choice) response into the chunks a server
    would have streamed: a role chunk, content pieces, a finish chunk and a
    final usage chunk when the response has usage."""
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message", {})
    yield _chunk(response, {"role": message.get("role", "assistant"), "content": ""})
    for piece in split_text(message.get("content") or ""):
        yield _chunk(response, {"content": piece})
    yield _chunk(response, {}, choice.get("finish_reason") or "stop")
    if "usage" in response:
        yield {**_chunk(response, {}), "choices": [], "usage": response["usage"]}


class StreamAccumulator:
    """Folds streamed chunks back into a ``chat.completion`` response."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.role = "assistant"
        self.parts: list[str] = []
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self.chunks = 0

    def add(self, chunk: Chunk) -> None:
        self.chunks += 1
        for k in ("id", "created", "model"):
            if k in chunk:
                self.meta.setdefault(k, chunk[k])
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            self.role = delta.get("role") or self.role
            if delta.get("content"):
                self.parts.append(delta["content"])
            self.finish_reason = choice.get("finish_reason") or self.finish_reason

    @property
    def complete(self) -> bool:
        """True once the stream reached a finish reason."""
        return self.finish_reason is not None

    def response(self) -> ChatResponse:
        out: ChatResponse = {
            "id": self.meta.get("id", "chatcmpl"),
            "object": "chat.completion",
            "created": self.meta.get("created", 0),
            "model": self.meta.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": self.role, "content": "".join(self.parts)},
                    "finish_reason": self.finish_reason,
                }
            ],
        }
        if self.usage is not None:
            out["usage"] = self.usage
        return out

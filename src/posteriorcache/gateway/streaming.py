"""Server-sent-event helpers for streaming chat completions.

OpenAI-compatible servers stream ``chat.completion.chunk`` objects as SSE
``data:`` lines ending with ``data: [DONE]``. The gateway needs three things:

* encode chunks as SSE (``sse``, ``DONE``),
* replay a cached, complete response as a chunk stream (``response_to_chunks``)
  so streaming clients get cache hits too,
* rebuild a complete response from a streamed one (``StreamAccumulator``) so a
  streamed miss can be offered to the cache like any other response,
* fan one upstream stream out to every client asking for the same thing at
  the same time (``StreamFanout``), so N identical streamed misses cost one
  backend call instead of N.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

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
    final usage chunk when the response has usage.

    Token logprobs, when the response has them, are spread over the content
    chunks in order (``choices[0].logprobs.content`` on each chunk, as OpenAI
    streams them), so a consumer can judge confidence before the end. Tool
    calls follow the text, one chunk each with the whole call."""
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message", {})
    yield _chunk(response, {"role": message.get("role", "assistant"), "content": ""})
    pieces = split_text(message.get("content") or "")
    tokens = list((choice.get("logprobs") or {}).get("content") or [])
    for i, piece in enumerate(pieces):
        chunk = _chunk(response, {"content": piece})
        if tokens:
            lo, hi = len(tokens) * i // len(pieces), len(tokens) * (i + 1) // len(pieces)
            chunk["choices"][0]["logprobs"] = {"content": tokens[lo:hi]}
        yield chunk
    for i, call in enumerate(message.get("tool_calls") or []):
        yield _chunk(response, {"tool_calls": [{"index": i, **call}]})
    if message.get("refusal"):
        yield _chunk(response, {"refusal": message["refusal"]})
    yield _chunk(response, {}, choice.get("finish_reason") or "stop")
    if "usage" in response:
        yield {**_chunk(response, {}), "choices": [], "usage": response["usage"]}


class StreamAccumulator:
    """Folds streamed chunks back into a ``chat.completion`` response."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.role = "assistant"
        self.parts: list[str] = []
        self.refusal: list[str] = []
        self.tool_calls: dict[int, dict] = {}  # by streamed index
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self.logprobs: list[dict] = []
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
            if delta.get("refusal"):
                self.refusal.append(delta["refusal"])
            for piece in delta.get("tool_calls") or []:
                self._add_tool_call(piece)
            self.logprobs.extend((choice.get("logprobs") or {}).get("content") or [])
            self.finish_reason = choice.get("finish_reason") or self.finish_reason

    def _add_tool_call(self, piece: dict) -> None:
        """The first piece of a call carries its id and name; ``arguments``
        arrives in fragments that concatenate to one JSON string."""
        call = self.tool_calls.setdefault(
            piece.get("index", 0),
            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
        )
        call["id"] = piece.get("id") or call["id"]
        call["type"] = piece.get("type") or call["type"]
        fn = piece.get("function") or {}
        call["function"]["name"] = fn.get("name") or call["function"]["name"]
        call["function"]["arguments"] += fn.get("arguments") or ""

    def message(self) -> dict[str, Any]:
        text = "".join(self.parts)
        out: dict[str, Any] = {"role": self.role, "content": text}
        if self.tool_calls:
            out["content"] = text or None
            out["tool_calls"] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        if self.refusal:
            out["refusal"] = "".join(self.refusal)
        return out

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
                    "message": self.message(),
                    "finish_reason": self.finish_reason,
                }
            ],
        }
        if self.logprobs:
            out["choices"][0]["logprobs"] = {"content": list(self.logprobs)}
        if self.usage is not None:
            out["usage"] = self.usage
        return out


class StreamOrphaned(Exception):
    """The shared upstream call was cancelled because every client left."""


class StreamFanout:
    """Broadcasts one upstream chunk stream to any number of subscribers.

    A background task pumps ``source`` into a shared buffer. Each
    ``subscribe()`` iterator replays the buffer from the first chunk and then
    follows the live stream, so a client that joins late still receives the
    whole response, and receives it as fast as the upstream produces it. The
    pump does not depend on any one subscriber: if the client that started the
    stream disconnects, the others keep going and the finished response can
    still be cached. ``on_done`` runs once the upstream ends, with this fanout.

    ``on_orphan`` decides what happens when the last listener (a subscriber or
    a :meth:`result` waiter) leaves before the upstream ends: if it returns
    true, the upstream call is cancelled (so the backend stops generating for
    nobody), ``orphaned`` is set and ``error`` becomes :class:`StreamOrphaned`;
    otherwise the call runs on so its answer can be cached.
    """

    def __init__(
        self,
        source: AsyncIterator[Chunk],
        on_done: Callable[[StreamFanout], None] | None = None,
        on_orphan: Callable[[StreamFanout], bool] | None = None,
    ) -> None:
        self.chunks: list[Chunk] = []
        self.accumulator = StreamAccumulator()
        self.done = False
        self.error: BaseException | None = None
        self.subscribers = 0  # ever subscribed
        self.listeners = 0  # subscribers and result() waiters still attached
        self.orphaned = False
        self._on_orphan = on_orphan
        self._changed = asyncio.Condition()
        self._on_done = on_done
        self._callbacks: list[Callable[[StreamFanout], None]] = []
        self.task = asyncio.create_task(self._pump(source))

    async def _pump(self, source: AsyncIterator[Chunk]) -> None:
        try:
            async for chunk in source:
                self.accumulator.add(chunk)
                self.chunks.append(chunk)
                async with self._changed:
                    self._changed.notify_all()
        except Exception as exc:  # surfaced to every subscriber
            self.error = exc
        except asyncio.CancelledError:
            if not self.orphaned:
                raise
            self.error = StreamOrphaned("every client left; upstream call cancelled")
        finally:
            self.done = True
            async with self._changed:
                self._changed.notify_all()
            if self._on_done is not None:
                self._on_done(self)
            callbacks, self._callbacks = self._callbacks, []
            for fn in callbacks:
                fn(self)

    def add_done_callback(self, fn: Callable[[StreamFanout], None]) -> None:
        """Run ``fn(self)`` once the upstream ends (at once if it already has).

        Lets a subscriber that leaves early still settle up when the shared
        upstream call it started finishes without it.
        """
        if self.done:
            fn(self)
        else:
            self._callbacks.append(fn)

    async def subscribe(self) -> AsyncIterator[Chunk]:
        """Every chunk of the stream, from the start; raises the upstream
        error, if any, after the chunks that arrived before it."""
        self.subscribers += 1
        self.listeners += 1
        sent = 0
        try:
            while True:
                while sent < len(self.chunks):
                    yield self.chunks[sent]
                    sent += 1
                if self.done:
                    break
                async with self._changed:
                    await self._changed.wait_for(lambda n=sent: self.done or len(self.chunks) > n)
        finally:
            self._leave()
        if self.error is not None:
            raise self.error

    def _leave(self) -> None:
        self.listeners -= 1
        if (self.listeners == 0 and not self.done and not self.orphaned
                and self._on_orphan is not None and self._on_orphan(self)):
            self.orphaned = True
            self.task.cancel()

    async def result(self) -> ChatResponse:
        """Wait for the stream to end and return it as one complete response,
        for non-streaming clients that join a streamed miss."""
        self.listeners += 1
        try:
            await asyncio.shield(self.task)
        finally:
            self._leave()
        if self.error is not None:
            raise self.error
        if not self.accumulator.complete:
            raise RuntimeError("upstream stream ended without a finish reason")
        return self.accumulator.response()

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
from contextlib import asynccontextmanager
from typing import Any

from .audio import SpokenAnswer, spoken_deltas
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


# Parts of a chat completion this module handles by name. Servers add their own
# (``reasoning_content``, ``system_fingerprint``, Gemini's thought signatures);
# those are carried through as they are, in both directions.
_RESPONSE_FIELDS = frozenset({"id", "object", "created", "model", "choices", "usage"})
_CHOICE_FIELDS = frozenset({"index", "message", "delta", "finish_reason", "logprobs"})
_MESSAGE_FIELDS = frozenset({"role", "content", "refusal", "tool_calls"})
# Padding that means nothing outside the chunk it came in.
_CHUNK_ONLY = frozenset({"obfuscation"})
# Values that name something: a repeat replaces the old one, never extends it.
_NAMES = frozenset({"id", "name", "type", "role", "index", "format", "signature"})


def _extras(obj: dict, known: frozenset[str]) -> dict[str, Any]:
    """The fields of ``obj`` that have a value and no code of their own here."""
    return {k: v for k, v in obj.items() if k not in known and k not in _CHUNK_ONLY and v is not None}


def _merge(into: dict[str, Any], delta: dict[str, Any]) -> None:
    """Fold a streamed fragment into what came before it: text and lists
    continue, objects merge field by field, anything else is replaced."""
    for k, new in delta.items():
        if new is None:
            continue
        old = into.get(k)
        if isinstance(new, dict):
            if not isinstance(old, dict):
                old = into[k] = {}
            _merge(old, new)
        elif isinstance(new, list):
            into[k] = [*old, *new] if isinstance(old, list) else list(new)
        elif isinstance(new, str) and isinstance(old, str) and k not in _NAMES:
            into[k] = old + new
        else:
            into[k] = new


def is_reasoning(field: str) -> bool:
    """``reasoning_content`` (DeepSeek, SGLang) or ``reasoning`` (vLLM)."""
    return field.startswith("reasoning")


def _chunk(response: ChatResponse, delta: dict, finish: str | None = None, index: int = 0) -> Chunk:
    labels = {
        k: v for k, v in _extras(response, _RESPONSE_FIELDS).items() if not isinstance(v, (dict, list))
    }
    return {
        "id": response.get("id", "chatcmpl"),
        "object": "chat.completion.chunk",
        "created": response.get("created", 0),
        "model": response.get("model", ""),
        **labels,
        "choices": [{"index": index, "delta": delta, "finish_reason": finish}],
    }


def response_to_chunks(response: ChatResponse) -> Iterator[Chunk]:
    """Turn a complete response into the chunks a server would have streamed:
    for each answer a role chunk, content pieces and a finish chunk, then a
    final usage chunk when the response has usage. With several answers
    (``n`` > 1) they come one after the other, told apart by ``index``.

    Token logprobs, when the response has them, are spread over the content
    chunks in order (``choices[0].logprobs.content`` on each chunk, as OpenAI
    streams them), so a consumer can judge confidence before the end. Tool
    calls follow the text, one chunk each with the whole call.

    Fields only some servers send are replayed too: reasoning before the
    answer, as it was generated, and the rest where a client that reads the
    stream to its end finds them."""
    choices = response.get("choices") or [{}]
    for i, choice in enumerate(choices):
        *chunks, last = _choice_chunks(response, choice, i)
        yield from chunks
        if i == len(choices) - 1:
            for k, v in _extras(response, _RESPONSE_FIELDS).items():
                last.setdefault(k, v)
        yield last
    if "usage" in response:
        yield {**_chunk(response, {}), "choices": [], "usage": response["usage"]}


def _choice_chunks(response: ChatResponse, choice: dict, position: int) -> Iterator[Chunk]:
    """The chunks of one answer; the last one carries its finish reason."""
    index = choice.get("index", position)

    def chunk(delta: dict, finish: str | None = None) -> Chunk:
        return _chunk(response, delta, finish, index)

    message = choice.get("message", {})
    yield chunk({"role": message.get("role", "assistant"), "content": ""})
    extras = _extras(message, _MESSAGE_FIELDS)
    for name in [k for k, v in extras.items() if is_reasoning(k) and isinstance(v, str)]:
        for piece in split_text(extras.pop(name)):
            yield chunk({name: piece})
    pieces = split_text(message.get("content") or "")
    tokens = list((choice.get("logprobs") or {}).get("content") or [])
    for i, piece in enumerate(pieces):
        out = chunk({"content": piece})
        if tokens:
            lo, hi = len(tokens) * i // len(pieces), len(tokens) * (i + 1) // len(pieces)
            out["choices"][0]["logprobs"] = {"content": tokens[lo:hi]}
        yield out
    if isinstance(extras.get("audio"), dict):
        audio = extras.pop("audio")
        for delta in spoken_deltas(audio, split_text(audio.get("transcript") or "")):
            yield chunk({"audio": delta})
    for i, call in enumerate(message.get("tool_calls") or []):
        yield chunk({"tool_calls": [{"index": i, **call}]})
    if message.get("refusal"):
        yield chunk({"refusal": message["refusal"]})
    if extras:
        yield chunk(extras)
    last = chunk({}, choice.get("finish_reason") or "stop")
    last["choices"][0].update(_extras(choice, _CHOICE_FIELDS))
    if tokens and not pieces:  # no text to spread them over
        last["choices"][0]["logprobs"] = {"content": tokens}
    yield last


class StreamedAnswer:
    """One answer (``choices`` entry) of a streamed response, so far."""

    def __init__(self) -> None:
        self.role = "assistant"
        self.parts: list[str] = []
        self.refusal: list[str] = []
        self.audio: SpokenAnswer | None = None
        self.tool_calls: dict[int, dict] = {}  # by streamed index
        self.finish_reason: str | None = None
        self.logprobs: list[dict] = []
        self.extras: dict[str, Any] = {}
        self.message_extras: dict[str, Any] = {}

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def add(self, choice: dict) -> None:
        delta = choice.get("delta") or {}
        self.role = delta.get("role") or self.role
        if delta.get("content"):
            self.parts.append(delta["content"])
        if delta.get("refusal"):
            self.refusal.append(delta["refusal"])
        for piece in delta.get("tool_calls") or []:
            self._add_tool_call(piece)
        extras = _extras(delta, _MESSAGE_FIELDS)
        if isinstance(extras.get("audio"), dict):
            self.audio = self.audio or SpokenAnswer()
            self.audio.add(extras.pop("audio"))
        _merge(self.message_extras, extras)
        _merge(self.extras, _extras(choice, _CHOICE_FIELDS))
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
        _merge(call["function"], _extras(fn, frozenset({"name", "arguments"})))
        _merge(call, _extras(piece, frozenset({"index", "id", "type", "function"})))

    def message(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.text}
        if self.tool_calls:
            out["content"] = self.text or None
            out["tool_calls"] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        if self.audio is not None:
            out["content"] = self.text or None
            out["audio"] = self.audio.whole()
        if self.refusal:
            out["refusal"] = "".join(self.refusal)
        out.update(self.message_extras)
        return out

    def generated_text(self) -> str:
        """The reasoning, the answer (or the transcript of a spoken one) and
        the arguments of its calls. Servers
        that send the reasoning under two names are counted once."""
        reasoning = [v for k, v in self.message_extras.items() if is_reasoning(k) and isinstance(v, str)]
        calls = [c["function"] for c in self.tool_calls.values()]
        calls.append(self.message_extras.get("function_call") or {})
        return "".join([
            max(reasoning, key=len, default=""), *self.parts, *self.refusal,
            *(self.audio.transcript if self.audio is not None else ()),
            *(c.get("name", "") + c.get("arguments", "") for c in calls),
        ])

    def as_choice(self, index: int) -> dict[str, Any]:
        out = {
            "index": index,
            "message": self.message(),
            "finish_reason": self.finish_reason,
            **self.extras,
        }
        if self.logprobs:
            out["logprobs"] = {"content": list(self.logprobs)}
        return out


class StreamAccumulator:
    """Folds streamed chunks back into a ``chat.completion`` response, with
    any fields the server added to the message, the choice or the response.

    A request with ``n`` > 1 streams its answers interleaved, each chunk
    naming its answer by ``index``; ``answers`` keeps them apart."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.answers: dict[int, StreamedAnswer] = {}  # by streamed index
        self.usage: dict | None = None
        self.extras: dict[str, Any] = {}  # of the response, as first sent
        self.chunks = 0

    def add(self, chunk: Chunk) -> None:
        self.chunks += 1
        for k in ("id", "created", "model"):
            if k in chunk:
                self.meta.setdefault(k, chunk[k])
        for k, v in _extras(chunk, _RESPONSE_FIELDS).items():
            self.extras.setdefault(k, v)
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            self.answers.setdefault(choice.get("index") or 0, StreamedAnswer()).add(choice)

    def generated_text(self) -> str:
        """Everything the model wrote so far, for estimating its tokens."""
        return "".join(a.generated_text() for a in self.answers.values())

    def spoken_tokens(self) -> int:
        """Estimated tokens of the sound so far, next to its transcript's."""
        return sum(a.audio.tokens() for a in self.answers.values() if a.audio is not None)

    @property
    def logprob_count(self) -> int:
        """Tokens that came with a logprob, over all answers."""
        return sum(len(a.logprobs) for a in self.answers.values())

    @property
    def complete(self) -> bool:
        """True once every answer that was started has its finish reason."""
        return bool(self.answers) and all(
            a.finish_reason is not None for a in self.answers.values()
        )

    def response(self) -> ChatResponse:
        out: ChatResponse = {
            "id": self.meta.get("id", "chatcmpl"),
            "object": "chat.completion",
            "created": self.meta.get("created", 0),
            "model": self.meta.get("model", ""),
            **self.extras,
            # An empty stream still reads as one, unfinished, answer.
            "choices": [self.answers[i].as_choice(i) for i in sorted(self.answers)]
            or [StreamedAnswer().as_choice(0)],
        }
        if self.usage is not None:
            out["usage"] = self.usage
        return out


class StreamOrphaned(Exception):
    """The shared upstream call was cancelled because every client left."""


@asynccontextmanager
async def closing(source: Any) -> AsyncIterator[Any]:
    """``source``, closed on the way out if it can be. A plain ``async for`` that
    is abandoned leaves that to the garbage collector, whenever it comes by."""
    try:
        yield source
    finally:
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            await aclose()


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
            async with closing(source):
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

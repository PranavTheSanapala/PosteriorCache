"""A model's reasoning in chat completions, for the translated APIs.

Servers agree that reasoning is text next to the message's ``content``, but not
on its name: DeepSeek and SGLang say ``reasoning_content``, vLLM renamed it to
``reasoning``, and some send both with the same text.

It also has to travel back. A server that reasons between tool calls needs the
earlier reasoning in the history (DeepSeek refuses the request without it),
while in a conversation without tools it is ignored. So it is sent back exactly
when the request has tools; without them, a client that kept the reasoning and
one that dropped it share a cache entry.
"""

from __future__ import annotations

from collections.abc import Iterable

REASONING_FIELDS = ("reasoning_content", "reasoning")


class ReasoningReader:
    """Reads reasoning from one message, or from the deltas of one stream.

    A server that uses both names would be read twice, and a replayed stream
    sends one name after the other, so the first name seen is kept."""

    def __init__(self) -> None:
        self.field: str | None = None

    def read(self, message: dict) -> str:
        for name in REASONING_FIELDS if self.field is None else (self.field,):
            value = message.get(name)
            if isinstance(value, str) and value:
                self.field = name
                return value
        return ""


def reasoning_of(message: dict) -> str:
    return ReasoningReader().read(message)


def history_for_upstream(messages: Iterable[dict], tools: bool) -> list[dict]:
    """``messages`` with their reasoning under both names if the request has
    ``tools``, without it otherwise. The originals are left as they are."""
    out = []
    for message in messages:
        text = reasoning_of(message)
        if text:
            message = {k: v for k, v in message.items() if k not in REASONING_FIELDS}
            if tools:
                message.update(dict.fromkeys(REASONING_FIELDS, text))
        out.append(message)
    return out

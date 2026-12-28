"""A model's reasoning in chat completions, for the translated APIs.

Servers agree that reasoning is text next to the message's ``content``, but not
on its name: DeepSeek and SGLang say ``reasoning_content``, vLLM renamed it to
``reasoning``, and some send both with the same text.

It also has to travel back. A server that reasons between tool calls needs the
earlier reasoning in the history (DeepSeek refuses the request without it),
while in a conversation without tools it is ignored. So it is sent back exactly
when the request has tools; without them, a client that kept the reasoning and
one that dropped it share a cache entry.

How much a model reasons is asked for in different words too, and a server may
refuse words it does not know. ``reasoning_controls`` writes the request in the
dialect the operator says the model servers speak.
"""

from __future__ import annotations

from collections.abc import Iterable

REASONING_FIELDS = ("reasoning_content", "reasoning")

# What ``--reasoning-control`` accepts. ``off`` sends nothing.
DIALECTS = ("off", "openai", "vllm", "llamacpp", "deepseek")


def reasoning_controls(
    dialect: str, enabled: bool | None = None, effort: str | None = None, budget: int | None = None
) -> dict:
    """Chat completion fields that ask for this much reasoning.

    ``enabled`` is None when the client left that to the model. Turning
    reasoning off wins over ``effort`` and ``budget``. A dialect without a word
    for a setting leaves it out: only vLLM and llama.cpp take a token budget."""
    if dialect not in DIALECTS:
        raise ValueError(f"reasoning control must be one of {', '.join(DIALECTS)}")
    if dialect == "off":
        return {}
    if enabled is False or effort == "none":
        if dialect == "deepseek":
            return {"thinking": {"type": "disabled"}}
        off: dict = {"reasoning_effort": "none"}
        if dialect in ("vllm", "llamacpp"):
            # Older releases (seen on vLLM 0.19.1) take the effort and reason anyway.
            # Chat templates without this switch ignore it.
            off["chat_template_kwargs"] = {"enable_thinking": False}
        return off
    out: dict = {}
    if effort is not None:
        out["reasoning_effort"] = effort
    if dialect == "deepseek" and enabled:
        out["thinking"] = {"type": "enabled"}
    if dialect == "vllm" and budget is not None:
        out["thinking_token_budget"] = budget
    if dialect == "llamacpp" and budget is not None:
        out["thinking_budget_tokens"] = budget
    return out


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

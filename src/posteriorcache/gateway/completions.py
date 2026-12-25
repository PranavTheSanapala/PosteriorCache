"""The older OpenAI Completions API (``/v1/completions``) on the chat path.

Code editors (fill-in-the-middle with ``suffix``), base models, evaluation
harnesses (``echo`` with ``logprobs``) and vLLM's own benchmark still send a
raw ``prompt`` instead of ``messages``. Such a prompt must not be turned into
a chat message: the model server would wrap it in its chat template and the
answer would change.

So only the envelope is translated. :func:`to_chat` moves the prompt into
:data:`PROMPT_FIELD` of an otherwise chat-shaped request, which the cache,
coalescing, scheduler, router and billing handle like any other. The backend
sees the field, sends the original request to the upstream's own
``/completions`` (:func:`upstream_body`) and shapes the reply as a chat reply
(:func:`reply_to_chat`). At the front door :func:`reply_from_chat` and
:class:`CompletionStream` turn it back.

Several prompts in one request (:func:`split_prompts`) are served one by one,
so each has its own cache entry, and joined again by :func:`join_replies`.
"""

from __future__ import annotations

from typing import Any

from .errors import BadRequest

PROMPT_FIELD = "posteriorcache_prompt"
MAX_PROMPTS = 2048  # OpenAI's limit

Prompt = str | list[int]

_CHOICE_FIELDS = frozenset({"index", "text", "message", "delta", "finish_reason", "logprobs"})
_REPLY_FIELDS = frozenset({"object", "choices"})


def is_completion(body: dict[str, Any]) -> bool:
    return PROMPT_FIELD in body


def raw_prompt(body: dict[str, Any]) -> Prompt:
    return body[PROMPT_FIELD]


def _is_tokens(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(t) is int for t in value)


def split_prompts(body: dict[str, Any]) -> list[Prompt]:
    """The prompts of a completions request: a string, a list of token ids, or
    a list of either."""
    prompt = body.get("prompt")
    if isinstance(prompt, str) or _is_tokens(prompt):
        return [prompt]
    if isinstance(prompt, list) and prompt and all(isinstance(p, str) or _is_tokens(p) for p in prompt):
        if len(prompt) > MAX_PROMPTS:
            raise BadRequest(f"at most {MAX_PROMPTS} prompts per request, got {len(prompt)}")
        return prompt
    raise BadRequest("'prompt' must be a string, a list of token ids, or a list of either")


def to_chat(body: dict[str, Any], prompt: Prompt) -> dict[str, Any]:
    """The chat-shaped request for one ``prompt`` of a completions request.

    ``logprobs`` is a count here and a flag in chat, where the count is
    ``top_logprobs``. Every other option passes through by name."""
    if PROMPT_FIELD in body:
        raise BadRequest(f"unknown field '{PROMPT_FIELD}'")
    out = {k: v for k, v in body.items() if k not in ("prompt", "logprobs")}
    out |= {"messages": [], PROMPT_FIELD: prompt}
    wanted = body.get("logprobs")
    if type(wanted) is int:
        out |= {"logprobs": True, "top_logprobs": wanted}
    elif wanted is True:  # not in OpenAI's API, but servers accept it
        out["logprobs"] = True
    elif wanted is not None and wanted is not False:
        raise BadRequest("'logprobs' must be a whole number")
    return out


def upstream_body(body: dict[str, Any]) -> dict[str, Any]:
    """Undo :func:`to_chat` for the model server."""
    drop = ("messages", PROMPT_FIELD, "logprobs", "top_logprobs")
    out = {k: v for k, v in body.items() if k not in drop}
    out["prompt"] = raw_prompt(body)
    if body.get("logprobs"):  # a bare flag (the model cascade sets one) means one
        out["logprobs"] = body.get("top_logprobs", 1)
    return out


def _tokens_to_chat(logprobs: Any) -> Any:
    """Parallel lists of tokens to chat's list of token objects. A shape this
    does not know (llama.cpp already answers in chat's) is left alone."""
    if not isinstance(logprobs, dict) or not isinstance(logprobs.get("tokens"), list):
        return logprobs
    tokens = logprobs["tokens"]

    def column(name: str) -> list:
        values = logprobs.get(name) or []
        return [*values, *[None] * (len(tokens) - len(values))]

    content = []
    columns = zip(
        tokens, column("token_logprobs"), column("top_logprobs"), column("text_offset"), strict=False
    )
    for token, logprob, top, offset in columns:
        entry: dict[str, Any] = {"token": token, "logprob": logprob}
        if top is not None:
            entry["top_logprobs"] = [{"token": t, "logprob": lp} for t, lp in top.items()]
        if offset is not None:
            entry["text_offset"] = offset
        content.append(entry)
    return {"content": content}


def _tokens_from_chat(logprobs: Any, position: int = 0) -> tuple[dict[str, list] | None, int]:
    """The reverse of :func:`_tokens_to_chat`. Offsets the server did not give
    are counted from ``position``; also returns where the next token starts."""
    content = (logprobs or {}).get("content")
    if not content:
        return None, position
    offsets = []
    for t in content:
        position = t.get("text_offset", position)
        offsets.append(position)
        position += len(t.get("token") or "")
    tops = [t.get("top_logprobs") for t in content]
    return {
        "tokens": [t.get("token") for t in content],
        "token_logprobs": [t.get("logprob") for t in content],
        "top_logprobs": None if not any(tops) else [
            None if top is None else {p["token"]: p["logprob"] for p in top} for top in tops
        ],
        "text_offset": offsets,
    }, position


def _rest(obj: dict[str, Any], known: frozenset[str]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if k not in known}


def _choice_to_chat(choice: dict[str, Any], holder: str) -> dict[str, Any]:
    text = choice.get("text") or ""
    out = {
        "index": choice.get("index") or 0,
        holder: {"role": "assistant", "content": text} if holder == "message" else {"content": text},
        "finish_reason": choice.get("finish_reason"),
        **_rest(choice, _CHOICE_FIELDS),
    }
    if choice.get("logprobs") is not None:
        out["logprobs"] = _tokens_to_chat(choice["logprobs"])
    return out


def reply_to_chat(reply: dict[str, Any]) -> dict[str, Any]:
    """An upstream ``text_completion`` as a ``chat.completion``."""
    choices = [_choice_to_chat(c, "message") for c in reply.get("choices") or []]
    return {**reply, "object": "chat.completion", "choices": choices}


def chunk_to_chat(chunk: dict[str, Any]) -> dict[str, Any]:
    """An upstream streamed ``text_completion`` as a ``chat.completion.chunk``."""
    choices = [_choice_to_chat(c, "delta") for c in chunk.get("choices") or []]
    return {**chunk, "object": "chat.completion.chunk", "choices": choices}


def reply_from_chat(reply: dict[str, Any]) -> dict[str, Any]:
    """The ``text_completion`` for the client."""
    choices = [
        {
            "index": c.get("index", i),
            "text": (c.get("message") or {}).get("content") or "",
            "logprobs": _tokens_from_chat(c.get("logprobs"))[0],
            "finish_reason": c.get("finish_reason"),
            **_rest(c, _CHOICE_FIELDS),
        }
        for i, c in enumerate(reply.get("choices") or [])
    ]
    return {**_rest(reply, _REPLY_FIELDS), "object": "text_completion", "choices": choices}


class CompletionStream:
    """Turns the chat chunks of one reply into ``text_completion`` chunks."""

    def __init__(self) -> None:
        self._positions: dict[int, int] = {}  # text offset reached, by answer

    def feed(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """The chunk to send, or None for one that only opens a chat message."""
        choices = []
        for c in chunk.get("choices") or []:
            index = c.get("index") or 0
            text = (c.get("delta") or {}).get("content") or ""
            logprobs, self._positions[index] = _tokens_from_chat(
                c.get("logprobs"), self._positions.get(index, 0)
            )
            extras = _rest(c, _CHOICE_FIELDS)
            if text or logprobs or extras or c.get("finish_reason"):
                choices.append({
                    "index": index, "text": text, "logprobs": logprobs,
                    "finish_reason": c.get("finish_reason"), **extras,
                })
        if chunk.get("choices") and not choices:
            return None
        return {**_rest(chunk, _REPLY_FIELDS), "object": "text_completion", "choices": choices}


def _add(into: dict[str, Any], usage: dict[str, Any]) -> None:
    for k, v in usage.items():
        if isinstance(v, dict):
            _add(into.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            into[k] = into.get(k, 0) + v
        elif v is not None:
            into[k] = v if into.get(k, v) == v else "partial"


def join_replies(replies: list[dict[str, Any]], per_prompt: int) -> dict[str, Any]:
    """One reply for several prompts: the answers to prompt ``i`` start at
    index ``i * per_prompt``, as OpenAI numbers them, and usage is summed."""
    choices = [
        {**c, "index": i * per_prompt + c["index"]} for i, r in enumerate(replies) for c in r["choices"]
    ]
    out = {**replies[0], "choices": choices}
    usage: dict[str, Any] = {}
    for r in replies:
        _add(usage, r.get("usage") or {})
    if usage:
        out["usage"] = usage
    return out

"""Anthropic Messages API (``POST /v1/messages``) on top of the chat gateway.

Clients built on the Anthropic SDK speak a different wire format from the
OpenAI one the gateway caches, schedules and routes. Rather than a second
pipeline, the gateway translates a Messages request into the equivalent chat
completion, runs it through the normal path (response cache, semantic cache,
coalescing, tenants, scheduler, router, cascade) and translates the answer
back. Both APIs therefore share one cache: a prompt answered for an OpenAI
client is a hit for an Anthropic client asking the same thing.

Three translations live here:

* ``messages_to_chat``: request body (system, text/image/document blocks, tool use and
  tool results, thinking, tools, tool_choice, output format, stop_sequences,
  sampling knobs),
* ``chat_to_message``: complete response (thinking, text and tool_use blocks,
  stop_reason, usage),
* ``MessageStream``: OpenAI ``chat.completion.chunk`` objects to the
  Messages SSE event sequence (message_start, content_block_*, message_delta,
  message_stop).

Known gaps: ``top_k`` has no OpenAI equivalent and is dropped, and a stop
caused by one of ``stop_sequences`` is reported as ``end_turn`` because the
chat API does not say which sequence fired. ``thinking`` decides what the
client is shown. It also decides how much the model reasons, together with
``output_config.effort``, once the gateway knows which words the model servers
understand (``reasoning_control``, see :mod:`.reasoning`).
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from .documents import document_parts, pdf_parts, text_part, text_parts
from .media import split_tool_output
from .reasoning import ReasoningReader, history_for_upstream, reasoning_controls, reasoning_of

ANTHROPIC_VERSION = "2023-06-01"

# Starts the signature of every thinking block made here. With
# ``display: omitted`` the block's text is empty and the reasoning follows
# this prefix in base64, so a tool loop still gets it back.
SIGNATURE_PREFIX = "posteriorcache.1."

STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}

THINKING_TYPES = ("enabled", "adaptive", "between_tools", "disabled")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MIN_THINKING_BUDGET = 1024

# Messages schemas have no name. A fixed one keeps equal schemas equal in the
# cache key.
SCHEMA_NAME = "output"

ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    529: "overloaded_error",
}


class BadMessagesRequest(ValueError):
    """The body is not a valid Messages request (answered with 400)."""


def _text_of(blocks: Any, where: str) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        raise BadMessagesRequest(f"{where} must be a string or a list of text blocks")
    parts = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "text":
            raise BadMessagesRequest(f"{where} may only hold text blocks")
        parts.append(block.get("text", ""))
    return "\n".join(parts)


def _image_part(block: dict) -> dict:
    source = block.get("source") or {}
    if source.get("type") == "base64":
        url = f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"
    elif source.get("type") == "url":
        url = source.get("url", "")
    else:
        raise BadMessagesRequest("image source must be base64 or url")
    return {"type": "image_url", "image_url": {"url": url}}


def _optional_text(block: dict, name: str) -> str | None:
    value = block.get(name)
    if value is not None and not isinstance(value, str):
        raise BadMessagesRequest(f"{block.get('type')} {name} must be a string")
    return value


def _document_parts(block: dict) -> list[dict]:
    """A document block. ``citations`` is left out: chat models cannot point
    back into a document."""
    title, context = _optional_text(block, "title"), _optional_text(block, "context")
    source = block.get("source")
    source = source if isinstance(source, dict) else {}
    kind, data = source.get("type"), source.get("data")
    if kind in ("base64", "text") and (not isinstance(data, str) or not data):
        raise BadMessagesRequest("document source.data must be a non-empty string")
    if kind == "base64":
        if source.get("media_type", "application/pdf") != "application/pdf":
            raise BadMessagesRequest("a base64 document must be application/pdf")
        return pdf_parts(data, title, context)
    if kind == "text":
        return document_parts([text_part(data)], title, context)
    if kind == "content":
        content = source.get("content")
        if isinstance(content, str):
            return document_parts([text_part(content)], title, context)
        parts = _parts(content, "document source.content", ("text", "image"))
        return document_parts(parts, title, context)
    if kind in ("url", "file"):  # the chat API has no way to say it
        raise BadMessagesRequest(f"document source {kind!r} is not supported here; send the PDF as base64")
    raise BadMessagesRequest("document source must be base64, text or content")


def _search_result_parts(block: dict) -> list[dict]:
    fields = {name: _optional_text(block, name) for name in ("source", "title")}
    return text_parts("search_result", fields,
                      _parts(block.get("content"), "search_result content", ("text",)))


BLOCKS = {
    "text": lambda block: [text_part(block.get("text", ""))],
    "image": lambda block: [_image_part(block)],
    "document": _document_parts,
    "search_result": _search_result_parts,
}


def _parts(blocks: Any, where: str, allowed: tuple[str, ...] = tuple(BLOCKS)) -> list[dict]:
    """Content blocks as chat content parts."""
    if not isinstance(blocks, list):
        raise BadMessagesRequest(f"{where} must be a list of blocks")
    parts: list[dict] = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind not in allowed:
            raise BadMessagesRequest(f"{where} may only hold {', '.join(allowed)} blocks")
        parts += BLOCKS[kind](block)
    return parts


def _user_messages(content: Any) -> list[dict]:
    """A user turn becomes tool messages (one per tool_result) followed by
    the images and files the tools returned and the user's own content, in
    the order the chat API expects."""
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    tools: list[dict] = []
    shown: list[dict] = []
    parts: list[dict] = []
    for block in content:
        kind = block.get("type")
        if kind == "tool_result":
            result = block.get("content", "")
            if not isinstance(result, str):
                result = _parts(result, "tool_result content")
                result, media = split_tool_output(block.get("tool_use_id"), result)
                shown += media
            if block.get("is_error"):
                result = f"[tool error] {result}"
            tools.append({"role": "tool", "tool_call_id": block.get("tool_use_id"), "content": result})
        elif kind in BLOCKS:
            parts += BLOCKS[kind](block)
        else:
            raise BadMessagesRequest(f"unsupported user content block {kind!r}")
    out = list(tools)
    parts = shown + parts
    if parts:
        plain = all(p["type"] == "text" for p in parts)
        content_out: Any = "\n".join(p["text"] for p in parts) if plain else parts
        out.append({"role": "user", "content": content_out})
    return out


def _thinking(body: dict) -> dict | None:
    thinking = body.get("thinking")
    if thinking is None:
        return None
    if not isinstance(thinking, dict):
        raise BadMessagesRequest("thinking must be an object")
    if thinking.get("type") not in THINKING_TYPES:
        raise BadMessagesRequest(f"thinking.type must be one of {', '.join(THINKING_TYPES)}")
    return thinking


def _output_config(body: dict) -> dict:
    config = body.get("output_config")
    if config is not None and not isinstance(config, dict):
        raise BadMessagesRequest("output_config must be an object")
    return config or {}


def _response_format(body: dict) -> dict | None:
    """``output_config.format`` as the chat API's ``response_format``.

    ``output_format`` is the name it had in Anthropic's beta. The chat API
    wants a name for the schema and only enforces it with ``strict``."""
    where, fmt = "output_config.format", _output_config(body).get("format")
    if body.get("output_format") is not None:
        if fmt is not None:
            raise BadMessagesRequest("send output_config.format or output_format, not both")
        where, fmt = "output_format", body["output_format"]
    if fmt is None:
        return None
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        raise BadMessagesRequest(f"{where}.type must be json_schema")
    if not isinstance(fmt.get("schema"), dict):
        raise BadMessagesRequest(f"{where}.schema must be a JSON schema object")
    if body["messages"][-1]["role"] == "assistant":
        raise BadMessagesRequest(f"{where} cannot be combined with a prefilled assistant turn")
    return {"type": "json_schema",
            "json_schema": {"name": SCHEMA_NAME, "schema": fmt["schema"], "strict": True}}


def _tool(tool: dict) -> dict:
    function = {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool.get("input_schema", {"type": "object"}),
    }
    if tool.get("strict") is not None:
        function["strict"] = tool["strict"]
    return {"type": "function", "function": function}


def _reasoning_fields(body: dict, dialect: str) -> dict:
    """``thinking`` and ``output_config.effort`` in the model servers' words.

    ``between_tools`` (no reasoning before the first answer) is ``disabled``
    here, as in vLLM: chat servers have no such mode. ``adaptive`` leaves the
    depth to the model, so it asks for nothing but reasoning itself."""
    effort = _output_config(body).get("effort")
    if effort is not None and effort not in EFFORTS:
        raise BadMessagesRequest(f"output_config.effort must be one of {', '.join(EFFORTS)}")
    thinking = _thinking(body)
    if thinking is None:
        return reasoning_controls(dialect, effort=effort)
    kind, budget = thinking["type"], None
    if kind == "enabled":
        budget = thinking.get("budget_tokens")
        if budget is not None and (type(budget) is not int or budget < MIN_THINKING_BUDGET):
            raise BadMessagesRequest(
                f"thinking.budget_tokens must be a whole number of at least {MIN_THINKING_BUDGET}"
            )
    return reasoning_controls(dialect, kind in ("enabled", "adaptive"), effort, budget)


def thinking_display(body: dict) -> str:
    """``shown``, ``omitted`` (empty blocks, reasoning in the signature) or
    ``hidden`` (no blocks). A request that does not mention ``thinking`` is
    shown what the model does by default; ``disabled`` hides it."""
    thinking = _thinking(body)
    if thinking is None:
        return "shown"
    if thinking.get("type") == "disabled":
        return "hidden"
    return "omitted" if thinking.get("display") == "omitted" else "shown"


def _signature(reasoning: str, display: str) -> str:
    hidden = reasoning if display == "omitted" else ""
    return SIGNATURE_PREFIX + base64.b64encode(hidden.encode()).decode()


def _thinking_text(block: dict) -> str:
    text = block.get("thinking") or ""
    if not isinstance(text, str):
        raise BadMessagesRequest("thinking blocks must hold a string")
    signature = block.get("signature")
    if text or not isinstance(signature, str) or not signature.startswith(SIGNATURE_PREFIX):
        return text
    try:
        return base64.b64decode(signature.removeprefix(SIGNATURE_PREFIX), validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        raise BadMessagesRequest("thinking block has a damaged signature") from None


def _assistant_message(content: Any) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[dict] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            text.append(block.get("text", ""))
        elif kind == "tool_use":
            calls.append(
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input", {}), separators=(",", ":")),
                    },
                }
            )
        elif kind == "thinking":
            reasoning.append(_thinking_text(block))
        elif kind == "redacted_thinking":
            continue  # encrypted by another service, unreadable here
        else:
            raise BadMessagesRequest(f"unsupported assistant content block {kind!r}")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if any(reasoning):
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = calls
    return message


def _tool_choice(choice: dict) -> Any:
    kind = choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool":
        return {"type": "function", "function": {"name": choice.get("name")}}
    raise BadMessagesRequest(f"unsupported tool_choice type {kind!r}")


def messages_to_chat(body: dict, reasoning_control: str = "off") -> dict:
    """Translate a Messages request body into a chat completion body.
    ``reasoning_control`` is the dialect for ``thinking`` and effort."""
    if not isinstance(body, dict):
        raise BadMessagesRequest("body must be a JSON object")
    for field in ("model", "messages", "max_tokens"):
        if field not in body:
            raise BadMessagesRequest(f"{field}: field required")
    if not isinstance(body["messages"], list) or not body["messages"]:
        raise BadMessagesRequest("messages must be a non-empty list")

    messages: list[dict] = []
    if body.get("system"):
        messages.append({"role": "system", "content": _text_of(body["system"], "system")})
    for turn in body["messages"]:
        role = turn.get("role") if isinstance(turn, dict) else None
        if role == "user":
            messages.extend(_user_messages(turn.get("content", "")))
        elif role == "assistant":
            messages.append(_assistant_message(turn.get("content", "")))
        else:
            raise BadMessagesRequest("each message needs role 'user' or 'assistant'")

    chat: dict[str, Any] = {
        "model": body["model"],
        "messages": history_for_upstream(messages, tools=bool(body.get("tools"))),
        "max_tokens": body["max_tokens"],
    }
    for field in ("temperature", "top_p", "stream"):
        if field in body:
            chat[field] = body[field]
    if body.get("stop_sequences"):
        chat["stop"] = list(body["stop_sequences"])
    user = (body.get("metadata") or {}).get("user_id")
    if user:
        chat["user"] = user
    if body.get("tools"):
        chat["tools"] = [_tool(tool) for tool in body["tools"]]
    if body.get("tool_choice"):
        chat["tool_choice"] = _tool_choice(body["tool_choice"])
    response_format = _response_format(body)
    if response_format is not None:
        chat["response_format"] = response_format
    chat.update(_reasoning_fields(body, reasoning_control))
    return chat


def message_id(chat_id: str | None) -> str:
    chat_id = chat_id or "gateway"
    return chat_id if chat_id.startswith("msg_") else "msg_" + chat_id.removeprefix("chatcmpl-")


def _usage(usage: dict | None) -> dict[str, int]:
    usage = usage or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return {
        "input_tokens": int(usage.get("prompt_tokens", 0)) - int(cached),
        "output_tokens": int(usage.get("completion_tokens", 0)),
        "cache_read_input_tokens": int(cached),
        "cache_creation_input_tokens": 0,
    }


def _stop_reason(finish_reason: str | None, refused: bool) -> str:
    """A refusal in the chat API ends with an ordinary ``stop``; only its
    ``refusal`` field tells it from an answer."""
    if refused and finish_reason in (None, "stop"):
        return "refusal"
    return STOP_REASONS.get(finish_reason or "stop", "end_turn")


def _arguments(raw: str | None) -> Any:
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_raw": raw}


def chat_to_message(response: dict, model: str | None = None, thinking: str = "shown") -> dict:
    """Translate a chat completion into a Messages response."""
    choice = (response.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content: list[dict] = []
    reasoning = reasoning_of(msg)
    if reasoning and thinking != "hidden":
        content.append({"type": "thinking", "thinking": reasoning if thinking == "shown" else "",
                        "signature": _signature(reasoning, thinking)})
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    if msg.get("refusal"):
        content.append({"type": "text", "text": msg["refusal"]})
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        content.append(
            {"type": "tool_use", "id": call.get("id"), "name": fn.get("name"),
             "input": _arguments(fn.get("arguments"))}
        )
    return {
        "id": message_id(response.get("id")),
        "type": "message",
        "role": "assistant",
        "model": response.get("model") or model or "",
        "content": content,
        "stop_reason": _stop_reason(choice.get("finish_reason"), bool(msg.get("refusal"))),
        "stop_sequence": None,
        "usage": _usage(response.get("usage")),
    }


def error_body(status: int, message: str, error_type: str | None = None) -> dict:
    kind = error_type or ERROR_TYPES.get(status) or ("api_error" if status >= 500 else "invalid_request_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


def chat_error_to_message(status: int, body: Any) -> dict:
    """Re-shape an OpenAI-style gateway error for an Anthropic client."""
    err = body.get("error") if isinstance(body, dict) else None
    message = (err or {}).get("message") if isinstance(err, dict) else None
    kind = "overloaded_error" if isinstance(err, dict) and err.get("type") == "overloaded" else None
    return error_body(status, message or str(body), kind)


def event(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


class MessageStream:
    """Turns OpenAI chunks into Messages stream events, one chunk at a time.

    ``feed`` returns the events a chunk produces; ``finish`` closes the open
    block and emits message_delta (stop reason, usage) and message_stop.
    message_start waits for the first chunk so it can carry its id/model."""

    def __init__(self, model: str = "", thinking: str = "shown") -> None:
        self.model = model
        self.thinking = thinking      # see thinking_display
        self.reader = ReasoningReader()
        self.reasoning: list[str] = []  # text of the open thinking block
        self.started = False
        self.block: int = -1          # index of the open content block
        self.block_kind: str | None = None
        self.tool_blocks: dict[int, int] = {}  # OpenAI tool index -> block index
        self.finish_reason: str | None = None
        self.refused = False
        self.usage: dict | None = None
        self.done = False

    def _start(self, chunk: dict) -> list[bytes]:
        self.started = True
        message = {
            "id": message_id(chunk.get("id")),
            "type": "message",
            "role": "assistant",
            "model": chunk.get("model") or self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        return [event("message_start", {"type": "message_start", "message": message}),
                event("ping", {"type": "ping"})]

    def _close(self) -> list[bytes]:
        if self.block_kind is None:
            return []
        out = []
        if self.block_kind == "thinking":
            signature = _signature("".join(self.reasoning), self.thinking)
            self.reasoning = []
            out.append(self._delta("signature_delta", signature=signature))
        self.block_kind = None
        out.append(event("content_block_stop", {"type": "content_block_stop", "index": self.block}))
        return out

    def _delta(self, kind: str, **fields: str) -> bytes:
        return event("content_block_delta", {"type": "content_block_delta", "index": self.block,
                                             "delta": {"type": kind, **fields}})

    def _open(self, kind: str, block: dict) -> list[bytes]:
        out = self._close()
        self.block += 1
        self.block_kind = kind
        out.append(event("content_block_start",
                         {"type": "content_block_start", "index": self.block, "content_block": block}))
        return out

    def feed(self, chunk: dict) -> list[bytes]:
        out = [] if self.started else self._start(chunk)
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = self.reader.read(delta)
            if reasoning and self.thinking != "hidden":
                if self.block_kind != "thinking":
                    out += self._open("thinking", {"type": "thinking", "thinking": "", "signature": ""})
                self.reasoning.append(reasoning)
                if self.thinking == "shown":
                    out.append(self._delta("thinking_delta", thinking=reasoning))
            # a refusal is a block of its own, as in chat_to_message
            for kind, text in (("text", delta.get("content")), ("refusal", delta.get("refusal"))):
                if text:
                    if self.block_kind != kind:
                        out += self._open(kind, {"type": "text", "text": ""})
                    out.append(self._delta("text_delta", text=text))
            self.refused = self.refused or bool(delta.get("refusal"))
            for call in delta.get("tool_calls") or []:
                idx = call.get("index", 0)
                fn = call.get("function") or {}
                if idx not in self.tool_blocks:
                    out += self._open("tool_use", {"type": "tool_use", "id": call.get("id"),
                                                   "name": fn.get("name"), "input": {}})
                    self.tool_blocks[idx] = self.block
                if fn.get("arguments"):
                    out.append(event("content_block_delta", {
                        "type": "content_block_delta", "index": self.tool_blocks[idx],
                        "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}}))
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
        return out

    def finish(self) -> list[bytes]:
        if self.done:
            return []
        self.done = True
        out = [] if self.started else self._start({})
        out += self._close()
        reason = _stop_reason(self.finish_reason, self.refused)
        out.append(event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": reason, "stop_sequence": None},
            "usage": _usage(self.usage),
        }))
        out.append(event("message_stop", {"type": "message_stop"}))
        return out

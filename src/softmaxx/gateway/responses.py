"""OpenAI Responses API (``POST /v1/responses``) on top of the chat gateway.

Like :mod:`.anthropic`, this is a translation, not a second pipeline: a
Responses request becomes the equivalent chat completion, runs through the
normal path (caches, tenants, scheduler, router, cascade) and the answer is
translated back, so all three APIs share one cache. Text-only messages
collapse to plain strings because that is how chat clients send them, and the
cache key is computed on the translated body.

* ``responses_to_chat``: request body to chat body plus the conversation,
* ``chat_to_response``: complete answer to a ``response`` object,
* ``ResponseStream``: chat chunks to the ``response.*`` event sequence,
* ``ResponseStore``: finished responses kept for ``previous_response_id``.

Only what a chat backend can do is accepted. Hosted tools (web search, file
search, ...), background mode, ``conversation`` and prompt templates are
refused with a 400 instead of being silently dropped.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .documents import BadDocument, file_parts
from .media import split_tool_output
from .reasoning import ReasoningReader, history_for_upstream, reasoning_controls, reasoning_of
from .snapshot_file import Snapshot, write_snapshot

INCOMPLETE_REASONS = {"length": "max_output_tokens", "content_filter": "content_filter"}

# Same name and meaning in both APIs.
SHARED_FIELDS = (
    "model", "temperature", "top_p", "parallel_tool_calls", "user", "stream",
    "service_tier", "safety_identifier", "prompt_cache_key",
)
RESPONSE_SNAPSHOT_VERSION = 1
# Kinds of streamed content part, and the field that holds each one's text.
PART_FIELDS = {"output_text": "text", "refusal": "refusal", "reasoning_text": "text"}
UNSUPPORTED_FIELDS = ("background", "conversation", "prompt")


class BadResponsesRequest(ValueError):
    """The body cannot be served (answered with 400)."""

    def __init__(self, message: str, param: str | None = None, code: str = "invalid_request"):
        super().__init__(message)
        self.param = param
        self.code = code


def error_body(message: str, param: str | None = None, code: str | None = None) -> dict:
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}}


def _file(part: dict) -> list[dict]:
    data, name = part.get("file_data"), part.get("filename")
    if not isinstance(data, str) or not data:
        raise BadResponsesRequest(
            "input_file needs file_data; file_url and file_id are not supported by this gateway", "input")
    if name is not None and not isinstance(name, str):
        raise BadResponsesRequest("input_file filename must be a string", "input")
    try:
        return file_parts(data, name)
    except BadDocument as e:
        raise BadResponsesRequest(f"input_file file_data {e}", "input") from None


def _content(content: Any) -> Any:
    """Message content as the chat API takes it: a string when all text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadResponsesRequest("message content must be a string or a list of parts", "input")
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": part.get("text", "")})
        elif kind == "refusal":
            parts.append({"type": "text", "text": part.get("refusal", "")})
        elif kind == "input_image" and part.get("image_url"):
            image = {"url": part["image_url"]}
            if part.get("detail"):
                image["detail"] = part["detail"]
            parts.append({"type": "image_url", "image_url": image})
        elif kind == "input_audio" and isinstance(part.get("input_audio"), dict):
            parts.append({"type": "input_audio", "input_audio": part["input_audio"]})
        elif kind == "input_file":
            parts += _file(part)
        else:
            raise BadResponsesRequest(f"unsupported content part {kind!r}", "input")
    if all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def _reasoning_text(item: dict) -> str:
    """The text of a reasoning item. One from OpenAI holds a summary or
    encrypted content instead, which mean nothing to another model."""
    parts = item.get("content") or []
    if not isinstance(parts, list):
        raise BadResponsesRequest("reasoning content must be a list of parts", "input")
    texts = [p.get("text") for p in parts if isinstance(p, dict) and p.get("type") == "reasoning_text"]
    return "".join(t for t in texts if isinstance(t, str))


def items_to_messages(items: Any) -> list[dict]:
    """Input (or output) items as chat messages. Function calls and reasoning
    join the assistant turn they belong to, as one message with
    ``tool_calls`` and ``reasoning_content``."""
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    if not isinstance(items, list):
        raise BadResponsesRequest("input must be a string or a list of items", "input")
    messages: list[dict] = []
    reasoning = ""  # of the assistant turn that comes next
    shown: list[dict] = []  # images and files from tools, held until all their outputs are in

    def reasoned(message: dict) -> None:
        nonlocal reasoning
        if reasoning:
            message["reasoning_content"] = message.get("reasoning_content", "") + reasoning
            reasoning = ""

    for item in items:
        if not isinstance(item, dict):
            raise BadResponsesRequest("input items must be objects", "input")
        kind = item.get("type") or "message"
        after_media = bool(shown) and kind != "function_call_output"
        if after_media:
            messages.append({"role": "user", "content": shown})
            shown = []
        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise BadResponsesRequest(f"unsupported role {role!r}", "input")
            # open-weight chat templates know "system", few know "developer"
            content = _content(item.get("content"))
            if role == "user" and after_media:
                # one user turn: many chat templates refuse two in a row
                own = [{"type": "text", "text": content}] if isinstance(content, str) else content
                messages[-1]["content"] += own
            else:
                messages.append({"role": "system" if role == "developer" else role,
                                 "content": content})
            if role == "assistant":
                reasoned(messages[-1])
            reasoning = ""  # a turn cut off while reasoning has no answer to join
        elif kind == "function_call":
            if not item.get("call_id") or not item.get("name"):
                raise BadResponsesRequest("function_call needs call_id and name", "input")
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": None})
            reasoned(messages[-1])
            messages[-1].setdefault("tool_calls", []).append({
                "id": item["call_id"], "type": "function",
                "function": {"name": item["name"], "arguments": item.get("arguments") or "{}"},
            })
        elif kind == "function_call_output":
            if not item.get("call_id"):
                raise BadResponsesRequest("function_call_output needs call_id", "input")
            output = _content(item.get("output", ""))
            if not isinstance(output, str):  # tool messages hold only text
                output, media = split_tool_output(item["call_id"], output)
                shown += media
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": output})
        elif kind == "reasoning":
            reasoning += _reasoning_text(item)
        else:
            raise BadResponsesRequest(f"unsupported input item {kind!r}", "input")
    if shown:
        messages.append({"role": "user", "content": shown})
    return messages


def resolve_references(items: Any, find: Callable[[str], dict | None]) -> Any:
    """``items`` with each ``item_reference`` replaced by the output item of an
    earlier response that it names, as ``find`` returns it. The Vercel AI SDK
    sends its earlier tool calls and answers this way."""
    if not isinstance(items, list):
        return items
    resolved = []
    for item in items:
        if isinstance(item, dict) and item.get("type") == "item_reference":
            item_id = item.get("id")
            item = find(item_id) if isinstance(item_id, str) else None
            if item is None:
                raise BadResponsesRequest(
                    f"Item with id '{item_id}' not found. Items are found while the response "
                    "they came from is stored; with `store: false`, send the item itself.", "input")
        resolved.append(item)
    return resolved


def _tools(tools: Any) -> list[dict]:
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not tool.get("name"):
            kind = tool.get("type") if isinstance(tool, dict) else tool
            raise BadResponsesRequest(f"only function tools are supported, not {kind!r}", "tools")
        fn = {k: tool[k] for k in ("name", "description", "parameters", "strict")
              if tool.get(k) is not None}
        out.append({"type": "function", "function": fn})
    return out


def _tool_choice(choice: Any) -> Any:
    if choice in ("auto", "none", "required"):
        return choice
    if isinstance(choice, dict) and choice.get("type") == "function" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}
    raise BadResponsesRequest("unsupported tool_choice", "tool_choice")


def _response_format(fmt: dict) -> dict | None:
    kind = fmt.get("type", "text")
    if kind == "text":
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        schema = {k: fmt[k] for k in ("name", "description", "schema", "strict")
                  if fmt.get(k) is not None}
        return {"type": "json_schema", "json_schema": schema}
    raise BadResponsesRequest(f"unsupported text.format {kind!r}", "text.format")


def responses_to_chat(
    body: Any, history: list[dict] | None = None, reasoning_control: str = "off"
) -> tuple[dict, list[dict]]:
    """``(chat body, conversation)`` for a Responses request.

    ``history`` is the stored conversation of ``previous_response_id``. The
    returned conversation is history plus this turn's input, *without*
    ``instructions``: those apply to one response only and are not inherited.

    ``reasoning.effort`` is already in the chat API's words, so it is sent
    whatever ``reasoning_control`` says; the dialect only changes the wording."""
    if not isinstance(body, dict):
        raise BadResponsesRequest("body must be a JSON object")
    if not isinstance(body.get("model"), str):
        raise BadResponsesRequest("model is required", "model")
    for name in UNSUPPORTED_FIELDS:
        if body.get(name):
            raise BadResponsesRequest(f"{name} is not supported by this gateway", name)
    conversation = [*(history or []), *items_to_messages(body.get("input", []))]
    if not conversation:
        raise BadResponsesRequest("input is required", "input")
    messages = conversation
    if body.get("instructions"):
        if not isinstance(body["instructions"], str):
            raise BadResponsesRequest("instructions must be a string", "instructions")
        messages = [{"role": "system", "content": body["instructions"]}, *conversation]
    chat = {k: body[k] for k in SHARED_FIELDS if body.get(k) is not None}
    chat["messages"] = history_for_upstream(messages, tools=bool(body.get("tools")))
    if body.get("max_output_tokens") is not None:
        chat["max_completion_tokens"] = body["max_output_tokens"]
    if body.get("tools"):
        chat["tools"] = _tools(body["tools"])
        if body.get("tool_choice") is not None:
            chat["tool_choice"] = _tool_choice(body["tool_choice"])
    text = body.get("text") or {}
    fmt = _response_format(text.get("format") or {})
    if fmt is not None:
        chat["response_format"] = fmt
    if text.get("verbosity"):
        chat["verbosity"] = text["verbosity"]
    effort = (body.get("reasoning") or {}).get("effort")
    if effort:
        dialect = "openai" if reasoning_control == "off" else reasoning_control
        chat.update(reasoning_controls(dialect, effort=effort))
    return chat, conversation


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _usage(usage: dict | None) -> dict | None:
    if usage is None:
        return None
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    out = {
        "input_tokens": prompt,
        "input_tokens_details": {
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "cache_write_tokens": 0,
        },
        "output_tokens": completion,
        "output_tokens_details": {
            "reasoning_tokens":
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
        },
        "total_tokens": prompt + completion,
    }
    if "softmaxx" in usage:  # billed vs saved, see usage.py
        out["softmaxx"] = usage["softmaxx"]
    return out


def _text_part(text: str) -> dict:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _message_item(parts: list[dict], status: str) -> dict:
    return {"id": new_id("msg"), "type": "message", "role": "assistant", "status": status,
            "content": parts}


def _reasoning_item(parts: list[dict], status: str) -> dict:
    return {"id": new_id("rs"), "type": "reasoning", "status": status, "summary": [],
            "content": parts}


def _call_item(call: dict, status: str) -> dict:
    fn = call.get("function") or {}
    return {"id": new_id("fc"), "type": "function_call", "status": status,
            "call_id": call.get("id") or new_id("call"), "name": fn.get("name") or "",
            "arguments": fn.get("arguments") or ""}


def response_object(request: dict, response_id: str, created: float, model: str | None = None) -> dict:
    """An ``in_progress`` response echoing the request's settings. The id is
    new for every reply, cached or not: each one can start its own branch of
    a conversation."""
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(created),
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": request.get("instructions"),
        "max_output_tokens": request.get("max_output_tokens"),
        "metadata": request.get("metadata") or {},
        "model": model or request["model"],
        "output": [],
        "parallel_tool_calls": request.get("parallel_tool_calls") is not False,
        "previous_response_id": request.get("previous_response_id"),
        "reasoning": request.get("reasoning") or {"effort": None, "summary": None},
        "store": request.get("store") is not False,
        "temperature": request.get("temperature"),
        "text": request.get("text") or {"format": {"type": "text"}},
        "tool_choice": request.get("tool_choice") or "auto",
        "tools": request.get("tools") or [],
        "top_p": request.get("top_p"),
        "usage": None,
    }


def _finish(response: dict, finish_reason: str | None, usage: dict | None) -> dict:
    reason = INCOMPLETE_REASONS.get(finish_reason or "stop")
    response["status"] = "incomplete" if reason else "completed"
    response["incomplete_details"] = {"reason": reason} if reason else None
    response["usage"] = _usage(usage)
    return response


def chat_to_response(chat: dict, request: dict, response_id: str, created: float) -> dict:
    """Translate a chat completion into a finished ``response`` object."""
    choice = (chat.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    out = _finish(response_object(request, response_id, created, chat.get("model")),
                  choice.get("finish_reason"), chat.get("usage"))
    reasoning, parts = reasoning_of(message), []
    if message.get("content"):
        parts.append(_text_part(message["content"]))
    if message.get("refusal"):
        parts.append({"type": "refusal", "refusal": message["refusal"]})
    if reasoning:
        answered = parts or message.get("tool_calls")
        out["output"].append(_reasoning_item([{"type": "reasoning_text", "text": reasoning}],
                                             "completed" if answered else out["status"]))
    if parts:
        out["output"].append(_message_item(parts, out["status"]))
    out["output"] += [_call_item(c, out["status"]) for c in message.get("tool_calls") or []]
    return out


class ResponseStream:
    """Turns chat chunks into Responses stream events.

    ``feed`` returns the events of one chunk. ``finish`` closes the open items
    and ends with ``response.completed`` (or ``response.incomplete``), whose
    ``response`` is also left in ``self.response`` for the store. A stream that
    broke off ends with ``response.failed`` via ``fail``."""

    def __init__(self, request: dict, response_id: str, created: float) -> None:
        self.response = response_object(request, response_id, created)
        self.sequence = 0
        self.started = False
        self.reader = ReasoningReader()
        self.open: dict | None = None         # the open message or reasoning item
        self.calls: dict[int, dict] = {}      # chat tool index -> open function_call item
        self.finish_reason: str | None = None
        self.usage: dict | None = None

    @property
    def complete(self) -> bool:
        return self.finish_reason is not None

    def _event(self, kind: str, **data: Any) -> bytes:
        payload = {"type": kind, "sequence_number": self.sequence, **data}
        self.sequence += 1
        return f"event: {kind}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()

    def _start(self) -> list[bytes]:
        if self.started:
            return []
        self.started = True
        return [self._event("response.created", response=self.response),
                self._event("response.in_progress", response=self.response)]

    def _where(self, item: dict) -> dict:
        index = next(i for i, x in enumerate(self.response["output"]) if x is item)
        return {"item_id": item["id"], "output_index": index}

    def _add(self, item: dict) -> bytes:
        self.response["output"].append(item)
        return self._event("response.output_item.added",
                           output_index=len(self.response["output"]) - 1, item=item)

    def _done(self, item: dict, status: str) -> bytes:
        item["status"] = status
        return self._event("response.output_item.done",
                           output_index=self._where(item)["output_index"], item=item)

    def _write(self, kind: str, piece: str) -> list[bytes]:
        """Append to the open item's text, refusal or reasoning part, opening
        the item and the part when needed."""
        out = []
        make = _reasoning_item if kind == "reasoning_text" else _message_item
        field = PART_FIELDS[kind]
        if self.open is not None and (self.open["type"] == "reasoning") != (kind == "reasoning_text"):
            out += self._close_item()
        if self.open is None:
            self.open = make([], "in_progress")
            out.append(self._add(self.open))
        parts, where = self.open["content"], self._where(self.open)
        if not parts or parts[-1]["type"] != kind:
            out += self._close_part()
            parts.append(_text_part("") if kind == "output_text" else {"type": kind, field: ""})
            out.append(self._event("response.content_part.added", **where,
                                   content_index=len(parts) - 1, part=parts[-1]))
        parts[-1][field] += piece
        extra = {"logprobs": []} if kind == "output_text" else {}
        out.append(self._event(f"response.{kind}.delta", **where,
                               content_index=len(parts) - 1, delta=piece, **extra))
        return out

    def _close_part(self) -> list[bytes]:
        if self.open is None or not self.open["content"]:
            return []
        part = self.open["content"][-1]
        where = {**self._where(self.open), "content_index": len(self.open["content"]) - 1}
        kind, field = part["type"], PART_FIELDS[part["type"]]
        extra = {"logprobs": []} if kind == "output_text" else {}
        done = self._event(f"response.{kind}.done", **where, **{field: part[field]}, **extra)
        return [done, self._event("response.content_part.done", **where, part=part)]

    def _close_item(self, status: str = "completed") -> list[bytes]:
        if self.open is None:
            return []
        out = [*self._close_part(), self._done(self.open, status)]
        self.open = None
        return out

    def _tool_piece(self, piece: dict) -> list[bytes]:
        out = []
        index, fn = piece.get("index", 0), piece.get("function") or {}
        if index not in self.calls:
            out += self._close_item()
            self.calls[index] = _call_item(
                {"id": piece.get("id"), "function": {"name": fn.get("name")}}, "in_progress")
            out.append(self._add(self.calls[index]))
        if fn.get("arguments"):
            item = self.calls[index]
            item["arguments"] += fn["arguments"]
            out.append(self._event("response.function_call_arguments.delta",
                                   **self._where(item), delta=fn["arguments"]))
        return out

    def feed(self, chunk: dict) -> list[bytes]:
        if not self.started and chunk.get("model"):
            self.response["model"] = chunk["model"]
        out = self._start()
        self.usage = chunk.get("usage") or self.usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = self.reader.read(delta)
            if reasoning:
                out += self._write("reasoning_text", reasoning)
            if delta.get("content"):
                out += self._write("output_text", delta["content"])
            if delta.get("refusal"):
                out += self._write("refusal", delta["refusal"])
            for piece in delta.get("tool_calls") or []:
                out += self._tool_piece(piece)
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
        return out

    def finish(self) -> list[bytes]:
        if not self.complete:
            return self.fail("the upstream stream ended before its finish reason")
        _finish(self.response, self.finish_reason, self.usage)
        status = self.response["status"]
        out = [*self._start(), *self._close_item(status)]
        for item in self.calls.values():
            out.append(self._event("response.function_call_arguments.done", **self._where(item),
                                   name=item["name"], arguments=item["arguments"]))
            out.append(self._done(item, status))
        out.append(self._event(f"response.{status}", response=self.response))
        return out

    def fail(self, message: str) -> list[bytes]:
        out = self._start()
        self.response["status"] = "failed"
        self.response["error"] = {"code": "server_error", "message": message}
        out.append(self._event("response.failed", response=self.response))
        return out


def _line(value: dict) -> str:
    return json.dumps(value, separators=(",", ":"))


@dataclass
class StoredResponse:
    owner: str
    response: dict
    conversation: list[dict]  # chat messages up to and including this answer
    created: float


class ResponseStore:
    """Finished responses by id, for ``previous_response_id``, ``item_reference``
    and ``GET /v1/responses/{id}``.

    In memory, LRU-bounded and expiring after ``ttl_s`` (OpenAI's default is
    30 days). A response belongs to the tenant that made it; to anyone else it
    does not exist. Turns of one conversation share their message objects, so
    a long chain does not copy its history at every turn; :meth:`save` keeps
    that sharing on disk and :meth:`load` rebuilds it."""

    def __init__(self, max_entries: int = 10_000, ttl_s: float = 30 * 86_400.0,
                 clock: Callable[[], float] = time.time) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.clock = clock
        self._entries: OrderedDict[str, StoredResponse] = OrderedDict()
        self._made_by: dict[str, str] = {}  # output item id -> id of its response
        self._snapshot_path: str | None = None
        # Deletions since a snapshot was captured, while it is being written.
        self._deleted: list[str] | None = None
        # A deletion must not fall between a snapshot's last line and its rename.
        self._disk_lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def put(self, response: dict, conversation: list[dict], owner: str = "default") -> None:
        if self.max_entries <= 0:
            return
        turn = [*conversation, *items_to_messages(response["output"])]
        self._entries[response["id"]] = StoredResponse(owner, response, turn, self.clock())
        self._made_by.update((item["id"], response["id"]) for item in response["output"])
        while len(self._entries) > self.max_entries:
            self._drop(next(iter(self._entries)))

    def _drop(self, response_id: str) -> None:
        for item in self._entries.pop(response_id).response["output"]:
            self._made_by.pop(item["id"], None)

    def get(self, response_id: str, owner: str = "default") -> StoredResponse | None:
        entry = self._entries.get(response_id)
        if entry is None or entry.owner != owner:
            return None
        if self.clock() - entry.created > self.ttl_s:
            self._drop(response_id)
            return None
        self._entries.move_to_end(response_id)
        return entry

    def item(self, item_id: str, owner: str = "default") -> dict | None:
        """An output item of a stored response, under the same rules as :meth:`get`."""
        entry = self.get(self._made_by.get(item_id, ""), owner)
        if entry is None:
            return None
        return next(item for item in entry.response["output"] if item["id"] == item_id)

    def delete(self, response_id: str, owner: str = "default") -> bool:
        if self.get(response_id, owner) is None:
            return False
        self._drop(response_id)
        self._forget_on_disk(response_id)
        return True

    # -- persistence ------------------------------------------------------
    def snapshot(self) -> Snapshot:
        """The unexpired responses as of now (least recently used first),
        ready to be written as JSON lines.

        Each message is written once, before the first response that uses it,
        and a conversation is a list of ``[start, end)`` runs of message
        numbers. Writing every history out in full would make a chain of n
        turns cost O(n^2) messages."""
        cutoff = self.clock() - self.ttl_s
        # Holding the entries also keeps their messages alive, so an id()
        # below cannot be reused by another message halfway through.
        entries = [e for e in self._entries.values() if e.created >= cutoff]
        deleted: list[str] = []
        self._deleted = deleted

        def lines() -> Iterator[str]:
            numbers: dict[int, int] = {}  # id(message) -> its position in the file
            yield _line({"version": RESPONSE_SNAPSHOT_VERSION, "kind": "responses"})
            for entry in entries:
                runs: list[list[int]] = []
                for message in entry.conversation:
                    n = numbers.get(id(message))
                    if n is None:
                        n = numbers[id(message)] = len(numbers)
                        yield _line({"msg": message})
                    if runs and runs[-1][1] == n:
                        runs[-1][1] = n + 1
                    else:
                        runs.append([n, n + 1])
                yield _line({"resp": entry.response, "owner": entry.owner,
                             "created": entry.created, "conv": runs})

        def finish(path: str) -> list[str]:
            self._snapshot_path = path
            self._deleted = None  # later ones go straight into the file
            return [_line({"deleted": response_id}) for response_id in deleted]

        return Snapshot(len(entries), lines(), finish, self._disk_lock)

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically and readable by the
        owner only. Returns the number of responses."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str]) -> int:
        """Restore what :meth:`save` wrote, minus what expired or was deleted
        since; responses already in the store win. A missing file loads
        nothing. Returns the number of responses restored."""
        self._snapshot_path = os.fspath(path)
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        cutoff = self.clock() - self.ttl_s
        messages: list[dict] = []
        loaded: OrderedDict[str, StoredResponse] = OrderedDict()
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != RESPONSE_SNAPSHOT_VERSION or header.get("kind") != "responses":
                raise ValueError(f"not a response store snapshot (version {header.get('version')!r})")
            for raw in f:
                line = json.loads(raw)
                if "msg" in line:
                    messages.append(line["msg"])
                elif "deleted" in line:
                    loaded.pop(line["deleted"], None)
                elif line["created"] >= cutoff:
                    turn = [m for start, end in line["conv"] for m in messages[start:end]]
                    loaded[line["resp"]["id"]] = StoredResponse(
                        line["owner"], line["resp"], turn, line["created"])
        live = self._entries
        for response_id in live:
            loaded.pop(response_id, None)
        restored = list(loaded)
        loaded.update(live)  # live entries are the most recent
        while len(loaded) > max(self.max_entries, 0):
            loaded.popitem(last=False)
        self._entries = loaded
        self._made_by = {item["id"]: response_id for response_id, entry in loaded.items()
                         for item in entry.response["output"]}
        return sum(response_id in loaded for response_id in restored)

    def _forget_on_disk(self, response_id: str) -> None:
        """Note a deletion in the last snapshot, so that a crash before the
        next save cannot bring a deleted response back, and for a snapshot
        being written right now, which may already include the response."""
        with self._disk_lock:
            if self._deleted is not None:
                self._deleted.append(response_id)
            if self._snapshot_path is None:
                return
            try:
                fd = os.open(self._snapshot_path, os.O_WRONLY | os.O_APPEND)
            except FileNotFoundError:  # nothing saved yet
                return
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(_line({"deleted": response_id}) + "\n")

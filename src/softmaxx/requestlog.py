"""Read the LLM requests a team has already logged, whatever wrote the log.

One JSON object per line (or a file holding one object or one list), in any of
these shapes:

* a chat request as it was sent: ``{"model": ..., "messages": [...], ...}``;
* the request inside a record, under ``request``, ``request_body`` or ``body``:
  OpenAI batch input files, Helicone exports, most home-made logs;
* LiteLLM's standard logging payload: ``messages`` next to ``model_parameters``.

Token counts, cost, time and latency are used where the log has them. Lines
that cannot be replayed are counted by reason, never dropped in silence.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import IO, Any

from .gateway.backends import approx_tokens, prompt_tokens

# What a chat request may contain. In a record that mixes the request with the
# logger's own fields (an id, a date), only these are taken as the request:
# an id counted as part of it would make every request look new.
REQUEST_FIELDS = frozenset({
    "model", "messages", "temperature", "top_p", "max_tokens", "max_completion_tokens", "stream",
    "stream_options", "stop", "n", "seed", "presence_penalty", "frequency_penalty", "logit_bias",
    "logprobs", "top_logprobs", "response_format", "tools", "tool_choice", "parallel_tool_calls",
    "functions", "function_call", "reasoning_effort", "modalities", "audio", "prediction",
    "web_search_options", "verbosity", "service_tier", "store", "user",
    "system", "thinking", "stop_sequences", "output_config",  # Anthropic
    "top_k", "min_p", "repetition_penalty", "chat_template", "chat_template_kwargs", "ignore_eos",
    "min_tokens", "structured_outputs", "guided_json", "guided_regex", "guided_choice",  # vLLM
})
NESTED = ("request", "request_body", "body")
STARTED = ("startTime", "start_time", "request_created_at", "timestamp", "created_at", "time", "ts")
ENDED = ("endTime", "end_time", "response_created_at")
LATENCY_MS = ("latency_ms", "delay_ms", "duration_ms")
COSTS = ("response_cost", "costUSD", "cost_usd", "cost")
REDACTED = "redacted-by-litellm"

FAILED = "failed calls"
NOT_CHAT = "not chat requests"
NO_TEXT = "prompt text removed by the logger"
UNREADABLE = "not valid JSON"


@dataclass
class LoggedRequest:
    body: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    tokens_known: bool  # counted by the model server, not estimated here
    started: float | None = None  # Unix seconds
    seconds: float = 0.0  # how long the answer took, 0 if unknown
    dollars: float | None = None  # what the log says it cost
    already_cached: bool = False  # another cache answered it: nothing left to save

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class RequestLog:
    requests: list[LoggedRequest] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    left_out: Counter[str] = field(default_factory=Counter)  # unknown fields beside a request

    @property
    def timed(self) -> bool:
        return bool(self.requests) and all(r.started is not None for r in self.requests)

    def add(self, record: Any) -> None:
        parsed = _parse(record, self.left_out)
        if isinstance(parsed, str):
            self.skipped[parsed] += 1
        else:
            self.requests.append(parsed)

    def in_order(self) -> list[LoggedRequest]:
        """By time, or as they stand in the file if some have none."""
        if not self.timed:
            return self.requests
        return sorted(self.requests, key=lambda r: r.started or 0.0)


def read_log(paths: Iterable[str], stdin: IO[str] | None = None) -> RequestLog:
    """The requests in ``paths`` (``.gz`` too; ``-`` is ``stdin``)."""
    log = RequestLog()
    for path in paths:
        if path == "-" and stdin is not None:
            _read(stdin, log)
        else:
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8-sig") as f:
                _read(f, log)
    return log


def _read(lines: Iterable[str], log: RequestLog) -> None:
    lines = iter(lines)
    first = next((line for line in lines if line.strip()), "")
    if not first:
        return
    try:
        start = json.loads(first)
    except ValueError:
        # Not one object a line: perhaps one document, spread over lines.
        rest = list(lines)
        try:
            whole = json.loads(first + "".join(rest))
        except ValueError:
            log.skipped[UNREADABLE] += 1
            _read_lines(rest, log)
            return
        start, lines = whole, iter(())
    for record in start if isinstance(start, list) else [start]:
        log.add(record)
    _read_lines(lines, log)


def _read_lines(lines: Iterable[str], log: RequestLog) -> None:
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            log.skipped[UNREADABLE] += 1
            continue
        log.add(record)


def _parse(record: Any, left_out: Counter[str]) -> LoggedRequest | str:
    if not isinstance(record, dict):
        return NOT_CHAT
    if _failed(record):
        return FAILED
    body = _body(record, left_out)
    messages = body.get("messages") if body is not None else None
    if REDACTED in (messages, body and body.get("prompt")) or (
        isinstance(messages, list)
        and any(isinstance(m, dict) and m.get("content") == REDACTED for m in messages)
    ):
        return NO_TEXT
    if body is None or not isinstance(messages, list) or not messages:
        return NOT_CHAT
    if not all(isinstance(m, dict) for m in messages):
        return NOT_CHAT

    response = _as_dict(record.get("response")) or _as_dict(record.get("response_body")) or {}
    response = _as_dict(response.get("body")) or response  # OpenAI batch output
    usage = _usage(record, response)
    if usage is None:
        counts = _estimated_prompt(body), approx_tokens(text) if (text := _answer(response)) else 0
    else:
        counts = usage
    started = _first(record, STARTED, _seconds)
    if started is None:
        started = _seconds(response.get("created"))
    ended = _first(record, ENDED, _seconds)
    latency = _first(record, LATENCY_MS, _number)
    if latency is not None:
        seconds = latency / 1000
    else:
        seconds = ended - started if ended is not None and started is not None else 0.0
    return LoggedRequest(
        body, *counts, tokens_known=usage is not None, started=started, seconds=max(0.0, seconds),
        dollars=_first(record, COSTS, _number), already_cached=record.get("cache_hit") is True,
    )


def _body(record: dict, left_out: Counter[str]) -> dict[str, Any] | None:
    for name in NESTED:
        inner = _as_dict(record.get(name))
        if inner is not None:
            # A logged HTTP request has its own body.
            return inner if "messages" in inner else _as_dict(inner.get("body")) or inner
    if "messages" not in record:
        return None
    parameters = record.get("model_parameters")
    if isinstance(parameters, dict):  # LiteLLM
        return {**parameters, "model": record.get("model"), "messages": record["messages"]}
    body = {k: v for k, v in record.items() if k in REQUEST_FIELDS}
    left_out.update(record.keys() - body.keys() - _LOG_FIELDS)
    return body


_LOG_FIELDS = frozenset({
    *STARTED, *ENDED, *LATENCY_MS, *COSTS, "response", "response_body", "usage", "id", "request_id",
    "status", "response_status", "cache_hit", "prompt_tokens", "completion_tokens", "total_tokens",
    "input_tokens", "output_tokens", "metadata", "error",
})


def _failed(record: dict) -> bool:
    if record.get("error") or record.get("error_str"):
        return True
    response = record.get("response")
    codes = [record.get("status"), record.get("response_status"), record.get("status_code")]
    if isinstance(response, dict):
        codes.append(response.get("status_code"))
        if response.get("error"):
            return True
    return any(
        (isinstance(c, int) and c >= 400) or c in ("failure", "failed", "error") for c in codes
    )


def _usage(record: dict, response: dict) -> tuple[int, int] | None:
    for source in (response.get("usage"), record.get("usage"), record):
        if not isinstance(source, dict):
            continue
        if _number(source.get("prompt_tokens")) is not None:
            return int(source["prompt_tokens"]), int(source.get("completion_tokens") or 0)
        if _number(source.get("input_tokens")) is not None:
            # Anthropic counts what its prompt cache read and wrote apart.
            read = source.get("cache_read_input_tokens") or 0
            wrote = source.get("cache_creation_input_tokens") or 0
            return int(source["input_tokens"] + read + wrote), int(source.get("output_tokens") or 0)
    return None


def _estimated_prompt(body: dict) -> int:
    system = body.get("system")
    return prompt_tokens(body) + (approx_tokens(json.dumps(system)) if system else 0)


def _answer(response: dict) -> str:
    """The text of a chat completion or an Anthropic message."""
    out = []
    for choice in response.get("choices") or []:
        message = choice.get("message") or {}
        out.append(message.get("content") or "")
        out += [json.dumps(call.get("function")) for call in message.get("tool_calls") or []]
    for block in response.get("content") or []:
        if isinstance(block, dict):
            out.append(block.get("text") or json.dumps(block.get("input") or ""))
    return "".join(part for part in out if isinstance(part, str))


def _as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _first(record: dict, names: Iterable[str], read: Any) -> float | None:
    values: Iterator[float | None] = (read(record.get(name)) for name in names)
    return next((v for v in values if v is not None), None)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _seconds(value: Any) -> float | None:
    """Unix seconds from a number (seconds up to nanoseconds) or an ISO date.
    A date without a zone is read as UTC."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return _iso_seconds(value)
    number = _number(value)
    if number is None or number <= 0:
        return None
    while number > 1e11:  # milliseconds, microseconds, nanoseconds
        number /= 1000
    return number


def _iso_seconds(text: str) -> float | None:
    text = re.sub(r"(Z| UTC)$", "+00:00", text.strip())
    # Python 3.10 only reads fractions of three or six digits.
    text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text)
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()

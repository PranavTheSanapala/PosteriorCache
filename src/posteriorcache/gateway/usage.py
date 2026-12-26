"""Honest token usage on answers the gateway served without the backend.

A cached reply carries the ``usage`` block of the call that first produced
it, so a client that bills from ``usage`` (most do) would pay for tokens
nobody computed. :func:`served_usage` rewrites that block per outcome:

* the whole prompt is reported as ``prompt_tokens_details.cached_tokens``,
  the field OpenAI uses for prompt-cache reads (and which the Anthropic
  translation turns into ``cache_read_input_tokens``);
* a ``posteriorcache`` extension says where the answer came from, how many
  tokens the backend actually processed for this request (``billed_tokens``)
  and how many it avoided (``saved_tokens``), priced when a rate is known.

Token counts stay as they were, so length-based client logic is unchanged.
The cached response object is never mutated: callers get a new dict.
"""

from __future__ import annotations

from typing import Any

# Outcomes answered without a backend call for this request.
FREE_OUTCOMES = frozenset({"hit", "semantic", "coalesced"})

BILLED_HEADER = "X-PosteriorCache-Billed-Tokens"
SAVED_HEADER = "X-PosteriorCache-Saved-Tokens"


def usage_totals(usage: dict | None) -> tuple[int, int, int]:
    """(prompt, completion, total) tokens of an OpenAI usage block."""
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    total = int(usage.get("total_tokens", prompt + completion) or 0)
    return prompt, completion, total


def wants_usage(body: dict[str, Any]) -> bool:
    """Whether a streaming client asked for the final usage chunk. It has no
    ``choices``, so OpenAI only sends it to clients that expect one."""
    options = body.get("stream_options")
    return isinstance(options, dict) and bool(options.get("include_usage"))


def partial_usage(
    prompt_tokens: int, text: str, generated: int | None = None, spoken: int = 0
) -> dict[str, Any]:
    """Usage block for a stream that ended without one: the client left before
    the final chunk, or the model server does not report usage.

    So the prompt is counted from the
    request and the completion from what was relayed: ``generated`` when the
    stream reported per-token logprobs, else about four characters a token,
    plus the tokens of any sound (``spoken``).
    ``estimated`` marks the block so ledgers can tell it from a real one.
    """
    if generated is None:
        generated = max(1, len(text) // 4) if text else 0
    generated += spoken
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": generated,
        "total_tokens": prompt_tokens + generated,
        "estimated": True,
    }


def accounting(usage: dict | None, outcome: str, dollars_per_mtok: float = 0.0) -> dict[str, Any]:
    """Billed and saved tokens (and dollars) of one served request."""
    _, _, total = usage_totals(usage)
    free = outcome in FREE_OUTCOMES
    billed, saved = (0, total) if free else (total, 0)
    out: dict[str, Any] = {"source": outcome, "billed_tokens": billed, "saved_tokens": saved}
    if dollars_per_mtok > 0:
        out["billed_dollars"] = round(billed * dollars_per_mtok / 1e6, 8)
        out["saved_dollars"] = round(saved * dollars_per_mtok / 1e6, 8)
    return out


def served_usage(usage: dict | None, outcome: str, dollars_per_mtok: float = 0.0) -> dict | None:
    """A copy of ``usage`` that says what this request really cost."""
    if usage is None:
        return None
    out = dict(usage)
    if outcome in FREE_OUTCOMES:
        prompt, _, _ = usage_totals(usage)
        details = dict(usage.get("prompt_tokens_details") or {})
        details["cached_tokens"] = prompt
        out["prompt_tokens_details"] = details
    out["posteriorcache"] = accounting(usage, outcome, dollars_per_mtok)
    return out


def served_response(response: dict, outcome: str, dollars_per_mtok: float = 0.0) -> dict:
    """``response`` with :func:`served_usage` applied (shallow copy)."""
    if "usage" not in response:
        return response
    return {**response, "usage": served_usage(response["usage"], outcome, dollars_per_mtok)}


def usage_headers(usage: dict | None, outcome: str) -> dict[str, str]:
    acct = accounting(usage, outcome)
    return {BILLED_HEADER: str(acct["billed_tokens"]), SAVED_HEADER: str(acct["saved_tokens"])}

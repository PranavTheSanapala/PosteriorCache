"""Prompt-layout linter: find content that busts prefix caches.

Prefix caches (vLLM block hashes, SGLang radix trees, provider prompt caching)
only reuse KV up to the first token that differs from a previous request.
A timestamp or request ID near the start of a prompt therefore makes every
request a full miss. Recommended order, static to dynamic: system
instructions, tool schemas (deterministically serialised), reference context,
few-shot examples, append-only history, then timestamps, IDs and the current
user turn last.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .backends import ChatRequest

DYNAMIC_PATTERNS = {
    "ISO timestamp": re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?"),
    "date": re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    "clock time": re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\s?(am|pm|AM|PM)?\b"),
    "UUID": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
    "unix timestamp": re.compile(r"\b1[6-9]\d{8}\b"),
    "request/trace id": re.compile(r"\b(request|trace|session|req)[_ -]?id\s*[:=]\s*\S+", re.I),
}


@dataclass(frozen=True)
class Finding:
    rule: str
    message_index: int
    detail: str

    def as_dict(self) -> dict:
        return {"rule": self.rule, "message_index": self.message_index, "detail": self.detail}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def lint_request(body: ChatRequest) -> list[Finding]:
    """Return cache-busting findings for a chat completion request."""
    findings: list[Finding] = []
    messages = body.get("messages") or []
    last = len(messages) - 1

    for i, m in enumerate(messages):
        if i == last and m.get("role") == "user":
            continue  # dynamic content belongs in the final user turn
        text = _text(m.get("content"))
        for name, pattern in DYNAMIC_PATTERNS.items():
            match = pattern.search(text)
            if match:
                findings.append(
                    Finding(
                        "dynamic-content-early",
                        i,
                        f"{name} {match.group(0)!r} in a {m.get('role')} message; every "
                        "token after it misses the prefix cache. Move it to the last user turn.",
                    )
                )
                break

    for j, tool in enumerate(body.get("tools") or []):
        if json.dumps(tool) != json.dumps(tool, sort_keys=True):
            findings.append(
                Finding(
                    "unsorted-tool-schema",
                    -1,
                    f"tool #{j} has unsorted JSON keys; if your client builds it from an "
                    "unordered map the serialised prompt can change between calls. "
                    "Serialise tools with sorted keys.",
                )
            )

    system_positions = [i for i, m in enumerate(messages) if m.get("role") == "system"]
    if system_positions and system_positions[0] != 0:
        findings.append(
            Finding(
                "system-not-first",
                system_positions[0],
                "system instructions should be the first message so every request shares them "
                "as a prefix.",
            )
        )
    return findings

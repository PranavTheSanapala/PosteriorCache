"""Load real production traces into simulator requests.

Supported: the anonymised Qwen Bailian traces released with Wang et al.,
"KVCache Cache in the Wild" (USENIX ATC 2025),
https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon (Apache-2.0).
Each JSON line is one request::

    {"chat_id": 159, "parent_chat_id": 55, "timestamp": 61.114,
     "input_length": 521, "output_length": 132, "type": "text", "turn": 2,
     "hash_ids": [1089, 1090, ...]}   # salted hash per 16-token block

Token contents are not released, only one hash per 16-token block, and equal
hashes mean equal (prefix-chained) blocks. We therefore represent a prompt by
its block ids and wrap caches in :class:`BlockUnitCache`, which counts each
matched id as ``block_size`` tokens.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from .workload import Request

BAILIAN_URL = (
    "https://media.githubusercontent.com/media/alibaba-edu/"
    "qwen-bailian-usagetraces-anon/main/{name}"
)


def iter_bailian(path: str | Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_bailian_trace(
    path: str | Path,
    *,
    limit: int | None = None,
    time_scale: float = 1.0,
    max_input: int | None = None,
) -> list[Request]:
    """Convert a Bailian trace to requests.

    Args:
        limit: keep only the first ``limit`` records.
        time_scale: multiply timestamps (2.0 halves the request rate), to fit a
            cluster-level trace onto one simulated replica.
        max_input: drop requests with more input tokens than this.
    """
    if time_scale <= 0:
        raise ValueError("time_scale must be positive")
    roots: dict[int, int] = {}
    requests: list[Request] = []
    for rec in iter_bailian(path):
        if limit is not None and len(requests) >= limit:
            break
        chat, parent = rec["chat_id"], rec["parent_chat_id"]
        roots[chat] = roots.get(parent, parent) if parent >= 0 else chat
        n_in = int(rec["input_length"])
        if n_in < 1 or (max_input is not None and n_in > max_input):
            continue
        blocks = tuple(rec["hash_ids"])
        requests.append(
            Request(
                id=len(requests),
                arrival_time=float(rec["timestamp"]) * time_scale,
                prefix_id=blocks[0] if blocks else -1,
                prefix_len=min(16, n_in),
                suffix_len=n_in - min(16, n_in),
                output_len=max(1, int(rec["output_length"])),
                prompt_tokens=blocks,
                session_id=roots[chat],
                category=str(rec.get("type", "text")),
            )
        )
    requests.sort(key=lambda r: r.arrival_time)
    for i, r in enumerate(requests):
        r.id = i
    return requests


class BlockUnitCache:
    """Adapts a token-level cache to prompts given as block ids.

    The inner cache sees one id per block, so give it a capacity in blocks;
    every matched id counts as ``block_size`` tokens.
    """

    def __init__(self, inner, block_size: int = 16):
        self.inner = inner
        self.block_size = block_size

    def match_prefix(self, tokens) -> int:
        return self.inner.match_prefix(tokens) * self.block_size

    def lookup(self, request: Request, now: float) -> int:
        return self.inner.lookup(request, now) * self.block_size

    def insert(self, request: Request, now: float) -> None:
        self.inner.insert(request, now)

    def release(self, request: Request, now: float) -> None:
        release = getattr(self.inner, "release", None)
        if release is not None:
            release(request, now)

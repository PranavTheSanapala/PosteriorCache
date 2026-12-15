"""Repeat the cache policy sweep on multi-turn sessions, at token level.

The first sweep (docs/results/policy-sweep.md) used whole shared prefixes.
Here every turn's prompt is the session's full append-only history, so the
radix tree caches conversations, and policies differ in which branches they
keep: LRU, LFU (access counts), depth-aware Greedy-Dual, and posterior
admission keyed by session (only cache turns of sessions likely to return
within the horizon).

Usage: python benchmarks/session_policy_sweep.py > docs/results/session-policy-sweep.md
"""

from __future__ import annotations

import copy
import itertools

from posteriorcache.cache import PosteriorAdmissionCache, RadixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import session_workload


def mixed_workload(chat_rate: float, api_frac: float, seed: int = 7) -> list:
    """Multi-turn chat sessions plus one-shot API calls with long prompts.

    API calls reuse the same system prompts but never come back, so caching
    their (long) bodies only pushes chat history out of the tree.
    """
    n_chat = 300
    chat = session_workload(n_chat, chat_rate, turns_mean=6, seed=seed)
    reqs = [copy.copy(r) for r in chat]
    for r in reqs:
        r.category = "chat"
    if api_frac > 0:
        n_api = int(len(chat) * api_frac / (1 - api_frac))
        span = chat[-1].arrival_time
        api = session_workload(
            n_api, n_api / span, turns_mean=0.01, user_mean=1024, seed=seed + 1
        )
        for r in api:
            r = copy.copy(r)
            r.category = "api"
            r.session_id += n_chat
            reqs.append(r)
    reqs.sort(key=lambda r: r.arrival_time)
    for i, r in enumerate(reqs):
        r.id = i
    return reqs


def _session(r):
    return r.session_id


def policies(capacity: int) -> dict:
    return {
        "LRU": lambda: RadixCache(capacity),
        "LFU": lambda: RadixCache(capacity, eviction="lfu"),
        "Depth-GDS": lambda: RadixCache(capacity, eviction="depth"),
        "LRU+posterior": lambda: PosteriorAdmissionCache(
            RadixCache(capacity), threshold=0.3, horizon=60, key=_session
        ),
        "LRU+posterior+shared": lambda: PosteriorAdmissionCache(
            RadixCache(capacity), threshold=0.3, horizon=60, key=_session,
            keep_shared_prefix=True,
        ),
    }


def main() -> None:
    cost = CostModel()
    print("# Session cache policy sweep\n")
    print(
        "300 multi-turn chat sessions (mean 6 turns, 8.2 s think time, 8 Zipf-popular"
        " 512-token system prompts) mixed with one-shot API calls (~1K-token bodies)"
        " that never return; radix-tree KV cache. Posterior admission is keyed by"
        " session with the traffic class as its prior. Cells: cache hit % of prompt"
        " tokens / p99 TTFT (ms).\n"
    )
    names = list(policies(1))
    print("| chat sessions/s | API % of requests | cache (tokens) | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for rate, api_frac, capacity in itertools.product((0.3, 0.6), (0.0, 0.5), (8192, 32768)):
        reqs = mixed_workload(rate, api_frac)
        cells = []
        for make in policies(capacity).values():
            s = summarize(simulate(reqs, ContinuousBatcher(64), cost, make()), cost)
            cells.append(f"{s.cache_hit_rate * 100:.1f} / {s.ttft_p99_s * 1000:,.0f}")
        print(f"| {rate} | {api_frac * 100:.0f} | {capacity:,} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

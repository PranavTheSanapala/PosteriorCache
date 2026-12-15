"""Replay the first N requests of a Qwen Bailian production trace.

Usage: python benchmarks/bailian_replay.py [--trace traceA] [--requests 3000]
Downloads the trace (~56 MB for traceA) to ~/.cache/posteriorcache on first use.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from posteriorcache.cache import BlockHashCache, PosteriorAdmissionCache, RadixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher, LongestPrefixBatcher
from posteriorcache.simulator import EngineStats, simulate
from posteriorcache.traces import BAILIAN_URL, BlockUnitCache, load_bailian_trace

CACHE_DIR = Path.home() / ".cache" / "posteriorcache"


def fetch(name: str) -> Path:
    path = CACHE_DIR / name
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(BAILIAN_URL.format(name=name), path)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", default="traceA", help="traceA, traceB, coder or thinking")
    p.add_argument("--requests", type=int, default=3000)
    p.add_argument("--time-scale", type=float, default=2.0)
    p.add_argument("--cache-tokens", type=int, default=200_000)
    args = p.parse_args()

    name = {"coder": "qwen_coder_blksz_16.jsonl", "thinking": "qwen_thinking_blksz_16.jsonl"}.get(
        args.trace, f"qwen_{args.trace}_blksz_16.jsonl"
    )
    reqs = load_bailian_trace(fetch(name), limit=args.requests, time_scale=args.time_scale)
    blocks = args.cache_tokens // 16
    cost = CostModel()

    def radix():
        return BlockUnitCache(RadixCache(blocks))

    policies = {
        "continuous, no cache": lambda: (ContinuousBatcher(64), None),
        "continuous + radix": lambda: (ContinuousBatcher(64), radix()),
        "continuous + block-hash": lambda: (
            ContinuousBatcher(64),
            BlockUnitCache(BlockHashCache(blocks, block_size=1)),
        ),
        "radix + posterior admission": lambda: (
            ContinuousBatcher(64),
            # Reuse is learned per session (will this conversation continue?)
            # with request type as the category prior.
            PosteriorAdmissionCache(
                radix(), threshold=0.3, horizon=300, key=lambda r: r.session_id
            ),
        ),
        "LPM + radix": lambda: (lambda c: (LongestPrefixBatcher(c, 64, max_wait_s=30), c))(radix()),
    }
    span = reqs[-1].arrival_time - reqs[0].arrival_time
    print(
        f"{name}: {len(reqs):,} requests over {span:,.0f} s (time scale {args.time_scale}), "
        f"prefix cache {args.cache_tokens:,} tokens\n"
    )
    print("| policy | cache hit % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p99 (s) | GPU busy (s) |")
    print("|---|---|---|---|---|---|")
    for label, make in policies.items():
        scheduler, cache = make()
        stats = EngineStats()
        s = summarize(simulate(reqs, scheduler, cost, cache, stats), cost, stats)
        print(
            f"| {label} | {s.cache_hit_rate * 100:.1f} | {s.ttft_p50_s * 1000:,.0f} "
            f"| {s.ttft_p99_s * 1000:,.0f} | {s.e2e_p99_s:,.1f} | {stats.busy_s:,.0f} |"
        )


if __name__ == "__main__":
    main()

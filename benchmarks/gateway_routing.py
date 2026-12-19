"""Replica routing benchmark: one gateway in front of four model servers.

Each mock replica keeps its own LRU KV prefix cache (too small to hold every
system prompt) and serves at most ``SLOTS`` requests at once. The workload is
all-unique prompts (so the gateway's response cache never hits) that share
one of ``N_PREFIXES`` long system prompts, the RAG / agent-template shape.
Compares the gateway's replica routing policies:

* round_robin: every replica sees every prefix and thrashes its cache,
* least_loaded: same, but balances in-flight work,
* cache_aware: sends each prompt to the replica that already holds its
  prefix, falling back to least loaded when the fleet is imbalanced.

Usage: python benchmarks/gateway_routing.py   (~20 s)
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from gateway_stream import Server  # noqa: E402

from posteriorcache.gateway.app import create_app  # noqa: E402
from posteriorcache.gateway.backends import MockBackend  # noqa: E402
from posteriorcache.gateway.response_cache import ResponseCache  # noqa: E402
from posteriorcache.gateway.router import ReplicaRouter  # noqa: E402
from posteriorcache.loadgen import LoadConfig, run_load, shared_prefix_prompts, summarize  # noqa: E402

REPLICAS = 4
SLOTS = 4  # concurrent requests one replica serves
CACHE_BLOCKS = 1500  # per replica: about 5 of the 16 system prompts
N_PREFIXES = 16
N_REQUESTS = 320
CONCURRENCY = 24
TIME_SCALE = 0.25


class SlottedReplica(MockBackend):
    """A mock server that runs at most ``slots`` requests at a time."""

    def __init__(self, slots: int, **kw):
        super().__init__(**kw)
        self._sem = asyncio.Semaphore(slots)

    async def complete(self, body):
        async with self._sem:
            return await super().complete(body)

    async def stream(self, body):
        async with self._sem:
            async for chunk in super().stream(body):
                yield chunk


def run(policy: str, prompts) -> dict:
    replicas = [
        SlottedReplica(SLOTS, time_scale=TIME_SCALE, prefix_cache_blocks=CACHE_BLOCKS)
        for _ in range(REPLICAS)
    ]
    router = ReplicaRouter(replicas, policy=policy)
    app = create_app(router, cache=ResponseCache(max_entries=0))
    with Server(app) as url:
        cfg = LoadConfig(base_url=url, model="mock", max_tokens=32, concurrency=CONCURRENCY)
        results, duration = asyncio.run(run_load(cfg, prompts))
    s = summarize(results, cfg, duration)
    scale = 1 / TIME_SCALE
    reused = sum(r.prefix_tokens_reused for r in replicas)
    prefilled = sum(r.prompt_tokens_processed for r in replicas)
    return {
        "policy": policy,
        "prefill_tokens": prefilled,
        "reuse": reused / (reused + prefilled),
        "spread": "/".join(str(r.calls) for r in replicas),
        "p50_ttft": s["median_ttft_ms"] * scale,
        "p99_ttft": s["p99_ttft_ms"] * scale,
        "req_s": s["request_throughput"] / scale,
        "failed": s["failed"],
    }


def main() -> None:
    prompts = shared_prefix_prompts(
        N_REQUESTS, prefix_tokens=3000, unique_tokens=64, n_prefixes=N_PREFIXES, seed=3
    )
    rows = [run(p, prompts) for p in ("round_robin", "least_loaded", "cache_aware")]
    print(f"{N_REQUESTS} streamed requests over {N_PREFIXES} system prompts, {REPLICAS} replicas "
          f"x {SLOTS} slots, {CACHE_BLOCKS}-block prefix cache each, concurrency {CONCURRENCY} "
          "(latencies in simulated ms)\n")
    print("| routing | prefill tokens | prefix reuse | requests per replica "
          "| p50 TTFT | p99 TTFT | req/s | failed |")
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['policy']} | {r['prefill_tokens']:,} | {r['reuse']:.0%} | {r['spread']} "
              f"| {r['p50_ttft']:.0f} | {r['p99_ttft']:.0f} | {r['req_s']:.1f} | {r['failed']} |")


if __name__ == "__main__":
    main()

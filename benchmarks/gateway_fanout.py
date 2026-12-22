"""Thundering-herd benchmark: identical streamed misses arriving together.

When a prompt goes viral (a trending question, a shared agent template, a
retry storm) many clients send the same temperature-0 request before the
first answer has finished, so the response cache is still cold for all of
them. This drives the real gateway (uvicorn, mock backend paced by the cost
model) with bursts of identical ``stream: true`` requests and compares:

* no cache: every request goes upstream,
* response cache only: requests that arrive after the first stream finished
  hit, the rest of the burst still goes upstream,
* response cache + stream fan-out: the burst shares one upstream stream.

Usage: python benchmarks/gateway_fanout.py   (~15 s)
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
from posteriorcache.gateway.scheduler import DeadlineScheduler  # noqa: E402
from posteriorcache.loadgen import LoadConfig, run_load, shared_prefix_prompts, summarize  # noqa: E402

N_PROMPTS = 12
BURST = 16  # identical requests per prompt, sent back to back
CONCURRENCY = 32
SLOTS = 8
TIME_SCALE = 0.25


def workload():
    pool = shared_prefix_prompts(N_PROMPTS, prefix_tokens=512, unique_tokens=64, n_prefixes=4, seed=1)
    return [p for p in pool for _ in range(BURST)]


def run(name: str, cache: ResponseCache, coalesce: bool, prompts) -> dict:
    backend = MockBackend(time_scale=TIME_SCALE)
    app = create_app(backend, cache=cache, scheduler=DeadlineScheduler(SLOTS),
                     coalesce_streams=coalesce)
    with Server(app) as url:
        cfg = LoadConfig(base_url=url, model="mock", max_tokens=64, concurrency=CONCURRENCY,
                         extra_body={"temperature": 0})
        results, duration = asyncio.run(run_load(cfg, prompts))
    s = summarize(results, cfg, duration)
    scale = 1 / TIME_SCALE
    outcomes = app.state.metrics.by_outcome
    return {
        "policy": name,
        "backend_calls": backend.calls,
        "coalesced": outcomes["coalesced"],
        "hits": outcomes["hit"],
        "p50_ttft": s["median_ttft_ms"] * scale,
        "p99_ttft": s["p99_ttft_ms"] * scale,
        "mean_e2e": s["mean_e2el_ms"] * scale,
        "req_s": s["request_throughput"] / scale,
        "failed": s["failed"],
    }


def main() -> None:
    prompts = workload()
    rows = [
        run("no cache", ResponseCache(max_entries=0), False, prompts),
        run("response cache", ResponseCache(max_entries=1000), False, prompts),
        run("response cache + stream fan-out", ResponseCache(max_entries=1000), True, prompts),
    ]
    print(f"{len(prompts)} streamed requests: {N_PROMPTS} prompts x bursts of {BURST}, "
          f"concurrency {CONCURRENCY}, {SLOTS} upstream slots (latencies in simulated ms)\n")
    print("| policy | backend calls | hits | coalesced | p50 TTFT | p99 TTFT | mean E2E | req/s | failed |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['policy']} | {r['backend_calls']} | {r['hits']} | {r['coalesced']} "
              f"| {r['p50_ttft']:.0f} | {r['p99_ttft']:.0f} | {r['mean_e2e']:.0f} "
              f"| {r['req_s']:.1f} | {r['failed']} |")


if __name__ == "__main__":
    main()

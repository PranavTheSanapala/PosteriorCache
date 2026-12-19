"""End-to-end streaming benchmark: posteriorcache-loadgen against a live gateway.

Starts the real gateway (uvicorn, mock backend paced by the cost model) on a
local port and drives it with ``posteriorcache-loadgen``'s streaming client,
the same code used against vLLM. Traffic is a skewed FAQ-style mix: prompts
are drawn Zipf(1.1) from a pool of distinct shared-prefix questions, sent at
temperature 0 with ``stream: true``. Compares a gateway with no cache against
the response cache, with and without posterior admission.

Usage: python benchmarks/gateway_stream.py
"""

from __future__ import annotations

import asyncio
import random
import socket
import threading
import time

import uvicorn

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.scheduler import DeadlineScheduler
from posteriorcache.loadgen import LoadConfig, run_load, shared_prefix_prompts, summarize

N_REQUESTS = 240
POOL = 80
ZIPF_S = 1.1
TIME_SCALE = 0.25  # mock latency shrink; large enough that HTTP overhead stays small
CONCURRENCY = 16
SLOTS = 8  # upstream concurrency, like one GPU server's batch


def workload(seed: int = 0):
    pool = shared_prefix_prompts(POOL, prefix_tokens=512, unique_tokens=64, n_prefixes=4, seed=seed)
    weights = [1 / (i + 1) ** ZIPF_S for i in range(POOL)]
    rng = random.Random(seed)
    return rng.choices(pool, weights=weights, k=N_REQUESTS)


class Server:
    def __init__(self, app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join()


def run(name: str, cache: ResponseCache, prompts) -> dict:
    backend = MockBackend(time_scale=TIME_SCALE)
    app = create_app(backend, cache=cache, scheduler=DeadlineScheduler(SLOTS))
    with Server(app) as url:
        cfg = LoadConfig(base_url=url, model="mock", max_tokens=64, concurrency=CONCURRENCY,
                         extra_body={"temperature": 0})
        results, duration = asyncio.run(run_load(cfg, prompts))
    s = summarize(results, cfg, duration)
    # Report latency in simulated (unscaled) milliseconds.
    scale = 1 / TIME_SCALE
    return {
        "policy": name,
        "backend_calls": backend.calls,
        "hit_rate": cache.stats()["hit_rate"],
        "p50_ttft": s["median_ttft_ms"] * scale,
        "p99_ttft": s["p99_ttft_ms"] * scale,
        "mean_e2e": s["mean_e2el_ms"] * scale,
        "req_s": s["request_throughput"] / scale,
        "failed": s["failed"],
    }


def main() -> None:
    prompts = workload()
    rows = [
        run("no cache", ResponseCache(max_entries=0), prompts),
        run("LRU response cache", ResponseCache(max_entries=1000), prompts),
        run("posterior admission (p>=0.3)", ResponseCache(max_entries=1000, admission_threshold=0.3), prompts),
    ]
    print(f"{N_REQUESTS} streamed requests, Zipf({ZIPF_S}) over {POOL} prompts, "
          f"concurrency {CONCURRENCY}, {SLOTS} upstream slots (latencies in simulated ms)\n")
    print("| policy | backend calls | hit rate | p50 TTFT | p99 TTFT | mean E2E | req/s | failed |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['policy']} | {r['backend_calls']} | {r['hit_rate']:.0%} | {r['p50_ttft']:.0f} "
              f"| {r['p99_ttft']:.0f} | {r['mean_e2e']:.0f} | {r['req_s']:.1f} | {r['failed']} |")


if __name__ == "__main__":
    main()

"""In-process load test of the gateway against the mock backend.

Replays chat traffic where 60% of requests are popular repeated questions
(Zipf over 50 FAQs) and 40% are one-off batch prompts, with Poisson arrivals,
and compares a plain LRU response cache with posterior admission.

Usage: python benchmarks/gateway_load.py
"""

from __future__ import annotations

import asyncio
import random
import statistics
import time

import httpx

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache

N_REQUESTS = 3000
RATE = 400.0  # requests per second (wall clock)
TIME_SCALE = 0.05  # mock latency scale: keeps the run to a few seconds


def workload(seed: int = 0):
    rng = random.Random(seed)
    weights = [1 / k**1.1 for k in range(1, 51)]
    t = 0.0
    for i in range(N_REQUESTS):
        t += rng.expovariate(RATE)
        if rng.random() < 0.6:
            q = rng.choices(range(50), weights=weights)[0]
            yield t, f"FAQ {q}: how do I reset my password? " * 20, "chat"
        else:
            yield t, f"Summarise document #{i}. " * 20, "batch"


async def run(cache: ResponseCache) -> dict:
    backend = MockBackend(time_scale=TIME_SCALE)
    app = create_app(backend, cache)
    latencies: list[float] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:

        async def one(delay: float, text: str, cat: str) -> None:
            await asyncio.sleep(delay)
            start = time.perf_counter()
            await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": text}],
                      "temperature": 0, "max_tokens": 64},
                headers={"X-PosteriorCache-Category": cat},
            )
            latencies.append(time.perf_counter() - start)

        await asyncio.gather(*(one(t, text, cat) for t, text, cat in workload()))
    latencies.sort()
    return {
        "backend_calls": backend.calls,
        "hit_rate": cache.stats()["hit_rate"],
        "mean_ms": statistics.fmean(latencies) * 1000,
        "p50_ms": statistics.median(latencies) * 1000,
        "p99_ms": latencies[int(0.99 * len(latencies))] * 1000,
    }


def main() -> None:
    policies = {
        "no cache": ResponseCache(max_entries=0),
        "LRU (20 entries)": ResponseCache(max_entries=20),
        "LRU + posterior (20 entries)": ResponseCache(
            max_entries=20, admission_threshold=0.3, horizon=2.0
        ),
    }
    print("| policy | backend calls | hit rate | mean latency | p50 latency | p99 latency |")
    print("|---|---|---|---|---|---|")
    for name, cache in policies.items():
        r = asyncio.run(run(cache))
        print(
            f"| {name} | {r['backend_calls']:,} | {r['hit_rate'] * 100:.1f}% "
            f"| {r['mean_ms']:.1f} ms | {r['p50_ms']:.1f} ms | {r['p99_ms']:.1f} ms |"
        )


if __name__ == "__main__":
    main()

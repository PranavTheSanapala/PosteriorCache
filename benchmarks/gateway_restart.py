"""Gateway warm-restart test: what a deploy costs with and without a snapshot.

A gateway (mock backend paced by the cost model, at most 4 requests on the
GPU at once) serves a Zipf-skewed stream
of deterministic prompts until its cache is warm, then restarts, as on every
deploy. After the restart it serves the next window of the same stream either
at a fixed Poisson rate, cold (empty cache, the default) or warm (restored from the snapshot written at
shutdown). We report the post-restart hit rate, backend calls, GPU-seconds and
latency, plus how long the snapshot takes to write and load at 10,000 entries.

Usage: python benchmarks/gateway_restart.py
"""

from __future__ import annotations

import asyncio
import random
import statistics
import tempfile
import time
from pathlib import Path

import httpx

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.snapshot import CacheSnapshotter

PROMPTS, ZIPF_S = 2_000, 1.1
WARMUP, WINDOW = 4_000, 2_000  # requests before / after the restart
CONCURRENCY, SLOTS, TIME_SCALE = 64, 4, 0.05
RATE = 500.0  # req/s offered after the restart (open loop)
PROMPT_CHARS, MAX_TOKENS = 800, 64


class SlottedBackend(MockBackend):
    """MockBackend that serves at most ``SLOTS`` requests at once, FIFO."""

    def __init__(self, **kw):
        super().__init__(time_scale=TIME_SCALE, **kw)
        self.slots = asyncio.Semaphore(SLOTS)

    async def complete(self, body):
        async with self.slots:
            return await super().complete(body)


def stream(n: int, rng: random.Random) -> list[int]:
    weights = [1 / (i + 1) ** ZIPF_S for i in range(PROMPTS)]
    return rng.choices(range(PROMPTS), weights=weights, k=n)


def body(i: int) -> dict:
    text = f"[faq {i}] " + "context " * (PROMPT_CHARS // 8)
    return {
        "model": "m",
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": text}],
    }


async def serve(app, prompts: list[int], rate: float | None = None) -> tuple[list[float], dict[str, int]]:
    """Send ``prompts`` in order: open loop at ``rate`` req/s (Poisson), or as
    fast as ``CONCURRENCY`` closed-loop workers allow when ``rate`` is None."""
    latencies: list[float] = []
    outcomes: dict[str, int] = {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw", timeout=None) as client:

        async def send(i: int) -> None:
            start = time.perf_counter()
            r = await client.post("/v1/chat/completions", json=body(i))
            latencies.append(time.perf_counter() - start)
            tag = r.headers["x-posteriorcache"]
            outcomes[tag] = outcomes.get(tag, 0) + 1

        if rate is None:
            queue = list(reversed(prompts))

            async def worker():
                while queue:
                    await send(queue.pop())

            await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
        else:
            rng, tasks = random.Random(1), []
            for i in prompts:
                tasks.append(asyncio.create_task(send(i)))
                await asyncio.sleep(rng.expovariate(rate))
            await asyncio.gather(*tasks)
    return latencies, outcomes


async def run(snapshot_path: Path | None, warm: list[int], window: list[int]) -> dict:
    # Before the restart: warm up a gateway, writing a snapshot on shutdown.
    cache = ResponseCache()
    snap = CacheSnapshotter(cache, snapshot_path, None) if snapshot_path else None
    await serve(create_app(SlottedBackend(), cache, snapshot=snap), warm)
    if snap is not None:
        await snap.stop()

    # The restart: a new process, a new (empty) cache.
    backend, cache = SlottedBackend(), ResponseCache()
    snap = CacheSnapshotter(cache, snapshot_path, None) if snapshot_path else None
    if snap is not None:
        await snap.start()
    start = time.perf_counter()
    latencies, outcomes = await serve(create_app(backend, cache, snapshot=snap), window, RATE)
    wall = time.perf_counter() - start
    hits = outcomes.get("hit", 0)
    q = statistics.quantiles(latencies, n=100)
    return {
        "restored": snap.restored if snap else 0,
        "hit_rate": hits / len(window),
        "backend_calls": backend.calls,
        "gpu_s": backend.calls * service_seconds(),
        "p50_ms": q[49] * 1000,
        "p99_ms": q[98] * 1000,
        "wall_s": wall,
    }


def service_seconds() -> float:
    cost = MockBackend().cost
    n = PROMPT_CHARS // 4
    return cost.prefill_time(n) + MAX_TOKENS * cost.decode_step_time(1, n)


def snapshot_timing(tmp: Path, entries: int = 10_000) -> tuple[float, float, float]:
    cache = ResponseCache(max_entries=entries)
    reply = MockBackend()._response(body(0), "x", PROMPT_CHARS // 4, MAX_TOKENS)
    for i in range(entries):
        cache.put(f"k{i}", reply)
    path = tmp / "big.jsonl"
    t0 = time.perf_counter()
    cache.save(path)
    t1 = time.perf_counter()
    ResponseCache(max_entries=entries).load(path)
    t2 = time.perf_counter()
    return (t1 - t0) * 1000, (t2 - t1) * 1000, path.stat().st_size / 1e6


def main() -> None:
    rng = random.Random(7)
    warm, window = stream(WARMUP, rng), stream(WINDOW, rng)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        rows = {
            "cold restart": asyncio.run(run(None, warm, window)),
            "warm restart (snapshot)": asyncio.run(run(tmp / "cache.jsonl", warm, window)),
        }
        save_ms, load_ms, mb = snapshot_timing(tmp)

    print(f"{PROMPTS} prompts (Zipf s={ZIPF_S}), {WARMUP} warm-up requests, "
          f"then {WINDOW} after a restart at {RATE:.0f} req/s (Poisson), {SLOTS} GPU slots\n")
    print("| restart | restored | hit rate | backend calls | GPU-s | p50 ms | p99 ms | drain s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        print(f"| {name} | {r['restored']} | {r['hit_rate']:.1%} | {r['backend_calls']} | "
              f"{r['gpu_s']:.0f} | {r['p50_ms']:.1f} | {r['p99_ms']:.1f} | {r['wall_s']:.1f} |")
    print(f"\nsnapshot of 10,000 entries: {mb:.1f} MB, save {save_ms:.0f} ms, load {load_ms:.0f} ms")


if __name__ == "__main__":
    main()

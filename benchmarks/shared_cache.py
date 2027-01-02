"""What several gateways lose by not sharing their cache, and what sharing costs.

Real ``softmaxx-gateway`` processes and a real Redis on this machine; the model is
the stand-in. A client spreads Zipf-skewed deterministic questions over the
gateways in turn, as a load balancer does, and we count the calls that reach the
model. Then one gateway answers a list of questions another one has answered, first
from Redis and again from its own memory, one at a time, to time both. Last, Redis
is killed half way through a run.

Usage: python benchmarks/shared_cache.py            (needs redis-server and pip install redis)
"""

from __future__ import annotations

import argparse
import asyncio
import random
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

PROMPTS, ZIPF_S = 2_000, 1.1
CONCURRENCY = 32


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_open(port: int) -> None:
    deadline = time.monotonic() + 30
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), 0.2).close()
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


@contextmanager
def running(gateways: int, shared: bool):
    """(urls, redis process) of a fresh fleet."""
    procs, redis, flags = [], None, []
    try:
        if shared:
            port = free_port()
            redis = subprocess.Popen(
                ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                stdout=subprocess.DEVNULL,
            )
            procs.append(redis)
            wait_open(port)
            flags = ["--shared-cache", f"redis://127.0.0.1:{port}/0"]
        ports = [free_port() for _ in range(gateways)]
        for port in ports:
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "softmaxx.gateway", "--upstream", "mock",
                 "--mock-time-scale", "0.05", "--port", str(port), *flags],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ))
        for port in ports:
            wait_open(port)
        yield [f"http://127.0.0.1:{p}" for p in ports], redis
    finally:
        for p in procs:
            p.kill()
            p.wait()


def body(i: int) -> dict:
    text = f"[faq {i}] " + "context " * 100
    return {"model": "m", "temperature": 0, "max_tokens": 64, "messages": [{"role": "user", "content": text}]}


async def send(client, url, i) -> tuple[str, float]:
    start = time.perf_counter()
    r = await client.post(f"{url}/v1/chat/completions", json=body(i))
    outcome = r.headers.get("x-softmaxx", "?") if r.status_code == 200 else "failed"
    return outcome, time.perf_counter() - start


async def run(urls: list[str], n: int, seed: int, halfway=None) -> dict:
    weights = [1 / (i + 1) ** ZIPF_S for i in range(PROMPTS)]
    asks = random.Random(seed).choices(range(PROMPTS), weights=weights, k=n)
    outcomes: dict[str, int] = {}
    todo = iter(enumerate(asks))
    async with httpx.AsyncClient(timeout=30) as client:
        async def worker():
            for k, i in todo:
                if halfway is not None and k == n // 2:
                    halfway()
                outcome, _ = await send(client, urls[k % len(urls)], i)
                outcomes[outcome] = outcomes.get(outcome, 0) + 1

        await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
        calls = 0
        for url in urls:
            calls += (await client.get(f"{url}/stats")).json()["gateway"]["backend_calls"]
    return {"calls": calls, "distinct": len(set(asks)), **outcomes}


async def hit_times(urls: list[str], n: int) -> dict[str, list[float]]:
    async with httpx.AsyncClient(timeout=30) as client:
        for i in range(n):
            await send(client, urls[0], i)
        await asyncio.sleep(0.2)
        times = {}
        for name in ("from Redis", "from memory"):
            got = [await send(client, urls[1], i) for i in range(n)]
            if any(o != "hit" for o, _ in got):
                sys.exit(f"{name}: not every answer was a hit")
            times[name] = [t for _, t in got]
    return times


def count_calls(gateways: int, shared: bool, n: int, seed: int) -> int:
    with running(gateways, shared) as (urls, _):
        out = asyncio.run(run(urls, n, seed))
    if out.get("failed"):
        sys.exit(f"{out['failed']} requests failed")
    return out["calls"]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=4_000)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()
    print("| Gateways | Cache | Model calls | Answered without the model |\n|---|---|---|---|")
    for gateways, shared in ((1, False), (2, False), (2, True), (4, False), (4, True)):
        # Calls are counted, not timed, so the seeds can run side by side.
        calls = await asyncio.gather(*(
            asyncio.to_thread(count_calls, gateways, shared, args.requests, seed) for seed in range(args.seeds)
        ))
        mean = statistics.mean(calls)
        print(f"| {gateways} | {'shared' if shared else 'own'} | {mean:,.0f} ({min(calls):,}-{max(calls):,}) "
              f"| {1 - mean / args.requests:.1%} |", flush=True)
    with running(2, True) as (urls, _):
        for name, t in (await hit_times(urls, 500)).items():
            q = statistics.quantiles(t, n=100)
            print(f"hit {name}: median {q[49] * 1e3:.2f} ms, p99 {q[98] * 1e3:.2f} ms")
    with running(4, True) as (urls, redis):
        print("Redis killed half way, 4 gateways:", await run(urls, args.requests, 0, halfway=redis.kill))


if __name__ == "__main__":
    asyncio.run(main())

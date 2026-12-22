"""Replica failover benchmark: one of four replicas dies mid-run.

Four mock replicas sit behind the gateway's ``ReplicaRouter`` (cache-aware
policy). A closed loop of clients sends unique prompts. Replica 0 goes down
for the middle half of the run and its calls fail only after a connect
timeout (``TIMEOUT_S``), the expensive way servers usually fail. Compares:

* no_failover: one try per request, no ejection (what a plain load
  balancer does),
* retry_only: a failed call is retried on another replica, but the dead
  replica keeps getting traffic, so many requests first pay the timeout,
* retry_eject: retries plus passive health checks: after ``FAIL_THRESHOLD``
  failures in a row the replica is ejected and probed again later.

Usage: python benchmarks/gateway_failover.py   (~30 s)
"""

from __future__ import annotations

import asyncio
import time

from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.router import ReplicaRouter
from posteriorcache.metrics import percentile

REPLICAS = 4
N_REQUESTS = 3000
CONCURRENCY = 16
TIME_SCALE = 0.02
TIMEOUT_S = 0.25  # wall time a call to the dead replica takes to fail
EJECT_S = 0.5
FAIL_THRESHOLD = 3


class Killable(MockBackend):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.down = False

    async def complete(self, body):
        if self.down:
            await asyncio.sleep(TIMEOUT_S)
            raise TimeoutError("connect timeout")
        return await super().complete(body)


def prompts(n: int) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": f"You are assistant {i % 8}. " * 20},
                {"role": "user", "content": f"question {i}"},
            ],
            "max_tokens": 64,
        }
        for i in range(n)
    ]


async def run(route: str, name: str, max_attempts: int, fail_threshold: int) -> dict:
    replicas = [Killable(time_scale=TIME_SCALE, prefix_cache_blocks=2000) for _ in range(REPLICAS)]
    router = ReplicaRouter(
        replicas,
        policy=route,
        max_attempts=max_attempts, fail_threshold=fail_threshold, eject_s=EJECT_S
    )
    queue = list(enumerate(prompts(N_REQUESTS)))
    latencies: list[float] = []
    errors = 0

    async def client():
        nonlocal errors
        while queue:
            i, body = queue.pop(0)
            if i == N_REQUESTS // 4:
                replicas[0].down = True
            elif i == 3 * N_REQUESTS // 4:
                replicas[0].down = False
            t0 = time.perf_counter()
            try:
                await router.complete(body)
                latencies.append(time.perf_counter() - t0)
            except TimeoutError:
                errors += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(CONCURRENCY)))
    wall = time.perf_counter() - t0
    st = router.stats()
    return {
        "route": route,
        "policy": name,
        "success_pct": 100 * len(latencies) / N_REQUESTS,
        "p50_ms": 1000 * percentile(latencies, 50),
        "p99_ms": 1000 * percentile(latencies, 99),
        "req_s": len(latencies) / wall,
        "dead_calls": st["replicas"][0]["failures"],
        "ejections": st["replicas"][0]["ejections"],
    }


def main() -> None:
    configs = [
        ("no_failover", 1, 10**9),
        ("retry_only", 2, 10**9),
        ("retry_eject", 2, FAIL_THRESHOLD),
    ]
    rows = [
        asyncio.run(run(route, name, attempts, threshold))
        for route in ("round_robin", "cache_aware")
        for name, attempts, threshold in configs
    ]
    print(
        "| routing | failover | success % | p50 ms | p99 ms | req/s "
        "| calls to dead replica | ejections |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['route']} | {r['policy']} | {r['success_pct']:.1f} | {r['p50_ms']:.0f} | {r['p99_ms']:.0f} "
            f"| {r['req_s']:.0f} | {r['dead_calls']} | {r['ejections']} |"
        )


if __name__ == "__main__":
    main()

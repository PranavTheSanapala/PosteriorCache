"""Hedged-request benchmark: tail latency with straggling replicas.

Four mock replicas sit behind the gateway's ``ReplicaRouter`` (least-loaded
policy). Each call independently straggles with probability ``P_STRAGGLE``
(a GC pause, a noisy neighbour, a replica stuck behind a long prefill) and
then takes ``SLOWDOWN`` times as long. Requests mix short and long
generations (``max_tokens`` 16 / 64 / 256). A closed loop of clients sends
them. Compares no hedging with hedging at a few quantiles and budgets, with
and without scaling the hedge delay by request size (``normalize``).

Usage: python benchmarks/gateway_hedging.py   (~45 s)
"""

from __future__ import annotations

import asyncio
import random
import time

from posteriorcache.gateway.backends import MockBackend, approx_tokens, prompt_text
from posteriorcache.gateway.hedging import HedgePolicy
from posteriorcache.gateway.router import ReplicaRouter
from posteriorcache.metrics import percentile

REPLICAS = 4
N_REQUESTS = 3000
CONCURRENCY = 24
TIME_SCALE = 0.03
P_STRAGGLE = 0.03
SLOWDOWN = 10.0
SIZES = (16, 64, 256)


class Straggler(MockBackend):
    def __init__(self, rng: random.Random, **kw):
        super().__init__(**kw)
        self.rng = rng

    async def _sleep(self, seconds: float) -> None:
        if self.rng.random() < P_STRAGGLE:
            seconds *= SLOWDOWN
        await super()._sleep(seconds)


def requests(n: int, rng: random.Random) -> list[dict]:
    return [
        {
            "messages": [{"role": "user", "content": f"question {i} " * 30}],
            "max_tokens": rng.choice(SIZES),
        }
        for i in range(n)
    ]


async def run(name: str, hedge: HedgePolicy | None) -> dict:
    rng = random.Random(7)
    replicas = [Straggler(rng, time_scale=TIME_SCALE) for _ in range(REPLICAS)]
    router = ReplicaRouter(replicas, policy="least_loaded", hedge=hedge)
    queue = requests(N_REQUESTS, random.Random(1))
    lat: list[float] = []
    slow: list[float] = []  # latency / the request's straggler-free service time
    cost = replicas[0].cost

    def ideal(body: dict) -> float:
        n = approx_tokens(prompt_text(body))
        return TIME_SCALE * (cost.prefill_time(n) + body["max_tokens"] * cost.decode_step_time(1, n))

    async def client():
        while queue:
            body = queue.pop()
            t0 = time.perf_counter()
            await router.complete(body)
            lat.append(time.perf_counter() - t0)
            slow.append(lat[-1] / ideal(body))

    t0 = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(CONCURRENCY)))
    wall = time.perf_counter() - t0
    calls = sum(r.calls for r in replicas)
    return {
        "policy": name,
        "p50_ms": 1000 * percentile(lat, 50),
        "p99_ms": 1000 * percentile(lat, 99),
        "s50": percentile(slow, 50),
        "s99": percentile(slow, 99),
        "s999": percentile(slow, 99.9),
        "extra_pct": 100 * (calls - N_REQUESTS) / N_REQUESTS,
        "wins": hedge.hedge_wins if hedge else 0,
        "req_s": N_REQUESTS / wall,
    }


def main() -> None:
    configs = [
        ("no hedging", None),
        ("p95, 5% budget, fixed delay", HedgePolicy(0.95, budget=0.05, normalize=False)),
        ("p95, 5% budget, per-token delay", HedgePolicy(0.95, budget=0.05)),
        ("p90, 10% budget, per-token delay", HedgePolicy(0.90, budget=0.10)),
        ("p99, 2% budget, per-token delay", HedgePolicy(0.99, budget=0.02)),
    ]
    rows = [asyncio.run(run(name, h)) for name, h in configs]
    print(
        "| hedging | p50 ms | p99 ms | slowdown p50 | slowdown p99 | slowdown p99.9 "
        "| extra backend calls % | hedge wins | req/s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['policy']} | {r['p50_ms']:.0f} | {r['p99_ms']:.0f} | {r['s50']:.2f}x "
            f"| {r['s99']:.2f}x | {r['s999']:.2f}x "
            f"| {r['extra_pct']:.1f} | {r['wins']} | {r['req_s']:.0f} |"
        )


if __name__ == "__main__":
    main()

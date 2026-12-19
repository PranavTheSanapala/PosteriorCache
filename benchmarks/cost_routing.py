"""Cost-aware SLO routing benchmark: a mixed fleet of fast-dear and slow-cheap replicas.

One "H100" replica (price 3 per output token, full speed) sits next to two
"spot" replicas (price 1, 2.5x slower per token). Each replica is a small
continuous-batching simulator: every decode step advances all running
requests by one token and takes longer the bigger the batch, and requests
beyond ``MAX_BATCH`` queue, so a busy replica gets slower for everyone.
Requests arrive open loop (Poisson) with ``max_tokens`` 16 / 64 / 256 and a
deadline of ``SLO_PER_TOKEN`` seconds per requested token (the client's
latency budget), passed to the router the way the gateway does it.

Policies compared:

* ``fast_only``: everything on the fast replica (what you get if you only buy H100s).
* ``least_loaded``: price-blind balancing over all three.
* ``cheapest``: ``cost_slo`` with no deadline, i.e. cheap replicas first.
* ``cost_slo(send)``: the same, fitting latency on the in-flight count when
  each call was sent (the original model, ``latency_feature="send"``).
* ``cost_slo``: cheapest replica predicted to meet each request's deadline,
  fitting latency on the mean concurrency each call actually ran under.
* ``cost_slo+protect``: also skips a replica where the new call would push
  an on-time in-flight call past its deadline (``protect_inflight``).
* ``cost_slo+delay``: also charges ``DELAY_PRICE`` per second of slowdown
  the call adds to in-flight calls (``delay_price``), plus protection.

Reports SLO attainment (finished by the deadline), cost per request relative
to ``fast_only``, and p50 / p99 latency, at three arrival rates.

Runs on a virtual-time event loop, so results are deterministic.

Usage: python benchmarks/cost_routing.py   (~15 s)
"""

from __future__ import annotations

import asyncio
import random

from posteriorcache.gateway.costroute import current_deadline
from posteriorcache.gateway.router import ReplicaRouter
from posteriorcache.metrics import percentile

TOKEN_S = 0.0004  # fast replica's decode step with an empty batch
SLOW = 2.5  # spot replicas' step is this much longer
KNEE = 16  # the step grows by one base step per KNEE requests in the batch
MAX_BATCH = 32  # requests beyond this wait for a free batch slot
PRICES = (3.0, 1.0, 1.0)
SIZES = (16, 64, 256)
SLOS = (0.003, 0.002)  # deadline, seconds per requested token (spot is ~1 ms idle)
SLO_PER_TOKEN = SLOS[0]
N_REQUESTS = 2000
RATES = (100, 200, 250)
DELAY_PRICE = 200.0  # price units per second of delay inflicted on in-flight calls
POLICIES = (
    "fast_only", "least_loaded", "cheapest", "cost_slo(send)", "cost_slo",
    "cost_slo+protect", "cost_slo+delay",
)  # requests per second; the fleet saturates near 300


class BatchingReplica:
    """A continuous-batching server: each decode step gives every running
    request one token, and a step takes longer the bigger the batch
    (``step_s * (1 + batch / KNEE)``), like a memory-bound GPU decode."""

    def __init__(self, step_s: float):
        self.step_s = step_s
        self.waiting: list[list] = []
        self.running: list[list] = []
        self.wake = asyncio.Event()
        self.loop_task: asyncio.Task | None = None

    async def _loop(self) -> None:
        while True:
            while len(self.running) < MAX_BATCH and self.waiting:
                self.running.append(self.waiting.pop(0))
            if not self.running:
                self.wake.clear()
                await self.wake.wait()
                continue
            await asyncio.sleep(self.step_s * (1 + len(self.running) / KNEE))
            for job in self.running:
                job[0] -= 1
            for job in [j for j in self.running if j[0] <= 0]:
                self.running.remove(job)
                job[1].set_result(None)

    async def complete(self, body: dict) -> dict:
        if self.loop_task is None:
            self.loop_task = asyncio.create_task(self._loop())
        n = int(body["max_tokens"])
        done = asyncio.get_running_loop().create_future()
        self.waiting.append([n, done])
        self.wake.set()
        await done
        return {"choices": [], "usage": {"completion_tokens": n}}

    async def aclose(self) -> None:
        if self.loop_task is not None:
            self.loop_task.cancel()


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """An event loop on virtual time: when nothing is ready to run it jumps
    straight to the next timer, so a simulated minute takes milliseconds and
    sub-millisecond decode steps are exact (real ``asyncio.sleep`` has a
    ~1 ms floor). Relies on the private ``_ready`` / ``_scheduled`` queues."""

    def __init__(self):
        super().__init__()
        self._now = 0.0

    def time(self) -> float:
        return self._now

    def _run_once(self) -> None:
        if not self._ready and self._scheduled:
            self._now = max(self._now, self._scheduled[0]._when)
        super()._run_once()


def fleet() -> list[BatchingReplica]:
    return [BatchingReplica(TOKEN_S * s) for s in (1.0, SLOW, SLOW)]


def make_router(policy: str) -> ReplicaRouter:
    replicas = fleet()
    clock = asyncio.get_running_loop().time
    if policy == "fast_only":
        return ReplicaRouter(replicas[:1], policy="least_loaded", prices=PRICES[:1], clock=clock)
    if policy == "least_loaded":
        return ReplicaRouter(replicas, policy="least_loaded", prices=PRICES, clock=clock)
    # "cheapest" ignores deadlines; "cost_slo*" read each request's deadline.
    return ReplicaRouter(
        replicas, policy="cost_slo", prices=PRICES, clock=clock,
        protect_inflight="+" in policy,
        delay_price=DELAY_PRICE if policy == "cost_slo+delay" else 0.0,
        latency_feature="send" if policy == "cost_slo(send)" else "lifetime",
    )


async def run(policy: str, rate: float) -> dict:
    router = make_router(policy)
    loop = asyncio.get_running_loop()
    rng = random.Random(3)
    lat: list[float] = []
    met = 0

    async def one(i: int) -> None:
        nonlocal met
        size = rng.choice(SIZES)
        body = {"messages": [{"role": "user", "content": f"q{i} " * 40}], "max_tokens": size}
        budget = SLO_PER_TOKEN * size
        t0 = loop.time()
        if policy.startswith("cost_slo"):
            current_deadline.set(t0 + budget)
        await router.complete(body)
        dt = loop.time() - t0
        lat.append(dt)
        met += dt <= budget

    tasks = []
    for i in range(N_REQUESTS):
        tasks.append(asyncio.create_task(one(i)))
        await asyncio.sleep(rng.expovariate(rate))
    await asyncio.gather(*tasks)
    await router.aclose()
    return {
        "slo": met / N_REQUESTS,
        "cost": router.cost / N_REQUESTS,
        "p50": percentile(lat, 50),
        "p99": percentile(lat, 99),
        "fast_share": router.replicas[0].requests / N_REQUESTS,
    }


async def main() -> None:
    global SLO_PER_TOKEN
    for slo in SLOS:
        SLO_PER_TOKEN = slo
        print(f"\nDeadline {slo * 1000:g} ms per requested token\n")
        print("| rate (req/s) | policy | SLO met | cost / req (vs fast_only) | fast share | p50 ms | p99 ms |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for rate in RATES:
            base = None
            for policy in POLICIES:
                r = await run(policy, rate)
                base = base or r["cost"]
                print(
                    f"| {rate} | {policy} | {r['slo']:.1%} | {r['cost'] / base:.2f} | "
                    f"{r['fast_share']:.0%} | {r['p50'] * 1000:.0f} | {r['p99'] * 1000:.0f} |"
                )


def run_virtual(coro):
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


if __name__ == "__main__":
    run_virtual(main())

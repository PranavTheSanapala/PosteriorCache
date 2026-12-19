"""Gateway overload test: FIFO pass-through vs. the deadline scheduler.

The mock backend gets a fixed number of slots and a FIFO queue, like one GPU
server. Traffic mixes interactive chat (short, tight deadline) with batch
summarisation (long, loose deadline) at 1.3x and 2x the backend's capacity.
Sampling is on, so no request can be served from cache: this isolates the
scheduling policy.

Usage: python benchmarks/gateway_overload.py
"""

from __future__ import annotations

import asyncio
import random
import time

import httpx

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.scheduler import DeadlineScheduler

SLOTS = 4
N_REQUESTS = 600
TIME_SCALE = 0.02  # shrink mock latency so the run takes a few seconds per run
LOADS = (1.3, 2.0)  # offered load / backend capacity
CLASSES = {
    # name: (share, prompt chars, max_tokens, deadline budget in simulated seconds)
    "interactive": (0.7, 400, 32, 4.0),
    "batch": (0.3, 8000, 256, 60.0),
}


class SlottedBackend(MockBackend):
    """MockBackend that serves at most ``slots`` requests at once, FIFO."""

    def __init__(self, slots: int, **kw):
        super().__init__(**kw)
        self.slots = asyncio.Semaphore(slots)

    async def complete(self, body):
        async with self.slots:
            return await super().complete(body)


def service_seconds(backend: MockBackend, chars: int, max_tokens: int) -> float:
    n = max(1, chars // 4)
    return backend.cost.prefill_time(n) + max_tokens * backend.cost.decode_step_time(1, n)


def workload(load: float, seed: int = 0):
    rng = random.Random(seed)
    probe = MockBackend()
    mean_service = sum(
        share * service_seconds(probe, chars, out) for share, chars, out, _ in CLASSES.values()
    )
    rate = load * SLOTS / (mean_service * TIME_SCALE)  # wall-clock requests/s
    names = list(CLASSES)
    t, out = 0.0, []
    for i in range(N_REQUESTS):
        t += rng.expovariate(rate)
        name = rng.choices(names, weights=[CLASSES[n][0] for n in names])[0]
        out.append((t, name, i))
    return out


async def run(policy: str, requests) -> dict:
    backend = SlottedBackend(SLOTS, time_scale=TIME_SCALE)
    scheduler = DeadlineScheduler(SLOTS) if policy == "edf+shed" else None
    app = create_app(backend, scheduler=scheduler)
    results = []

    async def send(client, at, name, i):
        _, chars, out, budget = CLASSES[name]
        await asyncio.sleep(max(0.0, at - (time.perf_counter() - t0)))
        body = {
            "model": "m",
            "temperature": 0.7,
            "max_tokens": out,
            "messages": [{"role": "user", "content": f"{i} " + "x" * chars}],
        }
        deadline_ms = budget * TIME_SCALE * 1000
        start = time.perf_counter()
        r = await client.post(
            "/v1/chat/completions",
            json=body,
            headers={"X-PosteriorCache-Deadline-Ms": f"{deadline_ms:.1f}"},
        )
        latency = time.perf_counter() - start
        results.append((name, r.status_code, latency <= budget * TIME_SCALE))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw", timeout=None) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(send(client, *req) for req in requests))
    row = {"policy": policy}
    for name in CLASSES:
        mine = [r for r in results if r[0] == name]
        row[f"{name}_slo"] = sum(1 for r in mine if r[1] == 200 and r[2]) / len(mine)
        row[f"{name}_shed"] = sum(1 for r in mine if r[1] == 429) / len(mine)
    row["goodput"] = sum(1 for r in results if r[1] == 200 and r[2]) / len(results)
    return row


def main() -> None:
    rows = []
    for load in LOADS:
        requests = workload(load)
        for p in ("fifo", "edf+shed"):
            rows.append({"load": load, **asyncio.run(run(p, requests))})
    print("| load | policy | interactive in SLO | interactive shed | batch in SLO | batch shed | goodput |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['load']}x | {r['policy']} | {r['interactive_slo']:.0%} | {r['interactive_shed']:.0%} "
            f"| {r['batch_slo']:.0%} | {r['batch_shed']:.0%} | {r['goodput']:.0%} |"
        )


if __name__ == "__main__":
    main()

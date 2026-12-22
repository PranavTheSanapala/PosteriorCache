"""Batch priority benchmark: fill idle backend capacity with offline work
without hurting interactive latency.

One continuous-batching backend runs at most ``MAX_CONCURRENCY`` calls; each
call decodes ``max_tokens`` tokens at ``TOKEN_S * (1 + ALPHA * (batch - 1))``
seconds per token, with the batch size taken when the call starts. Two
clients share it:

* interactive chat: Poisson arrivals, 32 / 64 / 128 output tokens, a
  ``SLO_S`` end-to-end deadline;
* an offline batch job (evals, bulk summarisation): 256-token requests,
  ``BATCH_CLIENT`` kept outstanding at all times, as a typical batch runner does.

Setups compared:

* ``chat only``: no batch job, the latency floor.
* ``shared FIFO``: the batch job sent like any other traffic into a
  first-come-first-served queue (what a bare vLLM endpoint does).
* ``priority``: the gateway's ``X-PosteriorCache-Priority: batch`` path,
  ``DeadlineScheduler`` with ``batch_reserve`` 0 / 2 / 4.

Reports interactive SLO attainment and p50 / p99 latency, batch jobs
finished, and backend slot utilisation over ``DURATION_S``. Runs on a
virtual-time event loop (see cost_routing.py), so results are deterministic
and the 5-minute simulation takes a few seconds.

    python benchmarks/batch_priority.py
"""

from __future__ import annotations

import asyncio
import random
import statistics

from cost_routing import VirtualTimeLoop

from posteriorcache.gateway.scheduler import DeadlineScheduler, Overloaded

MAX_CONCURRENCY = 16
TOKEN_S = 0.01
ALPHA = 0.05
SLO_S = 3.0
DURATION_S = 300.0
WARMUP_S = 20.0
BATCH_TOKENS = 256
BATCH_CLIENT = 32
CHAT_TOKENS = (32, 64, 128)
RATES = (4.0, 8.0)
SETUPS = ("chat only", "shared FIFO", "priority r=0", "priority r=2", "priority r=4")


class Backend:
    def __init__(self) -> None:
        self.running = 0
        self.busy = 0.0  # slot-seconds

    async def call(self, tokens: int) -> None:
        self.running += 1
        seconds = tokens * TOKEN_S * (1 + ALPHA * (self.running - 1))
        try:
            await asyncio.sleep(seconds)
        finally:
            self.running -= 1
            self.busy += seconds


async def run(setup: str, rate: float, seed: int = 0) -> dict:
    loop = asyncio.get_running_loop()
    rng = random.Random(seed)
    reserve = int(setup.split("r=")[1]) if "r=" in setup else 0
    sched = DeadlineScheduler(MAX_CONCURRENCY, clock=loop.time, batch_reserve=reserve)
    backend = Backend()
    fifo = setup == "shared FIFO"
    chat_latency: list[float] = []
    chat_in_slo = 0
    batch_done = 0
    base = loop.time()  # runs share one loop, so its clock keeps going
    end = base + DURATION_S

    async def chat(tokens: int) -> None:
        nonlocal chat_in_slo
        start = loop.time()
        # FIFO: no deadline, so the heap degenerates to arrival order.
        deadline = None if fifo else start + SLO_S
        try:
            async with sched.slot(deadline):
                await backend.call(tokens)
        except Overloaded:  # shed past its deadline: a miss
            if start >= base + WARMUP_S:
                chat_latency.append(float("inf"))
            return
        if start >= base + WARMUP_S:
            latency = loop.time() - start
            chat_latency.append(latency)
            chat_in_slo += latency <= SLO_S

    async def batch_worker() -> None:
        nonlocal batch_done
        priority = "interactive" if fifo else "batch"
        while loop.time() < end:
            async with sched.slot(None, priority):
                await backend.call(BATCH_TOKENS)
            if loop.time() <= end:
                batch_done += 1

    workers = [] if setup == "chat only" else [
        asyncio.create_task(batch_worker()) for _ in range(BATCH_CLIENT)
    ]
    chats = []
    t = base
    while True:
        t += rng.expovariate(rate)
        if t >= end:
            break
        await asyncio.sleep(t - loop.time())
        chats.append(asyncio.create_task(chat(rng.choice(CHAT_TOKENS))))
    await asyncio.sleep(end - loop.time())
    busy_at_end = backend.busy
    await asyncio.gather(*chats, *workers)
    lat = sorted(chat_latency)
    return {
        "slo": chat_in_slo / len(lat),
        "p50": statistics.median(lat),
        "p99": lat[int(0.99 * (len(lat) - 1))],
        "batch": batch_done,
        "util": min(1.0, busy_at_end / (MAX_CONCURRENCY * DURATION_S)),
    }


async def main() -> None:
    print(
        f"{MAX_CONCURRENCY} slots, {DURATION_S:.0f} s, chat SLO {SLO_S:.0f} s, "
        f"batch job {BATCH_TOKENS} tokens x {BATCH_CLIENT} outstanding\n"
    )
    print("| chat req/s | setup | chat in SLO | chat p50 (ms) | chat p99 (ms) | batch jobs done | slot util |")
    print("|---|---|---|---|---|---|---|")
    for rate in RATES:
        for setup in SETUPS:
            r = await run(setup, rate)
            print(
                f"| {rate:.0f} | {setup} | {r['slo']:.1%} | {r['p50'] * 1000:.0f} | "
                f"{r['p99'] * 1000:.0f} | {r['batch']} | {r['util']:.0%} |"
            )


if __name__ == "__main__":
    loop = VirtualTimeLoop()
    try:
        loop.run_until_complete(main())
    finally:
        loop.close()

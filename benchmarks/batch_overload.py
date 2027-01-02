"""How long batch work starves while the gateway is overloaded with chat, and
what giving it a slot of its own costs chat.

The gateway's own ``DeadlineScheduler`` runs on a virtual-time event loop with
``SLOTS`` upstream calls at once. Call times are fixed (simulated, no model):
a chat answer holds a slot ``CHAT_S``, a batch line ``JOB_S``, so chat alone
can use ``SLOTS / CHAT_S`` = 30 requests a second. Chat is shed when it gets no
slot within ``SLO_S``. ``JOBS`` batch lines are always waiting or running, as
with four batches of 16 lines in flight each. At the end the chat load stops.

    python benchmarks/batch_overload.py
"""

from __future__ import annotations

import asyncio
import random
from concurrent.futures import ProcessPoolExecutor

from cost_routing import VirtualTimeLoop

from softmaxx.gateway.scheduler import BATCH_PATIENCE_S, DeadlineScheduler, Overloaded

SLOTS = 16
CHAT_S = 0.525  # 64 tokens, as in batch_api.py
JOB_S = 2.05  # 256 tokens
SLO_S = 2.0
JOBS = 64
DURATION_S = 900.0


def steady(rate: float):
    return lambda t: rate


def bursts(t: float) -> float:
    """20 seconds of 1.5 times what the slots can carry, every two minutes."""
    return 45.0 if t % 120 < 20 else 12.0


LOADS = {
    "15 a second (half full)": steady(15),
    "28 a second (92% full)": steady(28),
    "40 a second (overloaded)": steady(40),
    "12, with bursts of 45": bursts,
}
# name: (batch_min_slots, batch_patience)
SETUPS = {
    "no slot of its own": (0, BATCH_PATIENCE_S),
    "1 slot after 30 s (default)": (1, BATCH_PATIENCE_S),
    "2 slots after 30 s": (2, BATCH_PATIENCE_S),
    "1 slot at once": (1, 0.0),
}


async def simulate(load: str, setup: str, duration: float, seed: int = 1) -> dict:
    loop = asyncio.get_running_loop()
    rng = random.Random(seed)
    slots, patience = SETUPS[setup]
    sched = DeadlineScheduler(
        SLOTS, clock=loop.time, batch_min_slots=slots, batch_patience=patience
    )
    served = lines = 0
    longest = 0.0
    waiting: dict[int, float] = {}

    async def chat() -> None:
        nonlocal served
        try:
            async with sched.slot(loop.time() + SLO_S):
                served += 1
                await asyncio.sleep(CHAT_S)
        except Overloaded:
            pass

    async def job(i: int) -> None:
        nonlocal lines, longest
        while True:
            waiting[i] = loop.time()
            async with sched.slot(priority="batch"):
                longest = max(longest, loop.time() - waiting.pop(i))
                await asyncio.sleep(JOB_S)
            lines += 1

    jobs = [asyncio.create_task(job(i)) for i in range(JOBS)]
    start, chats = loop.time(), []
    while loop.time() < start + duration:
        await asyncio.sleep(rng.expovariate(LOADS[load](loop.time() - start)))
        chats.append(asyncio.create_task(chat()))
    done = lines
    longest = max([longest, *(loop.time() - since for since in waiting.values())])
    await asyncio.gather(*chats)
    for task in jobs:
        task.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)
    return {"served": served / len(chats), "lines": done, "longest": longest}


def run(load: str, setup: str, duration: float = DURATION_S) -> dict:
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete(simulate(load, setup, duration))
    finally:
        loop.close()


def main() -> None:
    print("| Chat requests | Batch work has | Chat served | Batch lines done in 15 min | Longest wait of a line |")
    print("|---|---|---:|---:|---:|")
    cases = [(load, setup) for load in LOADS for setup in SETUPS]
    with ProcessPoolExecutor() as pool:
        for (load, setup), r in zip(cases, pool.map(run, *zip(*cases, strict=True)), strict=True):
            print(f"| {load} | {setup} | {r['served']:.1%} | {r['lines']:,} | {r['longest']:.0f} s |")


if __name__ == "__main__":
    main()

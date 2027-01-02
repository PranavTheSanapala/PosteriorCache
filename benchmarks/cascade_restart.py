"""What a gateway restart costs the model cascade, with and without its memory.

1. The small model's server goes silent just as the gateway restarts. How long
   requests wait depends on whether the gateway still knows the usual wait.
2. Nothing is wrong, but a gateway that forgot which categories the small model
   fails at has to pay for finding out again, once per category and restart.
3. The small model was upgraded under the same name during the restart. Now the
   old evidence is wrong, and ``--cascade-restore-weight`` says how much it counts.

Made up: reply times, how often the small model is good enough per category
(as in cascade_sweep.py), and that every reply costs the same tokens.

Usage: python benchmarks/cascade_restart.py > docs/results/cascade-restart.md
"""

from __future__ import annotations

import asyncio
import logging
import random
import tempfile
from pathlib import Path

import httpx
from cascade_outage import LARGE_S, RATE, SMALL_S, Model
from cascade_sweep import MIX, QUALITY
from cost_routing import VirtualTimeLoop

from softmaxx.gateway.cascade import CascadeBackend

BEFORE = 4000  # requests before the restart
SEEDS = 20
COST_RATIO = 0.5
SILENCE_S = 120.0  # how long the server is silent, and the default timeout
UPGRADED = {**QUALITY, "code": 0.9, "math": 0.8}


# -- 1. a silent server ------------------------------------------------------


async def silent_server(path: Path, replies: int, remember: bool) -> dict:
    loop = asyncio.get_running_loop()
    old = CascadeBackend(Model("small", SMALL_S), Model("large", LARGE_S), policy="cascade", min_logprob=-1.0)
    for _ in range(replies):
        await old.complete({"model": "auto", "messages": []})
    old.save(path)

    small = Silent()
    new = CascadeBackend(small, Model("large", LARGE_S), policy="cascade", min_logprob=-1.0, clock=loop.time)
    if remember:
        new.load(path)
    latency: list[float] = []

    async def one() -> None:
        sent = loop.time()
        await new.complete({"model": "auto", "messages": []})
        latency.append(loop.time() - sent)

    rng, end, tasks = random.Random(0), loop.time() + SILENCE_S, []
    while loop.time() < end:
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(rng.expovariate(RATE))
    await asyncio.gather(*tasks)
    latency.sort()
    return {
        "p50": latency[len(latency) // 2],
        "p99": latency[int(0.99 * len(latency))],
        "calls": small.calls,
    }


class Silent:
    calls = 0

    async def complete(self, body: dict) -> dict:
        self.calls += 1
        await asyncio.sleep(SILENCE_S)
        raise httpx.ReadTimeout("silent")


# -- 2. and 3. what the small model is good at ---------------------------------


def serve(cascade: CascadeBackend, n: int, products: int, quality: dict, rng: random.Random) -> dict:
    """Decide and learn as for ``n`` requests. Cost is in large calls."""
    tasks, weights = zip(*MIX.items(), strict=True)
    tried = wasted = 0
    for _ in range(n):
        task = rng.choices(tasks, weights)[0]
        category = f"{task}-{rng.randrange(products)}"
        if cascade.should_try_small(category):
            good = rng.random() < quality[task]
            cascade.observe(category, good)
            tried += 1
            wasted += not good
    return {"cost": (n - tried + wasted + COST_RATIO * tried) / n, "wasted": wasted / n}


def restart(path: Path, products: int, n: int, quality: dict, weight: float) -> dict:
    """Means over ``SEEDS`` runs of the ``n`` requests after a restart."""
    totals = {"cost": 0.0, "wasted": 0.0}
    for seed in range(SEEDS):
        rng = random.Random(seed)
        old = CascadeBackend(None, None, cost_ratio=COST_RATIO, seed=seed)
        serve(old, BEFORE, products, QUALITY, rng)
        old.save(path)
        new = CascadeBackend(None, None, cost_ratio=COST_RATIO, seed=seed + 1000)
        new.load(path, weight)
        for name, value in serve(new, n, products, quality, rng).items():
            totals[name] += value / SEEDS
    return totals


def main() -> None:
    logging.disable(logging.WARNING)
    path = Path(tempfile.mkdtemp()) / "cascade.jsonl"
    print("# The model cascade across a gateway restart\n")
    print("Simulated; the inputs are made up (see the top of the script).\n")

    print("## The small model's server goes silent as the gateway restarts\n")
    print(
        f"{RATE:.0f} requests/s for the {SILENCE_S:.0f} s it stays silent, with the default "
        f"{SILENCE_S:.0f} s timeout and patience of 2. A reply normally takes {SMALL_S} s from "
        f"the small model and {LARGE_S:.0f} s from the large one.\n"
    )
    print("| after the restart | p50 | p99 | calls to the silent server |")
    print("|---|---|---|---|")
    for name, replies, remember in (
        ("usual waits forgotten (before)", 500, False),
        ("restored, from 500 replies", 500, True),
        ("restored, from 50 replies", 50, True),
    ):
        loop = VirtualTimeLoop()
        try:
            r = loop.run_until_complete(silent_server(path, replies, remember))
        finally:
            loop.close()
        print(f"| {name} | {r['p50']:.1f} s | {r['p99']:.1f} s | {r['calls']} |")

    print("\n## Nothing is wrong\n")
    print(
        f"The small model costs {COST_RATIO} of the large one and is good enough for "
        f"{QUALITY} of requests, mixed {MIX}. Each of these tasks is one category, or one per "
        f"product. {BEFORE} requests before the restart; mean of {SEEDS} runs. Cost is relative "
        "to sending everything to the large model.\n"
    )
    print("| categories | requests since the restart | cost, forgotten | cost, restored | small calls wasted, forgotten | restored |")
    print("|---|---|---|---|---|---|")
    for products in (1, 10):
        for n in (100, 1000, 10_000):
            cold = restart(path, products, n, QUALITY, 0)
            warm = restart(path, products, n, QUALITY, 1)
            print(
                f"| {4 * products} | {n} | {cold['cost']:.1%} | {warm['cost']:.1%} "
                f"| {cold['wasted']:.1%} | {warm['wasted']:.1%} |"
            )

    print("\n## The small model was upgraded under the same name\n")
    print(
        f"As above with 4 categories, but from the restart on it is good enough for {UPGRADED}.\n"
    )
    print("| `--cascade-restore-weight` | cost, first 1000 requests | first 10000 |")
    print("|---|---|---|")
    for weight in (1, 0.1, 0.01, 0):
        a, b = (restart(path, 1, n, UPGRADED, weight)["cost"] for n in (1000, 10_000))
        print(f"| {weight} | {a:.1%} | {b:.1%} |")
    print()


if __name__ == "__main__":
    main()

"""The model cascade while the small model's server is down.

Poisson traffic for five minutes; the small model's server fails for two of
them. Failures differ in how long a caller waits to find out: a refused
connection is instant, a host that is gone costs the 10 s connect timeout, a
server that accepts and then says nothing costs the whole ``--upstream-timeout``.

Setups: errors reach the client (the cascade before this), the large model
takes over, and the large model takes over with the small one paused after
three failures in a row (``--fail-threshold 3 --eject-seconds 10``).

Made up: both models' reply times, constant and independent of load, and a
small model whose replies are always accepted. Runs in virtual time.

Usage: python benchmarks/cascade_outage.py > docs/results/cascade-outage.md
"""

from __future__ import annotations

import asyncio
import logging
import random

import httpx
from cost_routing import VirtualTimeLoop

from posteriorcache.gateway.cascade import CascadeBackend

RATE = 5.0  # requests per second
DURATION_S = 300.0
DOWN = (60.0, 180.0)
SMALL_S, LARGE_S = 0.5, 2.0
NEVER = 10**9  # a threshold no outage reaches: escalate, but keep trying

FAILURES = {  # what the caller sees: (seconds until it knows, error)
    "connection refused": (0.0, httpx.ConnectError("connection refused")),
    "host gone, 10 s connect timeout": (10.0, httpx.ConnectTimeout("no answer")),
    "server silent, 120 s timeout": (120.0, httpx.ReadTimeout("silent")),
    "server silent, 5 s timeout": (5.0, httpx.ReadTimeout("silent")),
}


class Model:
    def __init__(self, name: str, seconds: float, failure: tuple[float, Exception] | None = None):
        self.name, self.seconds, self.failure = name, seconds, failure
        self.dead_calls = 0

    async def complete(self, body: dict) -> dict:
        now = asyncio.get_running_loop().time()
        if self.failure is not None and DOWN[0] <= now < DOWN[1]:
            self.dead_calls += 1
            wait, error = self.failure
            await asyncio.sleep(wait)
            raise error
        await asyncio.sleep(self.seconds)
        message = {"role": "assistant", "content": "an answer"}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return {"model": self.name, "choices": [choice], "usage": {"total_tokens": 100}}


class NoFallback(CascadeBackend):
    """The cascade as it was: the small model's error is the client's."""

    def _small_error(self, exc: Exception) -> bool:
        raise exc


SETUPS = {
    "error to the client (before)": (NoFallback, NEVER),
    "large model takes over": (CascadeBackend, NEVER),
    "takes over, small one paused": (CascadeBackend, 3),
}


async def simulate(kind: type[CascadeBackend], threshold: int, failure) -> dict:
    loop = asyncio.get_running_loop()
    small = Model("small", SMALL_S, failure)
    cascade = kind(small, Model("large", LARGE_S), fail_threshold=threshold, clock=loop.time)
    rows: list[tuple[float, float, str | None]] = []  # sent, latency, answered by

    async def one() -> None:
        sent = loop.time()
        try:
            who = (await cascade.complete({"model": "auto", "messages": []}))["model"]
        except httpx.HTTPError:
            who = None
        rows.append((sent, loop.time() - sent, who))

    rng = random.Random(0)
    tasks = []
    while loop.time() < DURATION_S:
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(rng.expovariate(RATE))
    await asyncio.gather(*tasks)
    outage = [r for r in rows if DOWN[0] <= r[0] < DOWN[1]]
    latency = sorted(r[1] for r in outage)
    back = min(sent for sent, _, who in rows if sent >= DOWN[1] and who == "small")
    return {
        "answered": sum(r[2] is not None for r in outage) / len(outage),
        "p50": latency[len(latency) // 2],
        "p99": latency[int(0.99 * len(latency))],
        "dead_calls": small.dead_calls,
        "back": back - DOWN[1],
    }


def run(kind: type[CascadeBackend], threshold: int, failure) -> dict:
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete(simulate(kind, threshold, failure))
    finally:
        loop.close()


def main() -> None:
    logging.disable(logging.WARNING)  # one line per failed call otherwise
    print("# The cascade when the small model's server is down\n")
    print(
        f"{RATE:.0f} requests/s for {DURATION_S:.0f} s; the small model's server is down for "
        f"{DOWN[1] - DOWN[0]:.0f} s of them. A reply takes {SMALL_S} s from the small model and "
        f"{LARGE_S:.0f} s from the large one. Answered and latency cover requests sent during "
        "the outage; latency includes errors. Simulated, in virtual time.\n"
    )
    for name, failure in FAILURES.items():
        print(f"## {name}\n")
        print("| setup | answered | p50 | p99 | calls to the dead server | small model back after |")
        print("|---|---|---|---|---|---|")
        for setup, (kind, threshold) in SETUPS.items():
            r = run(kind, threshold, failure)
            print(
                f"| {setup} | {r['answered']:.0%} | {r['p50']:.1f} s | {r['p99']:.1f} s "
                f"| {r['dead_calls']} | {r['back']:.1f} s |"
            )
        print()


if __name__ == "__main__":
    main()

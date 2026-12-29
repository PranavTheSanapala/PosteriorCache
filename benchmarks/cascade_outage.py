"""The model cascade while the small model's server is down.

Poisson traffic for five minutes; the small model's server fails for two of
them. Failures differ in how long a caller waits to find out: a refused
connection is instant, a host that is gone costs the 10 s connect timeout, a
server that accepts and then says nothing costs the whole ``--upstream-timeout``.

Setups: errors reach the client (the cascade before this), the large model
takes over, the large model takes over with the small one paused after three
failures in a row (``--fail-threshold 3 --eject-seconds 10``), and that plus
starting the large model beside a small one that has been silent for twice its
usual wait (``--cascade-patience 2``).

Further tables compare this with a patience that counts every overtaken wait at
once, as it did at first: a silent server with few replies on record, and one that got
slower for good. The latter is also run without and with a limit on how much
longer than the large model the small one may take (``--cascade-max-slowdown``).

Then one that slows down gradually while it answers everything, with and without
timing the large model on a share of the requests (``--cascade-time-large``).

Then a large model that gets faster before the small one gets slower, with and
without keeping its times fresh (``--cascade-refresh-large``).

The last table prices that patience while nothing is wrong: reply times then
vary (lognormal), so some healthy replies are taken for silence.

Made up: both models' reply times, independent of load (and constant in the
outage tables), and a small model whose replies are always accepted. Runs in virtual time.

Usage: python benchmarks/cascade_outage.py > docs/results/cascade-outage.md
"""

from __future__ import annotations

import asyncio
import logging
import random

import httpx
from cost_routing import VirtualTimeLoop

from softmaxx.gateway.cascade import CascadeBackend

RATE = 5.0  # requests per second
DURATION_S = 300.0
DOWN = (60.0, 180.0)
SMALL_S, LARGE_S = 0.5, 2.0
SPREADS = {"0.25": 0.25, "0.5": 0.5, "1.0": 1.0}  # lognormal sigma of a healthy small reply
PATIENCES = (0, 1, 1.5, 2, 3)
OUTAGE_S = 600.0  # with few replies on record
RECORDS = (20, 50, 500)  # replies on record
SLOWER = (2.5, 4.0, 8.0)  # seconds per reply, for good
LIMITS = (0, 1.5, 3)  # times the large model's usual time
GRADUAL_S = 3600.0  # the small model goes from SMALL_S to SLOWER[-1] in this time
SHARES = (0, 0.02)  # of small replies, to time the large model on
FASTER_S = 1.0  # the large model's reply time after an upgrade
UPGRADE_AT, SLOW_AT = 1800.0, 5400.0  # large one faster, small one starts to slow down
REFRESH = (0, 3600)  # seconds the large model's times count
NEVER = 10**9  # a threshold no outage reaches: escalate, but keep trying

FAILURES = {  # what the caller sees: (seconds until it knows, error)
    "connection refused": (0.0, httpx.ConnectError("connection refused")),
    "host gone, 10 s connect timeout": (10.0, httpx.ConnectTimeout("no answer")),
    "server silent, 120 s timeout": (120.0, httpx.ReadTimeout("silent")),
    "server silent, 5 s timeout": (5.0, httpx.ReadTimeout("silent")),
}


class Model:
    def __init__(
        self,
        name: str,
        seconds: float,
        failure: tuple[float, Exception] | None = None,
        spread: float = 0.0,
    ):
        self.name, self.seconds, self.failure = name, seconds, failure
        self.spread, self.rng = spread, random.Random(1)
        self.dead_calls = 0

    async def complete(self, body: dict) -> dict:
        now = asyncio.get_running_loop().time()
        if self.failure is not None and DOWN[0] <= now < DOWN[1]:
            self.dead_calls += 1
            wait, error = self.failure
            await asyncio.sleep(wait)
            raise error
        await asyncio.sleep(self.seconds * self.rng.lognormvariate(0.0, self.spread))
        message = {"role": "assistant", "content": "an answer"}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return {"model": self.name, "choices": [choice], "usage": {"total_tokens": 100}}


class NoFallback(CascadeBackend):
    """The cascade as it was: the small model's error is the client's."""

    def _small_error(self, exc: Exception) -> bool:
        raise exc


class Eager(CascadeBackend):
    """Counts an overtaken wait as a usual one at once, outage or not."""

    def _overtaken(self, attempt) -> bool:
        self._small_fault()
        self._note_wait(attempt.wait_for, attempt.category, attempt.waited())
        return False


SETUPS = {  # class, failures in a row before a pause, patience
    "error to the client (before)": (NoFallback, NEVER, 0),
    "large model takes over": (CascadeBackend, NEVER, 0),
    "takes over, small one paused": (CascadeBackend, 3, 0),
    "paused, large one started early": (CascadeBackend, 3, 2),
}


async def simulate(
    kind: type[CascadeBackend], threshold: int, patience: float, failure, spread: float = 0.0
) -> dict:
    loop = asyncio.get_running_loop()
    small = Model("small", SMALL_S, failure, spread)
    cascade = kind(
        small,
        Model("large", LARGE_S),
        policy="cascade",
        fail_threshold=threshold,
        clock=loop.time,
        patience=patience,
    )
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
    if failure is None:
        latency = sorted(r[1] for r in rows)
        return {
            "early": cascade.counts["large_early"] / len(rows),
            "overtaken": cascade.counts["small_overtaken"] / len(rows),
            "p50": latency[len(latency) // 2],
            "p99": latency[int(0.99 * len(latency))],
            "paused": cascade.counts["small_paused"],
        }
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


async def few_on_record(
    kind: type[CascadeBackend], replies: int, seconds: float, limit: float = 0
) -> dict:
    """After ``replies`` normal replies, the small model takes ``seconds`` for
    ``OUTAGE_S``."""
    loop = asyncio.get_running_loop()
    small = Model("small", SMALL_S)
    large = Model("large", LARGE_S)
    cascade = kind(small, large, policy="cascade", clock=loop.time, max_slowdown=limit)
    for _ in range(replies):
        await cascade.complete({"model": "auto", "messages": []})
    small.seconds = seconds
    start, rng, tasks = loop.time(), random.Random(0), []
    rows: list[tuple[float, float, str]] = []

    async def one() -> None:
        sent = loop.time()
        who = (await cascade.complete({"model": "auto", "messages": []}))["model"]
        rows.append((sent - start, loop.time() - sent, who))

    while loop.time() < start + OUTAGE_S:
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(rng.expovariate(RATE))
    patience = cascade._patience_s("reply", "default")
    await asyncio.gather(*tasks)
    latency = sorted(r[1] for r in rows)
    by_small = sorted(r[0] for r in rows if r[2] == "small")
    return {
        "p50": latency[len(latency) // 2],
        "p99": latency[int(0.99 * len(latency))],
        "max": latency[-1],
        "patience": patience,
        "back": by_small[0] if by_small else None,
        "small_calls": cascade.counts["small_tried"] - replies,
        "share": len(by_small) / len(rows),
    }


async def gradual(share: float) -> dict:
    """The small model slows down evenly over ``GRADUAL_S``, then stays slow for
    another ``OUTAGE_S``."""
    loop = asyncio.get_running_loop()
    small, large = Model("small", SMALL_S), Model("large", LARGE_S)
    cascade = CascadeBackend(small, large, policy="cascade", min_logprob=-1.0, clock=loop.time, time_large=share)
    rows: list[tuple[float, float]] = []  # sent, latency
    dropped: list[float] = []  # when each request that the large model answered was sent
    rng, tasks = random.Random(0), []

    async def one() -> None:
        sent = loop.time()
        who = (await cascade.complete({"model": "auto", "messages": []}))["model"]
        rows.append((sent, loop.time() - sent))
        if who == "large":
            dropped.append(sent)

    def small_s(at: float) -> float:
        return SMALL_S + (SLOWER[-1] - SMALL_S) * min(1.0, at / GRADUAL_S)

    while loop.time() < GRADUAL_S + OUTAGE_S:
        small.seconds = small_s(loop.time())
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(rng.expovariate(RATE))
    await asyncio.gather(*tasks)
    end = sorted(s for sent, s in rows if sent >= GRADUAL_S)
    return {
        "timed": cascade.counts["large_timed"],
        "requests": len(rows),
        "dropped_at": small_s(min(dropped)) if dropped else None,
        "p50": end[len(end) // 2],
        "p99": end[int(0.99 * len(end))],
        "max": max(s for _, s in rows),
    }


async def upgraded(refresh_s: float) -> dict:
    """The large model gets twice as fast; an hour later the small one starts to
    slow down evenly, to 4 s after ``GRADUAL_S``."""
    loop = asyncio.get_running_loop()
    small, large = Model("small", SMALL_S), Model("large", LARGE_S)
    cascade = CascadeBackend(
        small, large, policy="cascade", min_logprob=-1.0, clock=loop.time, refresh_large_s=refresh_s
    )
    rows: list[tuple[float, float]] = []  # sent, latency
    rng, tasks = random.Random(0), []
    tightened: float | None = None

    async def one() -> None:
        sent = loop.time()
        await cascade.complete({"model": "auto", "messages": []})
        rows.append((sent, loop.time() - sent))

    slow_from = SLOW_AT + GRADUAL_S
    while loop.time() < slow_from + OUTAGE_S:
        now = loop.time()
        large.seconds = LARGE_S if now < UPGRADE_AT else FASTER_S
        slowed = min(1.0, max(0.0, now - SLOW_AT) / GRADUAL_S)
        small.seconds = SMALL_S + (SLOWER[1] - SMALL_S) * slowed
        if tightened is None and now >= UPGRADE_AT:
            if cascade._slowest_allowed("reply", "default") <= cascade.max_slowdown * FASTER_S:
                tightened = now - UPGRADE_AT
        tasks.append(asyncio.create_task(one()))
        await asyncio.sleep(rng.expovariate(RATE))
    await asyncio.gather(*tasks)
    end = sorted(s for sent, s in rows if sent >= slow_from)
    return {
        "timed": cascade.counts["large_timed"],
        "requests": len(rows),
        "tightened": tightened,
        "p50": end[len(end) // 2],
        "p99": end[int(0.99 * len(end))],
    }


async def cancel_rest() -> None:
    rest = asyncio.all_tasks() - {asyncio.current_task()}
    for task in rest:
        task.cancel()
    await asyncio.gather(*rest, return_exceptions=True)


def run(*setup, scenario=None) -> dict:
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete((scenario or simulate)(*setup))
    finally:
        loop.run_until_complete(cancel_rest())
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
        for setup, (kind, threshold, patience) in SETUPS.items():
            r = run(kind, threshold, patience, failure)
            print(
                f"| {setup} | {r['answered']:.0%} | {r['p50']:.1f} s | {r['p99']:.1f} s "
                f"| {r['dead_calls']} | {r['back']:.1f} s |"
            )
        print()
    kinds = {"counted at once (before)": Eager, "set aside (now)": CascadeBackend}
    print("## Few replies on record\n")
    print(
        f"The small model's server is silent for {OUTAGE_S:.0f} s after it has answered only "
        "this many requests. Patience is what it has grown to by the end; 1 s is right.\n"
    )
    print("| replies on record | overtaken waits | p99 | slowest | patience at the end |")
    print("|---|---|---|---|---|")
    for replies in RECORDS:
        for name, kind in kinds.items():
            r = run(kind, replies, 1e6, scenario=few_on_record)
            print(
                f"| {replies} | {name} | {r['p99']:.1f} s | {r['max']:.1f} s "
                f"| {r['patience']:.1f} s |"
            )
    print("\n## Slower for good\n")
    print(
        f"The small model still answers, but from now on takes longer than {SMALL_S} s. Used "
        f"again: when the first request it answers in time is sent. Share: of the "
        f"{OUTAGE_S:.0f} s of requests, those it answers.\n"
    )
    print("| a reply now takes | replies on record | overtaken waits | used again after | share | p99 |")
    print("|---|---|---|---|---|---|")
    for seconds in SLOWER:
        for replies in RECORDS[1:]:
            for name, kind in kinds.items():
                r = run(kind, replies, seconds, scenario=few_on_record)
                back = "never" if r["back"] is None else f"{r['back']:.0f} s"
                print(
                    f"| {seconds} s | {replies} | {name} | {back} | {r['share']:.0%} "
                    f"| {r['p99']:.1f} s |"
                )
    print("\n## Slower for good, with a limit\n")
    print(
        "The same with a limit on the small model's time, in multiples of the large model's "
        f"usual {LARGE_S:.0f} s (`--cascade-max-slowdown`, default 3), and {RECORDS[1]} replies on "
        "record. Small calls: all that were started, used or not.\n"
    )
    print("| a reply now takes | limit | share | small calls | p50 | p99 | slowest |")
    print("|---|---|---|---|---|---|---|")
    for seconds in SLOWER:
        for limit in LIMITS:
            r = run(CascadeBackend, RECORDS[1], seconds, limit, scenario=few_on_record)
            print(
                f"| {seconds} s | {limit or 'none'} | {r['share']:.0%} | {r['small_calls']} "
                f"| {r['p50']:.1f} s | {r['p99']:.1f} s | {r['max']:.1f} s |"
            )
    print("\n## Slower little by little\n")
    print(
        f"The small model answers everything, and over {GRADUAL_S / 60:.0f} minutes its replies "
        f"go from {SMALL_S} s to {SLOWER[-1]:.0f} s. The limit is the default 3 times the large "
        "model's usual time, which only timing calls can show here (`--cascade-time-large`, "
        "default 0.02). Dropped at: how long a small reply took when the large model first "
        f"answered instead. Latency is for the {OUTAGE_S / 60:.0f} minutes after that hour; "
        "slowest is for all of the time.\n"
    )
    print("| share timed | timing calls | dropped at | p50 | p99 | slowest |")
    print("|---|---|---|---|---|---|")
    for share in SHARES:
        r = run(share, scenario=gradual)
        at = "never" if r["dropped_at"] is None else f"{r['dropped_at']:.1f} s"
        print(
            f"| {share or 'none (before)'} | {r['timed']} of {r['requests']} requests | {at} "
            f"| {r['p50']:.1f} s | {r['p99']:.1f} s | {r['max']:.1f} s |"
        )
    print("\n## A large model that gets faster\n")
    print(
        f"The large model's replies go from {LARGE_S:.0f} s to {FASTER_S:.0f} s after "
        f"{UPGRADE_AT / 60:.0f} minutes, while the small one answers everything. "
        f"{(SLOW_AT - UPGRADE_AT) / 60:.0f} minutes later the small one starts to slow down, from "
        f"{SMALL_S} s to {SLOWER[1]:.0f} s in {GRADUAL_S / 60:.0f} minutes, which is over the new limit of 3 x {FASTER_S:.0f} s but not the old "
        "one. Times count for: `--cascade-refresh-large`. Latency is for the "
        f"{OUTAGE_S / 60:.0f} minutes after that.\n"
    )
    print("| times count for | timing calls | limit follows after | p50 | p99 |")
    print("|---|---|---|---|---|")
    for refresh_s in REFRESH:
        r = run(refresh_s, scenario=upgraded)
        after = "never" if r["tightened"] is None else f"{r['tightened'] / 60:.0f} min"
        print(
            f"| {f'{refresh_s} s' if refresh_s else 'ever (before)'} "
            f"| {r['timed']} of {r['requests']} requests | {after} "
            f"| {r['p50']:.1f} s | {r['p99']:.1f} s |"
        )
    print()
    print("## What patience costs while nothing is wrong\n")
    print(
        f"The same traffic without an outage. The small model's median reply takes {SMALL_S} s "
        "and its spread is the sigma of a lognormal. Every early start is a large call that "
        "was not needed; it is cancelled if the small model still answers first.\n"
    )
    print("| spread | patience | large model started early | small one overtaken | p50 | p99 |")
    print("|---|---|---|---|---|---|")
    for name, spread in SPREADS.items():
        for patience in PATIENCES:
            r = run(CascadeBackend, 3, patience, None, spread)
            print(
                f"| {name} | {patience or 'off'} | {r['early']:.1%} | {r['overtaken']:.1%} "
                f"| {r['p50']:.2f} s | {r['p99']:.2f} s |"
            )
    print()


if __name__ == "__main__":
    main()

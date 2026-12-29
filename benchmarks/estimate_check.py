"""Does ``softmaxx-estimate`` predict what a running gateway does?

1. Send support-bot traffic with random arrivals straight to the (mock) model
   and write the log a team would have: request, response, time, latency.
2. Give that log to ``softmaxx-estimate``.
3. Send the same traffic at the same moments through a running gateway (HTTP,
   concurrent clients, some streaming) and compare what it served, request by
   request count and token by token.

The model is a stand-in, so this checks the replay (expiry, eviction, joined
calls), not how repetitive real traffic is.

Usage: python benchmarks/estimate_check.py   (about 45 s)
"""

from __future__ import annotations

import asyncio
import os
import random
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(__file__))

from gateway_stream import Server

from softmaxx.demo import demo_workload
from softmaxx.estimate import CacheSettings, estimate
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.response_cache import ResponseCache
from softmaxx.requestlog import RequestLog

REQUESTS = 600
RATE = 60.0  # requests per second
SETTINGS = {
    "defaults": CacheSettings(),
    "ttl 1 s": CacheSettings(ttl=1.0),
    "5 entries": CacheSettings(max_entries=5),
}


async def at_their_time(bodies, arrivals, send) -> None:
    start = time.monotonic()

    async def one(body, at):
        await asyncio.sleep(max(0.0, start + at - time.monotonic()))
        await send(body)

    await asyncio.gather(*(one(b, at) for b, at in zip(bodies, arrivals, strict=True)))


def record(bodies, arrivals) -> RequestLog:
    backend, log = MockBackend(time_scale=1.0), RequestLog()

    async def send(body):
        started, t = time.time(), time.monotonic()
        response = await backend.complete(body)
        log.add({
            "request": body, "response": response, "timestamp": started,
            "latency_ms": (time.monotonic() - t) * 1000,
        })

    asyncio.run(at_their_time(bodies, arrivals, send))
    return log


def serve(bodies, arrivals, s: CacheSettings) -> tuple[dict[str, int], int]:
    app = create_app(MockBackend(time_scale=1.0), cache=ResponseCache(s.max_entries, s.ttl))

    async def run(url):
        limits = httpx.Limits(max_connections=None)
        async with httpx.AsyncClient(base_url=url, limits=limits, timeout=60) as client:
            async def send(body):
                (await client.post("/v1/chat/completions", json=body)).raise_for_status()

            await at_their_time(bodies, arrivals, send)
            return (await client.get("/stats")).json()["gateway"]["saved_tokens"]

    with Server(app) as url:
        saved = asyncio.run(run(url))
    return dict(app.state.metrics.by_outcome), saved


def main() -> None:
    rng = random.Random(0)
    bodies = [item.body for item in demo_workload(REQUESTS, seed=0, unique_frac=0.3)]
    for body in bodies:
        if rng.random() < 0.2:
            del body["temperature"]
    at, arrivals = 0.0, []
    for _ in bodies:
        at += rng.expovariate(RATE)
        arrivals.append(at)
    log = record(bodies, arrivals)
    names = ("hit", "coalesced", "miss", "bypass")
    print("| gateway | | " + " | ".join(names) + " | tokens saved |")
    print("|---|---|" + "---:|" * 5)
    for name, settings in SETTINGS.items():
        guess = estimate(log, settings).as_sent
        served, saved = serve(bodies, arrivals, settings)
        for label, outcome, tokens in (
            ("estimated", guess.outcomes, guess.saved_tokens), ("served", served, saved)
        ):
            cells = " | ".join(str(outcome.get(n, 0)) for n in names)
            print(f"| {name} | {label} | {cells} | {tokens:,} |", flush=True)


if __name__ == "__main__":
    main()

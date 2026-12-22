"""What to do with a streamed miss every client walked away from.

Chat clients abandon streams all the time (the user hits stop, closes the
tab, or a retry fires). When the abandoned request is a cacheable miss the
gateway can finish the upstream call anyway (the answer is cached for the
next asker) or cancel it (the GPU stops generating for nobody). This script
streams a mixed workload through the gateway (mock backend, decode paced at
1 ms per chunk): popular questions drawn Zipf-style from a small pool plus
one-off questions, with a share of clients leaving after the first chunk.
For each orphan policy it reports the upstream chunks the backend generated,
how many of them went to calls that were cancelled, and the cache hit rate
seen by clients that stayed.

    python benchmarks/orphan_streams.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache


def paced_backend(counter: dict) -> MockBackend:
    backend = MockBackend(time_scale=0)
    real = backend.stream

    async def stream(body):
        async for chunk in real(body):
            counter["chunks"] += 1
            yield chunk
            await asyncio.sleep(0.001)

    backend.stream = stream
    return backend


async def stream_once(app, request: dict, leave_early: bool, category: str | None = None) -> str:
    """Drive the ASGI app; returns the X-PosteriorCache outcome header."""
    payload = json.dumps(request).encode()
    got_body = asyncio.Event()
    finished = asyncio.Event()
    outcome = ""
    asked = False

    async def receive():
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await (got_body.wait() if leave_early else finished.wait())
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal outcome
        if message["type"] == "http.response.start":
            outcome = dict(message["headers"]).get(b"x-posteriorcache", b"").decode()
        elif message["type"] == "http.response.body":
            if message.get("body"):
                got_body.set()
            if not message.get("more_body", False):
                finished.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json")]
        + ([(b"x-posteriorcache-category", category.encode())] if category else []),
        "server": ("gw", 80), "client": ("bench", 1),
    }
    await app(scope, receive, send)
    return outcome


async def run(policy: str, min_reuse: float, horizon: float, n: int, abandon: float, pool: int, popular: float, seed: int,
              tagged: bool = False) -> dict:
    rng = random.Random(seed)
    counter = {"chunks": 0}
    app = create_app(paced_backend(counter), cache=ResponseCache(horizon=horizon), orphan_policy=policy, orphan_min_reuse=min_reuse)
    weights = [1 / (i + 1) for i in range(pool)]
    stayed = hits = 0
    for i in range(n):
        if rng.random() < popular:
            text = f"popular question {rng.choices(range(pool), weights)[0]}"
            category = "faq"
        else:
            text = f"one-off question {i}"
            category = "chat"
        request = {"model": "m", "max_tokens": 64, "temperature": 0, "stream": True,
                   "messages": [{"role": "user", "content": text}]}
        leave = rng.random() < abandon
        outcome = await stream_once(app, request, leave, category if tagged else None)
        if not leave:
            stayed += 1
            hits += outcome == "hit"
        await asyncio.sleep(0.002)  # think time between users
    await asyncio.sleep(0.5)  # let orphans that run on finish
    stats = app.state.metrics.as_dict()
    return {
        "policy": (policy if policy != "posterior" else f"posterior >= {min_reuse}")
        + (" (tagged)" if tagged else ""),
        "chunks": counter["chunks"],
        "cancelled": stats["orphaned_streams"]["cancelled"],
        "finished": stats["orphaned_streams"]["finished"],
        "hit_rate": hits / max(1, stayed),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--abandon", type=float, default=0.3)
    ap.add_argument("--pool", type=int, default=40)
    ap.add_argument("--popular", type=float, default=0.6)
    ap.add_argument("--horizon", type=float, default=1.0,
                    help="reuse horizon in seconds (the run compresses ~25 minutes of traffic into ~10 s)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    runs = [("finish", 0, False), ("cancel", 0, False), ("posterior", 0.6, False),
            ("posterior", 0.8, False), ("posterior", 0.6, True), ("posterior", 0.8, True)]
    rows = [
        asyncio.run(run(p, t, args.horizon, args.requests, args.abandon, args.pool, args.popular,
                        args.seed, tagged))
        for p, t, tagged in runs
    ]
    base = rows[0]["chunks"]
    print(f"{args.requests} streamed requests, {args.abandon:.0%} abandoned after the first chunk, "
          f"{args.popular:.0%} from a {args.pool}-question pool\n")
    print("| orphan policy | upstream chunks | vs finish | orphans cancelled | orphans finished | hit rate (stayed) |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['policy']} | {r['chunks']:,} | {r['chunks'] / base - 1:+.0%} | {r['cancelled']} "
              f"| {r['finished']} | {r['hit_rate']:.1%} |")


if __name__ == "__main__":
    main()

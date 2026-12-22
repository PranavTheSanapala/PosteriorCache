"""How long does a periodic snapshot stall requests that are being served?

Fills the gateway's caches (10,000 cached answers, 10,000 stored /v1/responses
in 5-turn conversations, 4,000 embeddings of 1,024 dimensions), then saves
them while an open stream wants to send a token every 20 ms. A token's delay is
how late it goes out. Three ways to save:

* ``blocking``: serialise and write everything in one go on the event loop;
* ``sliced``: on the event loop too, but yielding to it every 2 ms;
* ``thread``: what the gateway does, capture on the loop and write on a thread.

``--streams`` sets how many streams compete for the loop, each spending 0.1 ms
of CPU per token.

Usage: python benchmarks/snapshot_pause.py [--repeats 5]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import tempfile
import time

from response_store_snapshot import fill, text

from posteriorcache.gateway.embeddings import EmbeddingCache
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.snapshot import CacheSnapshotter
from posteriorcache.gateway.snapshot_file import Snapshot

TOKEN_S = 0.02
TOKEN_CPU_S = 0.0001
SLICE_S = 0.002


def build(path: str, entries: int, vectors: int) -> CacheSnapshotter:
    rng = random.Random(0)
    cache = ResponseCache(max_entries=entries)
    for i in range(entries):
        message = {"role": "assistant", "content": text(rng, 150)}
        cache.put(f"key-{i}", {"model": "m", "choices": [{"message": message}]})
    embeddings = EmbeddingCache(vectors)
    for i in range(vectors):
        embeddings.put(f"chunk-{i}", [rng.gauss(0, 1) for _ in range(1024)], 200)
    snap = CacheSnapshotter(cache, path, None, embeddings)
    snap.attach_responses(fill(entries, 5, rng))
    return snap


async def stream(delays: list[float], stop: asyncio.Event) -> None:
    while not stop.is_set():
        due = time.perf_counter() + TOKEN_S
        await asyncio.sleep(TOKEN_S)
        now = time.perf_counter()
        delays.append(now - due)
        while time.perf_counter() - now < TOKEN_CPU_S:
            pass


async def write_sliced(path: str, snapshot: Snapshot) -> None:
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        pause_at = time.perf_counter() + SLICE_S
        for line in snapshot.lines:
            f.write(line + "\n")
            if time.perf_counter() >= pause_at:
                await asyncio.sleep(0)
                pause_at = time.perf_counter() + SLICE_S
        if snapshot.finish is not None:
            f.writelines(line + "\n" for line in snapshot.finish(path))
    os.replace(f"{path}.tmp", path)


async def save(snap: CacheSnapshotter, mode: str) -> None:
    if mode == "blocking":
        snap.save()
    elif mode == "sliced":
        for _, source, path in snap._targets():
            await write_sliced(os.fspath(path), source.snapshot())
    elif mode == "thread":
        await snap.save_async()


async def measure(snap: CacheSnapshotter, mode: str, streams: int, repeats: int) -> tuple[float, list[float]]:
    delays: list[float] = []
    took = 0.0
    for _ in range(repeats):
        stop = asyncio.Event()
        tasks = []
        for _ in range(streams):
            tasks.append(asyncio.create_task(stream(delays, stop)))
            await asyncio.sleep(TOKEN_S / streams)  # spread their tokens out
        start = time.perf_counter()
        if mode == "none":
            await asyncio.sleep(0.5)
        else:
            await save(snap, mode)
        took += time.perf_counter() - start
        stop.set()
        await asyncio.gather(*tasks)
    return took / repeats, sorted(delays)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--entries", type=int, default=10_000)
    p.add_argument("--vectors", type=int, default=4_000)
    p.add_argument("--streams", type=int, nargs="+", default=[1, 100])
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cache.jsonl")
        snap = build(path, args.entries, args.vectors)
        print("| Streams | Save | Takes | Median delay | p99 delay | Worst delay |")
        print("| ---: | --- | ---: | ---: | ---: | ---: |")
        for streams in args.streams:
            for mode in ("none", "blocking", "sliced", "thread"):
                took, delays = asyncio.run(measure(snap, mode, streams, args.repeats))
                p99 = delays[min(len(delays) - 1, int(0.99 * len(delays)))]
                print(f"| {streams} | {mode} | {took:.2f} s "
                      f"| {delays[len(delays) // 2] * 1e3:.1f} ms | {p99 * 1e3:.1f} ms "
                      f"| {delays[-1] * 1e3:.1f} ms |")
        size = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp))
        print(f"\nSnapshot files: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

"""Per-input embedding cache vs. a whole-request cache on a RAG workload.

A retrieval service embeds two kinds of traffic through the gateway:

* **re-indexing**: a corpus of 4,000 chunks (~200 tokens each) is embedded in
  batches of 64, then re-indexed 6 more times; before each pass 5% of the
  chunks are edited and the corpus is reshuffled into new batches (as a
  crawler or a changed document order would);
* **queries**: 6,000 single-input query embeddings drawn Zipf(1.1) from
  1,500 distinct queries.

Three gateways serve it: no cache, a *whole-request* cache (the key is the full
request body, like the chat response cache), and the per-input cache of
``posteriorcache.gateway.embeddings``. Each upstream call is priced by the
calibrated cost model as one batched prefill, so "GPU s" is the modelled
backend time.

A second table measures a restart between two index passes: the gateway's
warm-restart snapshot now carries the embedding cache, so the second pass
(5% of chunks edited) is compared on a cold cache and on the restored one,
with 1,024-dim vectors so the snapshot's size and save/load times are
realistic. Runs in a few seconds.

Usage: python benchmarks/embedding_cache.py [--seed 0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import tempfile
import time

from posteriorcache.costmodel import CostModel
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.embeddings import EmbeddingCache, EmbeddingService

CHUNKS = 4000
CHUNK_CHARS = 800  # ~200 tokens
BATCH = 64
PASSES = 7
EDIT_FRACTION = 0.05
QUERIES = 6000
DISTINCT_QUERIES = 1500
ZIPF_S = 1.1


def workload(seed: int) -> list[dict]:
    rng = random.Random(seed)
    corpus = [f"chunk {i} v0 " + "x" * CHUNK_CHARS for i in range(CHUNKS)]
    weights = [1 / (k + 1) ** ZIPF_S for k in range(DISTINCT_QUERIES)]
    reqs: list[dict] = []
    for p in range(PASSES):
        if p:
            for i in rng.sample(range(CHUNKS), int(CHUNKS * EDIT_FRACTION)):
                corpus[i] = f"chunk {i} v{p} " + "x" * CHUNK_CHARS
        order = corpus[:]
        rng.shuffle(order)
        index = [
            {"model": "embed", "input": order[j : j + BATCH]} for j in range(0, CHUNKS, BATCH)
        ]
        queries = [
            {"model": "embed", "input": f"how do I configure feature {q}?"}
            for q in rng.choices(range(DISTINCT_QUERIES), weights, k=QUERIES // PASSES)
        ]
        mixed = index + queries
        rng.shuffle(mixed)
        reqs += mixed
    return reqs


class Meter:
    """Wraps a backend's embed() and prices each call as one batched prefill."""

    def __init__(self, backend: MockBackend, cost: CostModel):
        self.backend, self.cost = backend, cost
        self.calls = self.inputs = self.tokens = 0
        self.gpu_s = 0.0

    async def embed(self, body: dict) -> dict:
        resp = await self.backend.embed(body)
        n = resp["usage"]["prompt_tokens"]
        self.calls += 1
        self.inputs += len(resp["data"])
        self.tokens += n
        self.gpu_s += self.cost.prefill_time(n)
        return resp


async def serve(policy: str, reqs: list[dict], cost: CostModel) -> Meter:
    meter = Meter(MockBackend(time_scale=0, embedding_dim=8), cost)
    if policy == "per-input":
        svc = EmbeddingService(meter.embed)
        for body in reqs:
            await svc.embed(body)
    elif policy == "whole-request":
        cache: dict[str, dict] = {}
        for body in reqs:
            key = json.dumps(body, sort_keys=True)
            if key not in cache:
                cache[key] = await meter.embed(body)
    else:
        for body in reqs:
            await meter.embed(body)
    return meter


RESTART_DIM = 1024


def index_pass(corpus: list[str]) -> list[dict]:
    return [{"model": "embed", "input": corpus[j : j + BATCH]} for j in range(0, CHUNKS, BATCH)]


async def run_pass(svc: EmbeddingService, reqs: list[dict]) -> None:
    for body in reqs:
        await svc.embed(body)


def restart(seed: int, cost: CostModel) -> None:
    rng = random.Random(seed)
    corpus = [f"chunk {i} v0 " + "x" * CHUNK_CHARS for i in range(CHUNKS)]
    first = index_pass(corpus)
    for i in rng.sample(range(CHUNKS), int(CHUNKS * EDIT_FRACTION)):
        corpus[i] = f"chunk {i} v1 " + "x" * CHUNK_CHARS
    rng.shuffle(corpus)
    second = index_pass(corpus)

    before = Meter(MockBackend(time_scale=0, embedding_dim=RESTART_DIM), cost)
    svc = EmbeddingService(before.embed)
    asyncio.run(run_pass(svc, first))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cache.jsonl.embeddings")
        t0 = time.perf_counter()
        saved = svc.cache.save(path)
        save_s = time.perf_counter() - t0
        size_mb = os.path.getsize(path) / 1e6
        rows = []
        for label in ("cold restart", "warm restart (snapshot)"):
            meter = Meter(MockBackend(time_scale=0, embedding_dim=RESTART_DIM), cost)
            cache = EmbeddingCache()
            load_s = 0.0
            if label.startswith("warm"):
                t0 = time.perf_counter()
                cache.load(path)
                load_s = time.perf_counter() - t0
            asyncio.run(run_pass(EmbeddingService(meter.embed, cache), second))
            rows.append((label, meter, load_s))
    print(
        f"\nRestart between index passes: {saved:,} vectors x {RESTART_DIM} dims, "
        f"snapshot {size_mb:.1f} MB, saved in {save_s:.2f} s\n"
    )
    print("| after restart | upstream inputs | upstream tokens | GPU s | snapshot load s |")
    print("|---|---:|---:|---:|---:|")
    for label, m, load_s in rows:
        print(f"| {label} | {m.inputs:,} | {m.tokens:,} | {m.gpu_s:.1f} | {load_s:.2f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cost = CostModel()
    reqs = workload(args.seed)
    total_inputs = sum(1 if isinstance(r["input"], str) else len(r["input"]) for r in reqs)
    print(f"{len(reqs)} requests, {total_inputs} inputs\n")
    print("| gateway | upstream calls | upstream inputs | upstream tokens | GPU s | vs no cache |")
    print("|---|---:|---:|---:|---:|---:|")
    base = None
    for policy in ("no cache", "whole-request", "per-input"):
        m = asyncio.run(serve(policy, reqs, cost))
        base = base or m.tokens
        print(
            f"| {policy} | {m.calls:,} | {m.inputs:,} | {m.tokens:,} | {m.gpu_s:.1f} "
            f"| {m.tokens / base:.1%} |"
        )
    restart(args.seed, cost)


if __name__ == "__main__":
    main()

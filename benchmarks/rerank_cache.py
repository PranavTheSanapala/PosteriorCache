"""Per-document rerank cache vs. a whole-request cache on a RAG workload.

A retrieval service sends every query with its 50 best chunks (~200 tokens
each) to a reranker. The knowledge base changes as it runs: 12 times over the
6,000 requests, 5% of the 4,000 chunks are edited, so a query that comes back
mostly brings the same candidates but rarely exactly the same ones. Queries
come from two mixes:

* **popular**: Zipf(1.1) over 1,500 distinct queries, like a support bot;
* **mostly new**: 4 of 5 queries are never seen again, the rest as above.

Each upstream call is priced by the cost model as one batched prefill over its
(query, document) pairs, so "GPU s" is modelled, not measured.

Usage: python benchmarks/rerank_cache.py [--seed 0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

from posteriorcache.costmodel import CostModel
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.rerank import RerankService

CHUNKS = 4000
CHUNK_CHARS = 800  # ~200 tokens
CANDIDATES = 50
REQUESTS = 6000
EDITS = 12
EDIT_FRACTION = 0.05
DISTINCT_QUERIES = 1500
ZIPF_S = 1.1


def workload(seed: int, new_share: float) -> list[dict]:
    rng = random.Random(seed)
    version = [0] * CHUNKS
    weights = [1 / (k + 1) ** ZIPF_S for k in range(DISTINCT_QUERIES)]
    reqs = []
    for i in range(REQUESTS):
        if i and i % (REQUESTS // EDITS) == 0:
            for c in rng.sample(range(CHUNKS), int(CHUNKS * EDIT_FRACTION)):
                version[c] += 1
        if rng.random() < new_share:
            q = DISTINCT_QUERIES + i
        else:
            q = rng.choices(range(DISTINCT_QUERIES), weights)[0]
        # what the vector search finds depends on the query alone
        found = random.Random(f"{seed}/{q}").sample(range(CHUNKS), CANDIDATES)
        docs = [f"chunk {c} v{version[c]} ".ljust(CHUNK_CHARS, "x") for c in found]
        reqs.append({"model": "reranker", "query": f"how do I set up feature {q}?", "documents": docs})
    return reqs


class Meter:
    """Prices each upstream call as one batched prefill."""

    def __init__(self, cost: CostModel):
        self.backend, self.cost = MockBackend(time_scale=0), cost
        self.calls = self.documents = 0
        self.gpu_s = 0.0

    async def rerank(self, body: dict) -> dict:
        resp = await self.backend.rerank(body)
        self.calls += 1
        self.documents += len(body["documents"])
        self.gpu_s += self.cost.prefill_time(resp["usage"]["total_tokens"])
        return resp


async def serve(policy: str, reqs: list[dict], cost: CostModel) -> Meter:
    meter = Meter(cost)
    svc = RerankService(meter.rerank, mode="documents" if policy == "per document" else "off")
    seen: set[str] = set()
    for body in reqs:
        if policy == "whole request":
            key = json.dumps(body, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
        await svc.rerank(body)
    return meter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cost = CostModel()
    print("| queries | cache | upstream calls | documents scored | GPU s | vs no cache |")
    print("|---|---|---:|---:|---:|---:|")
    for name, new_share in (("popular", 0.0), ("mostly new", 0.8)):
        reqs = workload(args.seed, new_share)
        base = None
        for policy in ("none", "whole request", "per document"):
            m = asyncio.run(serve(policy, reqs, cost))
            base = base or m.gpu_s
            print(
                f"| {name} | {policy} | {m.calls:,} | {m.documents:,} | {m.gpu_s:.0f} "
                f"| {m.gpu_s / base:.0%} |"
            )


if __name__ == "__main__":
    main()

"""Streaming through the model cascade: buffered vs early-commit small attempts.

A streamed request that the cascade sends to the small model used to be made
as a plain call and replayed once judged, so the client's first token waited
for the whole small reply. ``stream_commit_tokens=N`` streams the small model
and commits (relays live) once the first N tokens look confident, or cuts it
off and escalates to the large model.

Backends here stream one token per chunk on a virtual clock (cost-model
prefill + decode steps), so the numbers are deterministic. Token logprobs are
noisy: a good answer has 10% unsure tokens, a bad one 30% confident tokens,
so a short prefix is a weaker signal than the whole reply. Quality is the
share of answers that are good (large-model answers count as good).

Usage: python benchmarks/cascade_stream.py > docs/results/cascade-streaming.md
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import statistics

from softmaxx.costmodel import CostModel
from softmaxx.gateway.backends import approx_tokens, prompt_text
from softmaxx.gateway.cascade import CascadeBackend, current_category

QUALITY = {"faq": 0.95, "chat": 0.75, "code": 0.3, "math": 0.05}
MIX = {"faq": 0.4, "chat": 0.3, "code": 0.2, "math": 0.1}
N = 2000
COST_RATIO = 0.2
SMALL_COST = CostModel(prefill_s_per_token=0.00002, decode_base_s=0.0016)
LARGE_COST = CostModel()


class Clock:
    now = 0.0


class SimBackend:
    """Streams one token per chunk with a logprob, advancing a virtual clock."""

    def __init__(self, cost: CostModel, clock: Clock, quality=None):
        self.cost, self.clock, self.quality = cost, clock, quality
        self.calls = 0

    def is_good(self, prompt: str) -> bool:
        if self.quality is None:
            return True
        h = int(hashlib.sha256(prompt.encode()).hexdigest()[:12], 16) / 16**12
        return h < self.quality(prompt)

    def _tokens(self, prompt: str, n: int) -> list[float]:
        good = self.is_good(prompt)
        rng = random.Random(prompt)
        flip = 0.1 if good else 0.3
        sure, unsure = -0.05, -3.0
        return [
            (unsure if good else sure) if rng.random() < flip else (sure if good else unsure)
            for _ in range(n)
        ]

    async def stream(self, body):
        self.calls += 1
        prompt = prompt_text(body)
        n_prompt, n_out = approx_tokens(prompt), int(body["max_tokens"])
        step = self.cost.decode_step_time(1, n_prompt)
        base = {"id": "sim", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        self.clock.now += self.cost.prefill_time(n_prompt)
        yield {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        for i, lp in enumerate(self._tokens(prompt, n_out)):
            if i:
                self.clock.now += step
            choice = {"index": 0, "delta": {"content": f" w{i}"}}
            if body.get("logprobs"):
                choice["logprobs"] = {"content": [{"token": f"w{i}", "logprob": lp}]}
            yield {**base, "choices": [choice]}
        yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out}
        yield {**base, "choices": [], "usage": {**usage, "total_tokens": n_prompt + n_out}}

    async def complete(self, body):
        from softmaxx.gateway.streaming import StreamAccumulator

        acc = StreamAccumulator()
        async for chunk in self.stream(body):
            acc.add(chunk)
        return acc.response()


def requests(seed: int = 0):
    rng = random.Random(seed)
    cats, weights = zip(*MIX.items(), strict=True)
    for i in range(N):
        cat = rng.choices(cats, weights)[0]
        q = f"[{cat}] question {i}: " + "context " * rng.randint(20, 200)
        yield cat, {
            "model": "auto",
            "messages": [{"role": "user", "content": q}],
            "max_tokens": rng.randint(32, 256),
            "stream": True,
        }


def run(policy: str, commit: int) -> dict:
    clock = Clock()
    cat_of: dict[str, str] = {}
    small = SimBackend(SMALL_COST, clock, quality=lambda p: QUALITY[cat_of[p]])
    large = SimBackend(LARGE_COST, clock)
    cascade = CascadeBackend(
        small,
        large,
        policy=policy,
        cost_ratio=COST_RATIO,
        stream_commit_tokens=commit,
        min_logprob=-1.0,
        time_large=0,  # background work would count as this client's wait
    )
    ttft, e2e, good = [], [], 0

    async def go():
        nonlocal good
        for cat, body in requests():
            prompt = prompt_text(body)
            cat_of[prompt] = cat
            current_category.set(cat)
            start, first, large_calls = clock.now, None, large.calls
            async for chunk in cascade.stream(body):
                if first is None and any(
                    (c.get("delta") or {}).get("content") for c in chunk.get("choices") or []
                ):
                    first = clock.now - start
            ttft.append(first)
            e2e.append(clock.now - start)
            good += large.calls > large_calls or small.is_good(prompt)

    asyncio.run(go())
    large_only = sum(approx_tokens(prompt_text(b)) + b["max_tokens"] for _, b in requests())
    st = cascade.cascade_stats()
    ttft.sort()
    e2e.sort()
    return {
        "cost": cascade.relative_cost() / large_only,
        "quality": good / N,
        "ttft50": statistics.median(ttft),
        "ttft99": ttft[int(0.99 * N)],
        "e2e50": statistics.median(e2e),
        "e2e99": e2e[int(0.99 * N)],
        "small_tried": st["small_tried"] / N,
        "aborted": st["stream_aborted"] / N,
    }


def main() -> None:
    print("# Streaming through the model cascade\n")
    print(
        f"{N} streamed requests, mix {MIX}, small-model quality {QUALITY}, small price "
        f"{COST_RATIO:.0%} of large. Posterior cascade unless noted; `commit N` relays the "
        "small stream once its first N tokens average a logprob of at least -1.0.\n"
    )
    print(
        "| setup | TTFT p50 ms | TTFT p99 ms | E2E p50 ms | E2E p99 ms | cost | quality "
        "| small tried | cut off early |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    rows = [("large only", "large", 0), ("buffered (judge whole reply)", "posterior", 0)]
    rows += [(f"commit {n}", "posterior", n) for n in (4, 8, 16, 32)]
    for name, policy, commit in rows:
        r = run(policy, commit)
        print(
            f"| {name} | {r['ttft50'] * 1e3:.0f} | {r['ttft99'] * 1e3:.0f} | "
            f"{r['e2e50'] * 1e3:.0f} | {r['e2e99'] * 1e3:.0f} | {r['cost']:.1%} | "
            f"{r['quality']:.1%} | {r['small_tried']:.1%} | {r['aborted']:.1%} |"
        )


if __name__ == "__main__":
    main()

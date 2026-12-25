"""Model cascade routing: small model first, escalate to large when unsure.

Mixed traffic where a cheap model handles some categories well (FAQ) and
others badly (math). Compares one-model baselines, the classic always-try
cascade (FrugalGPT style) and the posterior cascade that learns, per category,
whether trying the small model pays off. The acceptance check reads the small
reply's mean token logprob; ``verifier noise`` flips that check at random to
model an imperfect confidence signal.

Latency comes from the cost model (small model ~5x faster per token); cost is
in large-model token units with the small model at ``cost_ratio``.

Usage: python benchmarks/cascade_sweep.py > docs/results/model-cascade.md
"""

from __future__ import annotations

import asyncio
import random
import statistics

from posteriorcache.costmodel import CostModel
from posteriorcache.gateway.backends import MockBackend, approx_tokens, prompt_text
from posteriorcache.gateway.cascade import CascadeBackend, current_category, default_accept

# Share of prompts the small model answers well, and traffic mix.
QUALITY = {"faq": 0.95, "chat": 0.75, "code": 0.3, "math": 0.05}
MIX = {"faq": 0.4, "chat": 0.3, "code": 0.2, "math": 0.1}
N = 4000
POLICIES = ("large", "small", "cascade", "posterior")
SMALL_COST = CostModel(prefill_s_per_token=0.00002, decode_base_s=0.0016)
LARGE_COST = CostModel()


class Timed:
    """Wraps a mock backend and records the simulated latency of each call."""

    def __init__(self, backend: MockBackend):
        self.backend = backend
        self.seconds = 0.0

    async def complete(self, body):
        n_prompt = approx_tokens(prompt_text(body))
        n_out = int(body.get("max_tokens") or 32)
        c = self.backend.cost
        self.seconds += c.prefill_time(n_prompt) + n_out * c.decode_step_time(1, n_prompt)
        return await self.backend.complete(body)

    def stream(self, body):  # unused here
        return self.backend.stream(body)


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
            "logprobs": True,
        }


def run(policy: str, cost_ratio: float, noise: float) -> dict:
    cat_of = {}
    small = MockBackend(SMALL_COST, time_scale=0, quality=lambda p: QUALITY[cat_of[p]])
    large = MockBackend(LARGE_COST, time_scale=0)
    ts, tl = Timed(small), Timed(large)
    rng = random.Random(7)

    def accept(reply):
        ok = default_accept(reply)
        return (not ok) if rng.random() < noise else ok

    # No timing calls: their background work would count as this client's wait.
    cascade = CascadeBackend(
        ts, tl, policy=policy, cost_ratio=cost_ratio, accept=accept, time_large=0
    )
    latencies, good = [], 0

    async def go():
        nonlocal good
        for cat, body in requests():
            cat_of[prompt_text(body)] = cat
            current_category.set(cat)
            before = ts.seconds + tl.seconds
            large_calls = large.calls
            reply = await cascade.complete(body)
            latencies.append(ts.seconds + tl.seconds - before)
            from_large = large.calls > large_calls
            lp = reply["choices"][0]["logprobs"]["content"][0]["logprob"]
            good += from_large or lp > -1.0

    asyncio.run(go())
    st = cascade.cascade_stats()
    large_only = sum(  # what the same traffic costs on the large model alone
        approx_tokens(prompt_text(b)) + b["max_tokens"] for _, b in requests()
    )
    latencies.sort()
    return {
        "cost": cascade.relative_cost() / large_only,
        "quality": good / N,
        "p50": statistics.median(latencies),
        "p99": latencies[int(0.99 * N)],
        "small_tried": st["small_tried"] / N,
        "escalated": st["escalated"] / N,
        "acceptance": st["acceptance"],
    }


def main() -> None:
    print("# Model cascade routing\n")
    print(
        f"{N} requests, mix {MIX}, small-model quality per category {QUALITY}. "
        "Cost is relative to sending everything to the large model; quality is the "
        "share of answers that are good (large-model answers count as good).\n"
    )
    for cost_ratio, noise in ((0.1, 0.0), (0.3, 0.0), (0.5, 0.0), (0.3, 0.1)):
        print(f"## cost ratio {cost_ratio}, verifier noise {noise:.0%}\n")
        print("| policy | cost | quality | p50 latency s | p99 latency s | small tried | escalated |")
        print("|---|---|---|---|---|---|---|")
        for policy in POLICIES:
            r = run(policy, cost_ratio, noise)
            print(
                f"| {policy} | {r['cost']:.1%} | {r['quality']:.1%} | {r['p50']:.3f} | "
                f"{r['p99']:.3f} | {r['small_tried']:.1%} | {r['escalated']:.1%} |"
            )
            if policy == "posterior":
                acc = ", ".join(f"{c} {p:.2f}" for c, p in r["acceptance"].items())
        print(f"\nPosterior acceptance learned: {acc}.\n")


if __name__ == "__main__":
    main()

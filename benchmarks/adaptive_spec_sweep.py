"""Adaptive speculative decoding: a Beta posterior per category picks k.

Mixed traffic (code drafts well, creative writing badly) at rising load;
compares no speculation, fixed draft lengths, the posterior policy and an
oracle that knows the true acceptance rates.

Usage: python benchmarks/adaptive_spec_sweep.py > docs/results/adaptive-speculation.md
"""

from __future__ import annotations

import random

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import EngineStats, simulate
from posteriorcache.speculative import AdaptiveSpeculation, SpeculativeDecoding
from posteriorcache.workload import poisson_workload

ALPHA = {"code": 0.9, "chat": 0.65, "creative": 0.3}
RATES = (2, 10, 30, 60)
N = 600


def workload(rate: float):
    reqs = poisson_workload(N, rate, seed=0)
    rng = random.Random(1)
    for r in reqs:
        r.category = rng.choice(tuple(ALPHA))
    return reqs


def policies():
    yield "off", None
    for k in (2, 4, 8):
        yield f"fixed k={k}", SpeculativeDecoding(k=k, alpha_by_category=ALPHA, seed=0)
    yield "posterior", AdaptiveSpeculation(alpha_by_category=ALPHA, seed=0)
    yield "oracle", AdaptiveSpeculation(alpha_by_category=ALPHA, policy="oracle", seed=0)


def main() -> None:
    cost = CostModel()
    print("# Adaptive speculative decoding\n")
    print(
        f"{N} requests per load, continuous batching (max batch 128), 7B cost model, "
        "draft step = 8% of a target step. Each request is code / chat / creative with "
        f"true per-token acceptance {ALPHA['code']} / {ALPHA['chat']} / {ALPHA['creative']}. "
        "`posterior` starts from a Beta(1,1) prior per category, updates it from every "
        "verify step, and each iteration picks k in 0..8 that maximises expected tokens/s "
        "for the batch's category mix; `oracle` knows the true rates.\n"
    )
    print("| load (req/s) | policy | tok/s | TPOT p50 (ms) | E2E p99 (s) | tokens/step | k used |")
    print("|---|---|---|---|---|---|---|")
    learned = {}
    for rate in RATES:
        reqs = workload(rate)
        for name, spec in policies():
            stats = EngineStats()
            out = simulate(reqs, ContinuousBatcher(128), cost, stats=stats, speculative=spec)
            s = summarize(out, cost, stats)
            acc = f"{stats.mean_accepted_len:.2f}" if spec else "1.00"
            if isinstance(spec, AdaptiveSpeculation):
                total = sum(spec.k_hist.values())
                top = sorted(spec.k_hist.items(), key=lambda kv: -kv[1])[:2]
                used = ", ".join(f"k={k} {n / total:.0%}" for k, n in top)
                if spec.policy == "posterior":
                    learned[rate] = {c: spec.alpha_estimate(c) for c in ALPHA}
            else:
                used = "-" if spec is None else f"k={spec.k}"
            print(
                f"| {rate} | {name} | {s.throughput_tok_s:,.0f} | {s.tpot_p50_s * 1000:.2f} "
                f"| {s.e2e_p99_s:.2f} | {acc} | {used} |"
            )
    print("\n## Learned acceptance (posterior mean after the run)\n")
    print("| load (req/s) | " + " | ".join(ALPHA) + " |")
    print("|---" * (len(ALPHA) + 1) + "|")
    print("| true | " + " | ".join(f"{a:.2f}" for a in ALPHA.values()) + " |")
    for rate, est in learned.items():
        print(f"| {rate} | " + " | ".join(f"{est[c]:.2f}" for c in ALPHA) + " |")


if __name__ == "__main__":
    main()

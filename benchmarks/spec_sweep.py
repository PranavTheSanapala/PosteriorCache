"""Speculative decoding: analytic speedup map and simulated serving impact.

Usage: python benchmarks/spec_sweep.py > docs/results/speculative-decoding.md
"""

from __future__ import annotations

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import EngineStats, simulate
from posteriorcache.speculative import SpeculativeDecoding, best_k
from posteriorcache.workload import poisson_workload

BATCHES = (1, 8, 32, 128, 256)
CONTEXTS = (128, 1000, 8000, 32000)


def main() -> None:
    cost = CostModel()
    print("# Speculative decoding\n")
    print("Draft k=4 tokens per step, draft step = 8% of a target step, 7B cost model.\n")

    print("## Decode speedup by batch size and context length (alpha = 0.7)\n")
    print("| context \\ batch | " + " | ".join(str(b) for b in BATCHES) + " |")
    print("|---" * (len(BATCHES) + 1) + "|")
    spec = SpeculativeDecoding(k=4, alpha=0.7)
    for ctx in CONTEXTS:
        cells = [f"{spec.speedup(cost, b, b * ctx):.2f}x" for b in BATCHES]
        print(f"| {ctx:,} | " + " | ".join(cells) + " |")

    print("\n## Best draft length k (1K context; k=0 means turn speculation off)\n")
    print("| alpha \\ batch | " + " | ".join(str(b) for b in BATCHES) + " |")
    print("|---" * (len(BATCHES) + 1) + "|")
    for alpha in (0.5, 0.7, 0.9):
        cells = []
        for b in BATCHES:
            k, gain = best_k(alpha, cost, b, b * 1000)
            cells.append(f"k={k} ({gain:.2f}x)")
        print(f"| {alpha} | " + " | ".join(cells) + " |")

    print("\n## Simulated serving (600 requests, continuous batching, max batch 64)\n")
    print("| load (req/s) | spec | tok/s | TPOT p50 (ms) | E2E p99 (s) | accepted/step |")
    print("|---|---|---|---|---|---|")
    for rate in (2, 10, 30):
        reqs = poisson_workload(600, rate, seed=0)
        for k in (0, 4):
            stats = EngineStats()
            sp = SpeculativeDecoding(k=k, alpha=0.7) if k else None
            out = simulate(reqs, ContinuousBatcher(64), cost, stats=stats, speculative=sp)
            s = summarize(out, cost, stats)
            label = f"k={k}" if k else "off"
            acc = f"{stats.mean_accepted_len:.2f}" if k else "1.00"
            print(
                f"| {rate} | {label} | {s.throughput_tok_s:,.0f} | {s.tpot_p50_s * 1000:.2f} "
                f"| {s.e2e_p99_s:.2f} | {acc} |"
            )


if __name__ == "__main__":
    main()

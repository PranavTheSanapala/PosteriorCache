"""Sweep cache policies across prefix skew and one-off traffic.

Usage: python benchmarks/policy_sweep.py > docs/results/policy-sweep.md
"""

from __future__ import annotations

import itertools

from posteriorcache.cache import LFUPrefixCache, LRUPrefixCache, PosteriorAdmissionCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import poisson_workload

CAPACITY = 4096  # 4 of the 32 prefixes fit
POLICIES = {
    "LRU": lambda: LRUPrefixCache(CAPACITY),
    "LFU": lambda: LFUPrefixCache(CAPACITY),
    "LRU+posterior": lambda: PosteriorAdmissionCache(LRUPrefixCache(CAPACITY), horizon=30),
    "LFU+posterior": lambda: PosteriorAdmissionCache(LFUPrefixCache(CAPACITY), horizon=30),
}


def main() -> None:
    cost = CostModel()
    print("# Cache policy sweep\n")
    print(
        "1,500 requests at 3 req/s, 32 shared 1K-token prefixes, cache holds 4 of them."
        " Cells: cache hit % of prompt tokens / p99 TTFT (ms).\n"
    )
    names = list(POLICIES)
    print("| Zipf skew | one-off % | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for zipf, one_off in itertools.product((0.6, 1.1, 1.6), (0.0, 0.3, 0.6)):
        reqs = poisson_workload(
            1500, 3.0, n_prefixes=32, zipf_s=zipf, prefix_len=1024,
            one_off_frac=one_off, seed=11,
        )
        cells = []
        for make in POLICIES.values():
            s = summarize(simulate(reqs, ContinuousBatcher(64), cost, make()), cost)
            cells.append(f"{s.cache_hit_rate * 100:.1f} / {s.ttft_p99_s * 1000:,.0f}")
        print(f"| {zipf} | {one_off * 100:.0f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

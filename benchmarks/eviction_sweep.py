"""Compare recency/frequency eviction with per-category posterior eviction.

Same grid as benchmarks/policy_sweep.py (Zipf skew x one-off share), adding
PosteriorEvictionCache, which evicts the entry least likely to be hit again
within the horizon given its key history, its category's reuse rate and its
category's reuse gap.

Usage: python benchmarks/eviction_sweep.py > docs/results/posterior-eviction.md
"""

from __future__ import annotations

import copy
import itertools

from posteriorcache.cache import (
    LFUPrefixCache,
    LRUPrefixCache,
    PosteriorAdmissionCache,
    PosteriorEvictionCache,
)
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import poisson_workload

CAPACITY = 4096  # 4 of the 32 prefixes fit
HORIZON = 30.0
POLICIES = {
    "LRU": lambda: LRUPrefixCache(CAPACITY),
    "LFU": lambda: LFUPrefixCache(CAPACITY),
    "LRU+admit": lambda: PosteriorAdmissionCache(LRUPrefixCache(CAPACITY), horizon=HORIZON),
    "Posterior evict": lambda: PosteriorEvictionCache(CAPACITY, horizon=HORIZON),
    "Posterior evict+admit": lambda: PosteriorAdmissionCache(
        PosteriorEvictionCache(CAPACITY, horizon=HORIZON), horizon=HORIZON
    ),
}


def drifting_workload(zipf: float, one_off: float, phases: int = 3) -> list:
    """Popularity drift: every 500 requests a new set of 32 prefixes takes over."""
    reqs, start = [], 0.0
    for phase in range(phases):
        part = poisson_workload(
            500, 3.0, n_prefixes=32, zipf_s=zipf, prefix_len=1024,
            one_off_frac=one_off, seed=11 + phase,
        )
        for r in part:
            r = copy.copy(r)
            r.id = len(reqs)
            r.arrival_time += start
            r.prefix_id += 100_000 * phase
            reqs.append(r)
        start = reqs[-1].arrival_time + 0.1
    return reqs


def row(label: str, reqs: list, cost: CostModel) -> str:
    cells = []
    for make in POLICIES.values():
        s = summarize(simulate(reqs, ContinuousBatcher(64), cost, make()), cost)
        cells.append(f"{s.cache_hit_rate * 100:.1f} / {s.ttft_p99_s * 1000:,.0f}")
    return f"| {label} | " + " | ".join(cells) + " |"


def main() -> None:
    cost = CostModel()
    print("# Posterior (workload-aware) eviction sweep\n")
    print(
        "1,500 requests at 3 req/s, 32 shared 1K-token prefixes, cache holds 4 of them,"
        f" reuse horizon {HORIZON:.0f} s. Cells: cache hit % of prompt tokens / p99 TTFT (ms).\n"
    )
    names = list(POLICIES)
    print("| Zipf skew | one-off % | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for zipf, one_off in itertools.product((0.6, 1.1, 1.6), (0.0, 0.3, 0.6)):
        reqs = poisson_workload(
            1500, 3.0, n_prefixes=32, zipf_s=zipf, prefix_len=1024,
            one_off_frac=one_off, seed=11,
        )
        print(row(f"{zipf} | {one_off * 100:.0f}", reqs, cost))

    print("\n## Popularity drift\n")
    print(
        "Three phases of 500 requests; each phase draws from a fresh set of 32 prefixes,"
        " so old favourites stop being requested. Same cells as above.\n"
    )
    print("| Zipf skew | one-off % | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for zipf, one_off in itertools.product((1.1, 1.6), (0.0, 0.3)):
        print(row(f"{zipf} | {one_off * 100:.0f}", drifting_workload(zipf, one_off), cost))


if __name__ == "__main__":
    main()

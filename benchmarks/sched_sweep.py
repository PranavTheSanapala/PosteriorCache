"""SJF and SLO-aware scheduling vs. FCFS and longest-prefix-match across load.

Usage: python benchmarks/sched_sweep.py > docs/results/sjf-slo-scheduling.md
"""

from __future__ import annotations

from posteriorcache.cache import LRUPrefixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import slo_attainment, summarize
from posteriorcache.schedulers import (
    ContinuousBatcher,
    LongestPrefixBatcher,
    OutputLengthPredictor,
    ShortestJobFirstBatcher,
    SLOAwareBatcher,
)
from posteriorcache.simulator import simulate
from posteriorcache.workload import poisson_workload

RATES = (4, 8, 12, 16)
SLO_S = 2.0
CACHE = 4096
BATCH = 64


def policies():
    def lru():
        return LRUPrefixCache(CACHE)

    def with_cache(make):
        cache = lru()
        return make(cache), cache

    return {
        "fcfs": lambda: with_cache(lambda c: ContinuousBatcher(BATCH)),
        "lpm": lambda: with_cache(lambda c: LongestPrefixBatcher(c, BATCH, max_wait_s=10)),
        "sjf (learned)": lambda: with_cache(
            lambda c: ShortestJobFirstBatcher(BATCH, cache=c, max_wait_s=10)
        ),
        "sjf (oracle)": lambda: with_cache(
            lambda c: ShortestJobFirstBatcher(
                BATCH, cache=c, predictor=OutputLengthPredictor("oracle"), max_wait_s=10
            )
        ),
        "slo-edf": lambda: with_cache(lambda c: SLOAwareBatcher(BATCH, ttft_slo_s=SLO_S)),
    }


def main() -> None:
    cost = CostModel()
    print("# Shortest-job-first and SLO-aware scheduling\n")
    print(
        f"600 Poisson requests, 8 Zipf-shared 1K-token prefixes, LRU cache {CACHE} tokens, "
        f"max batch {BATCH}, 7B cost model. TTFT SLO = {SLO_S:.0f} s; "
        "`SLO %` = share of requests whose first token arrived within it.\n"
    )
    for rate in RATES:
        reqs = poisson_workload(600, rate, prefix_len=1024, seed=0)
        print(f"## {rate} req/s\n")
        print("| policy | SLO % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (s) | tok/s | hit % |")
        print("|---|---|---|---|---|---|---|")
        for name, make in policies().items():
            sched, cache = make()
            out = simulate(reqs, sched, cost, cache)
            s = summarize(out, cost)
            print(
                f"| {name} | {slo_attainment(out, SLO_S) * 100:.1f} | "
                f"{s.ttft_p50_s * 1000:,.0f} | {s.ttft_p99_s * 1000:,.0f} | "
                f"{s.e2e_p50_s:.2f} | {s.throughput_tok_s:,.0f} | {s.cache_hit_rate * 100:.1f} |"
            )
        print()


if __name__ == "__main__":
    main()

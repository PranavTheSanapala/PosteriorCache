"""Latency, throughput and cost metrics for completed requests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .costmodel import CostModel
from .workload import Request


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, ``p`` in [0, 100]."""
    if not values:
        return math.nan
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


@dataclass(frozen=True)
class Summary:
    n: int
    makespan_s: float
    throughput_tok_s: float
    ttft_p50_s: float
    ttft_p99_s: float
    tpot_p50_s: float
    e2e_p50_s: float
    e2e_p99_s: float
    prefix_hit_rate: float
    dollars_per_million_tokens: float

    def as_row(self) -> dict[str, float]:
        return {
            "tok/s": self.throughput_tok_s,
            "TTFT p50 (ms)": self.ttft_p50_s * 1000,
            "TTFT p99 (ms)": self.ttft_p99_s * 1000,
            "TPOT p50 (ms)": self.tpot_p50_s * 1000,
            "E2E p99 (s)": self.e2e_p99_s,
            "prefix hit %": self.prefix_hit_rate * 100,
            "$/1M tok": self.dollars_per_million_tokens,
        }


def summarize(requests: Sequence[Request], cost: CostModel) -> Summary:
    done = [r for r in requests if r.finish_time is not None]
    if not done:
        raise ValueError("no completed requests to summarize")

    start = min(r.arrival_time for r in done)
    end = max(r.finish_time for r in done)
    makespan = end - start
    out_tokens = sum(r.output_len for r in done)

    ttft = [r.first_token_time - r.arrival_time for r in done]
    e2e = [r.finish_time - r.arrival_time for r in done]
    tpot = [
        (r.finish_time - r.first_token_time) / (r.output_len - 1)
        for r in done
        if r.output_len > 1
    ]
    prefix_tokens = sum(r.prefix_len for r in done)
    cached = sum(r.cached_tokens for r in done)

    return Summary(
        n=len(done),
        makespan_s=makespan,
        throughput_tok_s=out_tokens / makespan if makespan > 0 else math.inf,
        ttft_p50_s=percentile(ttft, 50),
        ttft_p99_s=percentile(ttft, 99),
        tpot_p50_s=percentile(tpot, 50),
        e2e_p50_s=percentile(e2e, 50),
        e2e_p99_s=percentile(e2e, 99),
        prefix_hit_rate=cached / prefix_tokens if prefix_tokens else 0.0,
        dollars_per_million_tokens=cost.dollars(makespan) / out_tokens * 1e6,
    )

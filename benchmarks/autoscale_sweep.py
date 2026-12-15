"""Autoscaling policies vs. static fleets on a diurnal load curve.

Usage: python benchmarks/autoscale_sweep.py > docs/results/autoscaling.md
"""

from __future__ import annotations

import math

from posteriorcache.autoscale import (
    PredictivePolicy,
    ReactivePolicy,
    StaticPolicy,
    diurnal_rate,
    nonhomogeneous_workload,
    simulate_autoscaled,
)
from posteriorcache.costmodel import CostModel
from posteriorcache.disagg import simulate_colocated
from posteriorcache.metrics import slo_attainment
from posteriorcache.workload import poisson_workload

TTFT_SLO_S = 2.0
TPOT_SLO_S = 0.05
BASE, PEAK, PERIOD = 4.0, 48.0, 1800.0
SHAPE = dict(prefix_len=512, suffix_mean=128, output_mean=128)


def replica_capacity(cost: CostModel, target: float = 0.99) -> float:
    """Highest req/s (0.5 steps) one replica serves with >= target SLO attainment."""
    best = 0.5
    rate = 0.5
    while rate < 64:
        reqs = poisson_workload(400, rate, seed=11, **SHAPE)
        res = simulate_colocated(reqs, 1, cost)
        if slo_attainment(res.requests, TTFT_SLO_S, TPOT_SLO_S) < target:
            break
        best = rate
        rate += 0.5
    return best


def main() -> None:
    cost = CostModel()
    cap = capacity = replica_capacity(cost)
    rf = diurnal_rate(BASE, PEAK, PERIOD)
    reqs = nonhomogeneous_workload(rf, PERIOD, PEAK, seed=5, **SHAPE)
    mean_rate = len(reqs) / PERIOD
    n_peak = math.ceil(PEAK / cap)
    n_mean = math.ceil(mean_rate / cap)

    print("# Autoscaling under diurnal load\n")
    print(
        f"7B cost model, ${cost.gpu_dollars_per_hour:.2f}/GPU-hour. Load follows a raised cosine from "
        f"{BASE:g} to {PEAK:g} req/s and back over {PERIOD / 60:.0f} minutes ({len(reqs)} chat "
        f"requests, 0.6K in / 128 out). One replica sustains {capacity:g} req/s at 99% SLO "
        f"attainment (TTFT <= {TTFT_SLO_S:g} s, TPOT <= {TPOT_SLO_S * 1000:.0f} ms). Policies decide every "
        "10 s from the last 30 s of arrivals; scale-down waits 60 s.\n"
    )
    print(
        "| cold start | policy | GPU-hours | vs. peak fleet | peak replicas | TTFT p50 (ms) | "
        "TTFT p99 (ms) | SLO attainment | $/1M tok |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    peak_hours = None
    for cold in (5.0, 30.0, 120.0):
        policies = [
            (f"static x{n_peak} (peak)", StaticPolicy(n_peak), n_peak),
            (f"static x{n_mean} (mean)", StaticPolicy(n_mean), n_mean),
            ("reactive, 80% util", ReactivePolicy(cap, 0.8), 1),
            ("reactive, 60% util", ReactivePolicy(cap, 0.6), 1),
            (
                "predictive (oracle forecast), 80% util",
                PredictivePolicy(cap, 0.8, forecast=rf, lookahead_s=cold + 30),
                1,
            ),
        ]
        for label, policy, init in policies:
            res = simulate_autoscaled(
                reqs, policy, cost, cold_start_s=cold, initial_replicas=init, name=label
            )
            if peak_hours is None:
                peak_hours = res.replica_hours
            print(
                f"| {cold:g} s | {label} | {res.replica_hours:.2f} | "
                f"{res.replica_hours / peak_hours:.0%} | {res.peak_replicas} | "
                f"{res.ttft_p50_s * 1000:.0f} | {res.ttft_p99_s * 1000:.0f} | "
                f"{res.slo_attainment(TTFT_SLO_S, TPOT_SLO_S):.1%} | "
                f"{res.dollars_per_million_tokens:.2f} |"
            )


if __name__ == "__main__":
    main()

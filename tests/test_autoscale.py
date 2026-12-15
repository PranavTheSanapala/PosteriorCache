import math

import pytest

from posteriorcache.autoscale import (
    PredictivePolicy,
    ReactivePolicy,
    StaticPolicy,
    diurnal_rate,
    nonhomogeneous_workload,
    simulate_autoscaled,
)
from posteriorcache.workload import poisson_workload


def test_diurnal_rate_shape():
    rf = diurnal_rate(2, 10, 100)
    assert rf(0) == pytest.approx(2)
    assert rf(50) == pytest.approx(10)
    assert rf(100) == pytest.approx(2)
    with pytest.raises(ValueError):
        diurnal_rate(5, 1, 100)


def test_thinning_follows_rate_curve():
    rf = diurnal_rate(1, 20, 400)
    reqs = nonhomogeneous_workload(rf, 400, 20, seed=1)
    assert [r.id for r in reqs] == list(range(len(reqs)))
    assert all(r.arrival_time < 400 for r in reqs)
    edges = sum(1 for r in reqs if r.arrival_time < 50 or r.arrival_time >= 350)
    middle = sum(1 for r in reqs if 150 <= r.arrival_time < 250)
    assert middle > 3 * edges
    # Expected count = integral of the rate = mean rate * duration.
    assert len(reqs) == pytest.approx(10.5 * 400, rel=0.1)


def test_reactive_policy_targets_utilization_and_cools_down():
    p = ReactivePolicy(replica_rate=4, target_util=0.5, scale_down_cooldown_s=30)
    assert p.desired(0, 7.9, 1) == 4  # ceil(7.9 / 2)
    assert p.desired(10, 1.0, 4) == 4  # below target, cooldown not elapsed
    assert p.desired(30, 1.0, 4) == 4
    assert p.desired(40, 1.0, 4) == 1
    assert p.desired(50, 100.0, 1) == 50
    assert ReactivePolicy(replica_rate=1, max_replicas=3).desired(0, 99, 1) == 3


def test_predictive_policy_scales_ahead_of_the_ramp():
    rf = diurnal_rate(1, 20, 200)
    pred = PredictivePolicy(replica_rate=4, target_util=1.0, forecast=rf, lookahead_s=40)
    react = ReactivePolicy(replica_rate=4, target_util=1.0)
    assert pred.desired(20, rf(20), 1) > react.desired(20, rf(20), 1)


def test_static_fleet_matches_round_robin_cost():
    reqs = poisson_workload(200, 4.0, seed=2)
    res = simulate_autoscaled(reqs, StaticPolicy(2), initial_replicas=2)
    assert len(res.requests) == 200
    assert all(r.finish_time is not None for r in res.requests)
    assert res.peak_replicas == 2
    assert all(n == 2 and ready == 2 for _, n, ready in res.timeline)
    assert res.replica_seconds >= 2 * reqs[-1].arrival_time
    assert res.dollars == pytest.approx(res.replica_seconds * 2.0 / 3600)


def test_cold_start_delays_requests_routed_to_starting_replicas():
    reqs = poisson_workload(100, 20.0, seed=3)
    # Start with one replica, immediately want three that take 60 s to start:
    # requests keep flowing to the warm one, so nothing waits 60 s.
    res = simulate_autoscaled(reqs, StaticPolicy(3), cold_start_s=60)
    assert res.timeline[0][1:] == (3, 1)
    assert res.ttft_p99_s < 60
    # A cancelled-before-ready replica is still billed for its start time.
    assert res.replica_seconds > reqs[-1].arrival_time


def test_reactive_scaling_cheaper_than_peak_provisioning():
    rf = diurnal_rate(1, 12, 600)
    reqs = nonhomogeneous_workload(
        rf, 600, 12, seed=4, prefix_len=256, suffix_mean=64, output_mean=64
    )
    peak = simulate_autoscaled(reqs, StaticPolicy(6), initial_replicas=6)
    auto = simulate_autoscaled(
        reqs, ReactivePolicy(replica_rate=4, target_util=0.7), cold_start_s=10
    )
    assert auto.replica_seconds < 0.8 * peak.replica_seconds
    assert auto.peak_replicas >= 3
    assert auto.slo_attainment(2.0) > 0.95
    assert not math.isnan(auto.dollars_per_million_tokens)


def test_requires_requests_and_initial_replica():
    with pytest.raises(ValueError):
        simulate_autoscaled([], StaticPolicy(1))
    with pytest.raises(ValueError):
        simulate_autoscaled(poisson_workload(5, 1.0), StaticPolicy(1), initial_replicas=0)

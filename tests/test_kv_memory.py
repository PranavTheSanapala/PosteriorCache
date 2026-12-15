import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import EngineStats, simulate
from posteriorcache.workload import Request, poisson_workload


def test_ample_memory_matches_unlimited():
    reqs = poisson_workload(200, rate=4, seed=1)
    a = simulate(reqs, ContinuousBatcher(32))
    b = simulate(reqs, ContinuousBatcher(32), kv_capacity_tokens=10**9)
    assert [r.finish_time for r in a] == [r.finish_time for r in b]


def test_tight_memory_preempts_but_everything_completes():
    reqs = poisson_workload(300, rate=8, prefix_len=256, output_mean=256, seed=2)
    stats = EngineStats()
    out = simulate(reqs, ContinuousBatcher(64), kv_capacity_tokens=8192, stats=stats)
    assert stats.preemptions > 0
    assert stats.peak_kv_tokens <= 8192
    assert all(r.finish_time is not None and r.generated == r.output_len for r in out)
    assert any(r.preemptions for r in out)


def test_preemption_costs_recompute_time():
    reqs = poisson_workload(300, rate=8, prefix_len=256, output_mean=256, seed=2)
    cm = CostModel()
    roomy = summarize(simulate(reqs, ContinuousBatcher(64), cm, kv_capacity_tokens=10**9), cm)
    tight = summarize(simulate(reqs, ContinuousBatcher(64), cm, kv_capacity_tokens=8192), cm)
    assert tight.e2e_p99_s > roomy.e2e_p99_s


def test_preempted_request_keeps_first_token_time():
    reqs = [Request(i, 0.0, 0, 64, 0, 200) for i in range(4)]
    out = simulate(reqs, ContinuousBatcher(8), kv_capacity_tokens=512, block_size=16)
    preempted = [r for r in out if r.preemptions]
    assert preempted
    for r in preempted:
        assert r.first_token_time < r.finish_time


def test_request_larger_than_memory_raises():
    with pytest.raises(ValueError):
        simulate([Request(0, 0.0, 0, 1000, 0, 5)], ContinuousBatcher(), kv_capacity_tokens=256)

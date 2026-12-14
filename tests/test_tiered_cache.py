import pytest

from posteriorcache.cache import RadixCache, TwoTierCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, session_workload


def req(i, tokens):
    return Request(i, 0.0, 0, 0, len(tokens), 1, prompt_tokens=tuple(tokens))


def test_cpu_hit_is_promoted_and_charged():
    c = TwoTierCache(RadixCache(10), RadixCache(1000), load_s_per_token=0.001)
    c.insert(req(0, range(100)), 0)  # too big for GPU (10), kept 10 there + 100 on CPU
    assert c.lookup(req(1, range(100)), 1) == 100
    assert c.load_seconds(req(1, range(100))) == pytest.approx(0.09)
    assert c.load_seconds(req(1, range(100))) == 0  # charged once


def test_gpu_hit_has_no_load_cost():
    c = TwoTierCache(RadixCache(1000), RadixCache(1000))
    c.insert(req(0, range(50)), 0)
    assert c.lookup(req(1, range(50)), 1) == 50
    assert c.load_seconds(req(1, range(50))) == 0


def test_dram_tier_improves_ttft_over_gpu_only():
    reqs = session_workload(300, 1.0, seed=0)
    cm = CostModel()
    gpu_only = summarize(simulate(reqs, ContinuousBatcher(64), cm, RadixCache(8192)), cm)
    tiered = summarize(
        simulate(reqs, ContinuousBatcher(64), cm, TwoTierCache(RadixCache(8192), RadixCache(262144))),
        cm,
    )
    assert tiered.cache_hit_rate > gpu_only.cache_hit_rate + 0.2
    assert tiered.ttft_p99_s < gpu_only.ttft_p99_s

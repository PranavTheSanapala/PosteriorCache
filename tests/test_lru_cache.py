import pytest

from posteriorcache.cache import LRUPrefixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, poisson_workload


def req(pid, plen=100):
    return Request(0, 0.0, pid, plen, 10, 10)


def test_miss_then_hit():
    c = LRUPrefixCache(1000)
    assert c.lookup(req(1), 0) == 0
    c.insert(req(1), 0)
    assert c.lookup(req(1), 1) == 100
    assert (c.hits, c.misses) == (1, 1)
    assert c.hit_rate == 0.5


def test_evicts_least_recently_used():
    c = LRUPrefixCache(250)
    c.insert(req(1), 0)
    c.insert(req(2), 0)
    c.lookup(req(1), 1)  # 1 is now most recent
    c.insert(req(3), 2)
    assert 1 in c and 3 in c and 2 not in c
    assert c.evictions == 1
    assert c.used_tokens == 200


def test_oversized_prefix_not_cached():
    c = LRUPrefixCache(50)
    c.insert(req(1, plen=100), 0)
    assert len(c) == 0


def test_reinsert_does_not_double_count():
    c = LRUPrefixCache(1000)
    c.insert(req(1), 0)
    c.insert(req(1), 1)
    assert c.used_tokens == 100


def test_negative_capacity_rejected():
    with pytest.raises(ValueError):
        LRUPrefixCache(-1)


def test_prefix_cache_cuts_ttft_and_cost():
    reqs = poisson_workload(400, rate=30, n_prefixes=4, prefix_len=1024, seed=5)
    cm = CostModel()
    base = summarize(simulate(reqs, ContinuousBatcher(32), cm), cm)
    cached = summarize(simulate(reqs, ContinuousBatcher(32), cm, LRUPrefixCache(8 * 1024)), cm)
    assert cached.prefix_hit_rate > 0.9
    assert cached.ttft_p50_s < base.ttft_p50_s
    assert cached.dollars_per_million_tokens <= base.dollars_per_million_tokens

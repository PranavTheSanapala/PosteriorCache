from collections import deque

from posteriorcache.cache import LRUPrefixCache, RadixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import (
    ContinuousBatcher,
    LongestPrefixBatcher,
    cached_prefix_len,
)
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, session_workload


def tok_req(i, tokens, arrival=0.0):
    return Request(i, arrival, 0, 0, len(tokens), 1, prompt_tokens=tuple(tokens))


def test_admits_longest_cached_prefix_first():
    cache = RadixCache(1000)
    cache.insert_tokens(range(50), now=0)
    q = deque([tok_req(0, [9] * 60), tok_req(1, list(range(50)) + [1]), tok_req(2, [8] * 60)])
    sched = LongestPrefixBatcher(cache, max_batch=1)
    assert [r.id for r in sched.admit(q, [])] == [1]
    assert [r.id for r in q] == [0, 2]  # FCFS among the rest


def test_starving_requests_jump_the_line():
    cache = RadixCache(1000)
    cache.insert_tokens(range(50), now=0)
    q = deque([tok_req(0, [9] * 60, arrival=0.0), tok_req(1, list(range(50)) + [1], arrival=9.0)])
    sched = LongestPrefixBatcher(cache, max_batch=1, max_wait_s=2.0)
    sched.now = 10.0
    assert [r.id for r in sched.admit(q, [])] == [0]


def test_cached_prefix_len_for_whole_prefix_caches():
    lru = LRUPrefixCache(1000)
    r = Request(0, 0.0, 3, 100, 5, 1)
    assert cached_prefix_len(lru, r) == 0
    lru.insert(r, 0)
    assert cached_prefix_len(lru, r) == 100
    assert cached_prefix_len(None, r) == 0


def test_lpm_completes_workload_and_does_not_hurt_hit_rate():
    reqs = session_workload(150, 2.0, seed=2)
    cm = CostModel()
    fcfs = summarize(simulate(reqs, ContinuousBatcher(16), cm, RadixCache(8192)), cm)
    cache = RadixCache(8192)
    lpm_out = simulate(reqs, LongestPrefixBatcher(cache, max_batch=16), cm, cache)
    assert all(r.finish_time is not None for r in lpm_out)
    assert summarize(lpm_out, cm).cache_hit_rate >= fcfs.cache_hit_rate

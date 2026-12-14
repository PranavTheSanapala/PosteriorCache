from posteriorcache.cache import LFUPrefixCache
from posteriorcache.workload import Request


def req(pid):
    return Request(0, 0.0, pid, 100, 1, 1)


def test_evicts_least_frequent():
    c = LFUPrefixCache(200)
    for pid in (1, 1, 1, 2):
        c.lookup(req(pid), 0)
        c.insert(req(pid), 0)
    c.lookup(req(3), 0)
    c.insert(req(3), 0)
    assert 1 in c and 3 in c and 2 not in c


def test_frequency_ties_break_by_recency():
    c = LFUPrefixCache(200)
    for pid in (1, 2):
        c.lookup(req(pid), 0)
        c.insert(req(pid), 0)
    c.lookup(req(3), 0)
    c.insert(req(3), 0)
    assert 1 not in c and 2 in c and 3 in c


def test_hit_returns_prefix_len():
    c = LFUPrefixCache(200)
    assert c.lookup(req(1), 0) == 0
    c.insert(req(1), 0)
    assert c.lookup(req(1), 0) == 100

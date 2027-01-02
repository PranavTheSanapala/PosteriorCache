from softmaxx.gateway.response_cache import ResponseCache


def resp(i: int) -> dict:
    return {"id": f"r{i}", "choices": []}


def test_global_lru_lets_one_owner_flush_others():
    cache = ResponseCache(max_entries=4)
    cache.put("a1", resp(1), owner="a")
    cache.put("a2", resp(2), owner="a")
    for i in range(4):
        cache.put(f"noisy{i}", resp(i), owner="noisy")
    assert cache.get("a1") is None and cache.get("a2") is None
    assert cache.owner_entries() == {"noisy": 4}


def test_fair_share_evicts_from_largest_owner():
    cache = ResponseCache(max_entries=4, fair_share=True)
    cache.put("a1", resp(1), owner="a")
    cache.put("a2", resp(2), owner="a")
    for i in range(10):
        cache.put(f"noisy{i}", resp(i), owner="noisy")
    assert cache.get("a1") is not None and cache.get("a2") is not None
    assert cache.owner_entries() == {"a": 2, "noisy": 2}
    # The noisy owner keeps its most recent entries.
    assert cache.get("noisy9") is not None and cache.get("noisy0") is None
    assert cache.stats()["evicted"] == 8


def test_fair_share_tie_evicts_oldest():
    cache = ResponseCache(max_entries=2, fair_share=True)
    cache.put("a1", resp(1), owner="a")
    cache.put("b1", resp(2), owner="b")
    cache.get("a1")  # a1 is now more recent than b1
    cache.put("c1", resp(3), owner="c")
    assert cache.get("b1") is None
    assert set(cache.owner_entries()) == {"a", "c"}


def test_reput_and_ttl_keep_owner_index_consistent():
    now = [0.0]
    cache = ResponseCache(max_entries=10, ttl_s=5, clock=lambda: now[0])
    cache.put("k", resp(1), owner="a")
    cache.put("k", resp(2), owner="b")
    assert cache.owner_entries() == {"b": 1}
    now[0] = 10.0
    assert cache.get("k") is None
    assert cache.owner_entries() == {} and len(cache) == 0


def test_stats_count_the_questions_remembered():
    """The largest table of a small cache, and how the soak test knows that it is full."""
    now = [0.0]
    cache = ResponseCache(max_entries=2, horizon=10, clock=lambda: now[0])
    for i in range(50):
        now[0] = 20.0 * i
        cache.get(f"q{i}")
    assert cache.stats()["reuse_records"] == 20

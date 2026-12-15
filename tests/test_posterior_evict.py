import pytest

from posteriorcache.cache import PosteriorEvictionCache, ReuseModel
from posteriorcache.workload import Request


def req(i, pid, cat, t, plen=100):
    return Request(id=i, arrival_time=t, suffix_len=10, output_len=4,
                   prefix_id=pid, prefix_len=plen, category=cat)


def test_mean_gap_tracks_successful_reuses():
    m = ReuseModel(horizon=10)
    assert m.mean_gap("chat") == 5  # default: half the horizon
    for t in (0, 2, 6):
        m.observe("a", "chat", t)
    assert m.mean_gap("chat") == pytest.approx(3.0)
    m.observe("a", "chat", 40)  # gap 34 > horizon: a failure, not a gap
    assert m.mean_gap("chat") == pytest.approx(3.0)


def test_hit_and_miss_accounting():
    c = PosteriorEvictionCache(1000)
    r = req(0, 1, "chat", 0)
    assert c.lookup(r, 0) == 0
    c.insert(r, 0)
    assert c.lookup(req(1, 1, "chat", 1), 1) == 100
    assert c.hits == 1 and c.misses == 1 and c.hit_rate == 0.5


def test_evicts_one_off_category_before_reused_category():
    c = PosteriorEvictionCache(200, horizon=30)
    t, i = 0.0, 0
    # Teach the model: "chat" prefix 1 comes back, "batch" prefixes never do.
    for step in range(20):
        for r in (req(i, 1, "chat", t), req(i + 1, 1000 + step, "batch", t + 0.5)):
            if not c.lookup(r, r.arrival_time):
                c.insert(r, r.arrival_time)
        i, t = i + 2, t + 2
    assert 1 in c  # LRU would also keep it here; now make it the oldest entry
    c.insert(req(i, 5000, "batch", t), t)
    c.insert(req(i + 1, 5001, "batch", t + 0.1), t + 0.1)
    assert 1 in c and c.evictions > 0
    assert c.model.categories["batch"].mean < c.model.categories["chat"].mean


def test_score_decays_with_idle_time():
    c = PosteriorEvictionCache(1000, horizon=30)
    for k, t in enumerate((0, 1, 2, 3)):
        c.lookup(req(k, 1, "chat", t), t)
    c.insert(req(9, 1, "chat", 3), 3)
    assert c.score(1, 4) > c.score(1, 20) > 0


def test_rejects_oversized_and_negative_capacity():
    with pytest.raises(ValueError):
        PosteriorEvictionCache(-1)
    c = PosteriorEvictionCache(50)
    c.insert(req(0, 1, "chat", 0), 0)
    assert len(c) == 0 and c.used_tokens == 0


def test_beats_lru_in_simulation_with_one_off_traffic():
    from posteriorcache.cache import LRUPrefixCache
    from posteriorcache.costmodel import CostModel
    from posteriorcache.metrics import summarize
    from posteriorcache.schedulers import ContinuousBatcher
    from posteriorcache.simulator import simulate
    from posteriorcache.workload import poisson_workload

    reqs = poisson_workload(400, 3.0, n_prefixes=16, zipf_s=1.1, prefix_len=512,
                            one_off_frac=0.3, seed=3)
    cost = CostModel()

    def hit(cache):
        return summarize(simulate(reqs, ContinuousBatcher(32), cost, cache), cost).cache_hit_rate

    assert hit(PosteriorEvictionCache(2048, horizon=30)) > hit(LRUPrefixCache(2048))

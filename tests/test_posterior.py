import random

import pytest

from softmaxx.cache import LRUPrefixCache, PosteriorAdmissionCache, ReuseModel
from softmaxx.cache.posterior import BetaPosterior
from softmaxx.workload import Request


def test_beta_posterior_update_and_mean():
    b = BetaPosterior()
    assert b.mean == 0.5
    for _ in range(8):
        b.update(True)
    b.update(False)
    assert b.mean == pytest.approx(9 / 11)
    assert 0 <= b.sample(random.Random(0)) <= 1


def test_reuse_within_horizon_counts_as_success():
    m = ReuseModel(horizon=10)
    m.observe("a", "chat", 0)
    m.observe("a", "chat", 5)  # reused: success
    m.observe("a", "chat", 30)  # gap 25 > 10: failure for the t=5 trial
    assert m.categories["chat"].alpha == 2 and m.categories["chat"].beta == 2


def test_unseen_keys_expire_as_failures():
    m = ReuseModel(horizon=10)
    m.observe("x", "batch", 0)
    m.observe("y", "batch", 20)  # expires x's trial
    assert m.categories["batch"].beta == 2


def test_category_prior_separates_traffic_classes():
    m = ReuseModel(horizon=10, prior_strength=4)
    t = 0.0
    for i in range(50):
        t += 1
        m.observe("shared", "chat", t)
        m.observe(f"one-off-{i}", "batch", t)
    m.observe("z", "batch", t + 100)  # flush expiries
    assert m.probability("new-chat-key", "chat").mean > 0.8
    assert m.probability("new-batch-key", "batch").mean < 0.2


def test_admission_skips_low_reuse_categories():
    cache = PosteriorAdmissionCache(LRUPrefixCache(10_000), threshold=0.5, horizon=10)
    t = 0.0
    for i in range(40):
        t += 1
        for pid, cat in ((0, "shared"), (1000 + i, "one-off")):
            r = Request(i, t, pid, 100, 1, 1, category=cat)
            cache.lookup(r, t)
            cache.insert(r, t)
    assert 0 in cache.inner
    one_offs_cached = sum(1 for i in range(40) if 1000 + i in cache.inner)
    assert one_offs_cached < 15  # only the early ones, before the posterior learned
    assert cache.rejected > 20


def test_thompson_admission_is_reproducible():
    def run():
        c = PosteriorAdmissionCache(LRUPrefixCache(1000), thompson=True, seed=3)
        out = []
        for i in range(20):
            r = Request(i, float(i), i, 10, 1, 1)
            c.lookup(r, float(i))
            c.insert(r, float(i))
            out.append(c.admitted)
        return out

    assert run() == run()


def test_rejected_turn_history_is_not_cached_on_release():
    from softmaxx.cache import RadixCache

    # threshold above 1 rejects everything, so nothing may reach the tree.
    cache = PosteriorAdmissionCache(RadixCache(1000), threshold=1.1)
    r = Request(0, 0.0, 0, 3, 1, 2, prompt_tokens=(1, 2, 3, 4), output_tokens=(5, 6))
    cache.lookup(r, 0.0)
    cache.insert(r, 0.0)
    cache.release(r, 1.0)
    assert cache.inner.used_tokens == 0


def test_admitted_turn_history_is_cached_on_release():
    from softmaxx.cache import RadixCache

    cache = PosteriorAdmissionCache(RadixCache(1000), threshold=0.0)
    r = Request(0, 0.0, 0, 3, 1, 2, prompt_tokens=(1, 2, 3, 4), output_tokens=(5, 6))
    cache.lookup(r, 0.0)
    cache.insert(r, 0.0)
    cache.release(r, 1.0)
    assert cache.inner.match_prefix((1, 2, 3, 4, 5, 6)) == 6


def test_keep_shared_prefix_caches_system_prompt_of_rejected_turn():
    from softmaxx.cache import RadixCache

    cache = PosteriorAdmissionCache(RadixCache(1000), threshold=1.1, keep_shared_prefix=True)
    r = Request(0, 0.0, 0, 3, 1, 2, prompt_tokens=(1, 2, 3, 4), output_tokens=(5, 6))
    cache.lookup(r, 0.0)
    cache.insert(r, 0.0)
    cache.release(r, 1.0)
    assert cache.inner.match_prefix((1, 2, 3, 4, 5, 6)) == 3  # system prompt only


def test_a_limited_model_forgets_the_key_not_heard_of_for_longest():
    m = ReuseModel(horizon=10, max_keys=2)
    fresh = m.probability("new", "chat").mean
    for t, key in ((0, "a"), (1, "b"), (2, "a"), (3, "c")):
        m.observe(key, "chat", t)
    m.observe("later", "chat", 100)  # settles a, b, a, c in the order they were last seen
    assert list(m._keys) == ["a", "c"]
    assert m.probability("b", "chat").mean == pytest.approx(m.probability("new", "chat").mean)
    assert m.probability("a", "chat").mean > m.probability("c", "chat").mean
    assert fresh == 0.5


def test_categories_named_by_clients_do_not_pile_up():
    m = ReuseModel(horizon=10, max_categories=2)
    for i in range(50):
        m.observe("popular", "chat", now=2 * i)
        m.observe("popular 2", f"visitor {i}", now=2 * i + 1)
    assert len(m.categories) == 2 and "chat" in m.categories
    assert len(m._gaps) == 2
    assert m.mean_gap("chat") == 2  # still from all of its history

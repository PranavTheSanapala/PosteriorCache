from collections import deque

import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher, StaticBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, poisson_workload


def test_single_request_timing():
    cm = CostModel()
    req = Request(0, arrival_time=1.0, prefix_id=0, prefix_len=100, suffix_len=50, output_len=3)
    (out,) = simulate([req], ContinuousBatcher(), cm)
    ttft = cm.prefill_time(150, attn_pairs=150 * 149 // 2)
    assert out.first_token_time == pytest.approx(1.0 + ttft)
    step2 = cm.decode_step_time(1, 151)
    step3 = cm.decode_step_time(1, 152)
    assert out.finish_time == pytest.approx(1.0 + ttft + step2 + step3)
    assert req.finish_time is None  # inputs are not mutated


def test_all_requests_complete_with_correct_token_counts():
    reqs = poisson_workload(200, rate=20, seed=0)
    for sched in (StaticBatcher(8), ContinuousBatcher(32)):
        out = simulate(reqs, sched)
        assert all(r.finish_time is not None for r in out)
        assert all(r.generated == r.output_len for r in out)
        assert all(r.arrival_time <= r.start_time < r.first_token_time <= r.finish_time for r in out)


def test_continuous_batching_beats_static_under_load():
    reqs = poisson_workload(400, rate=30, seed=4)
    cm = CostModel()
    static = summarize(simulate(reqs, StaticBatcher(16), cm), cm)
    cont = summarize(simulate(reqs, ContinuousBatcher(16), cm), cm)
    assert cont.e2e_p99_s < static.e2e_p99_s
    assert cont.ttft_p50_s < static.ttft_p50_s
    assert cont.dollars_per_million_tokens <= static.dollars_per_million_tokens


def test_continuous_batcher_respects_limits():
    q = deque(Request(i, 0.0, 0, 1000, 0, 1) for i in range(10))
    sched = ContinuousBatcher(max_batch=8, max_prefill_tokens=2500)
    assert len(sched.admit(q, [])) == 2
    running = [Request(99, 0.0, 0, 1, 0, 5)] * 7
    assert len(sched.admit(q, running)) == 1


def test_long_prompt_is_not_starved():
    q = deque([Request(0, 0.0, 0, 10_000, 0, 1)])
    assert len(ContinuousBatcher(max_prefill_tokens=10).admit(q, [])) == 1


def test_static_batcher_waits_for_batch_to_drain():
    q = deque(Request(i, 0.0, 0, 10, 0, 1) for i in range(5))
    sched = StaticBatcher(max_batch=3)
    assert len(sched.admit(q, [])) == 3
    assert sched.admit(q, [Request(9, 0.0, 0, 1, 0, 1)]) == []


class _RecordingCache:
    def __init__(self, cached):
        self.cached, self.inserted, self.released = cached, [], []

    def lookup(self, request, now):
        return self.cached

    def insert(self, request, now):
        self.inserted.append(request.id)

    def release(self, request, now):
        assert request.finish_time == now
        self.released.append(request.id)


def test_cache_hits_beyond_prefix_and_release_hook():
    reqs = [Request(i, 0.1 * i, 0, 10, 40, 3) for i in range(5)]
    cache = _RecordingCache(cached=10_000)
    out = simulate(reqs, ContinuousBatcher(), CostModel(), cache)
    # Capped at prompt_len - 1: one token is always recomputed.
    assert all(r.cached_tokens == 49 for r in out)
    assert sorted(cache.inserted) == sorted(cache.released) == list(range(5))


def test_engine_stats_and_busy_cost():
    from posteriorcache.simulator import EngineStats

    cm = CostModel()
    reqs = poisson_workload(100, rate=2, seed=8)
    stats = EngineStats()
    out = simulate(reqs, ContinuousBatcher(), cm, stats=stats)
    s = summarize(out, cm, stats)
    assert stats.iterations > 0
    assert stats.prefill_tokens == sum(r.prompt_len for r in reqs)
    assert 0 < s.utilization <= 1
    assert s.busy_dollars_per_million_tokens <= s.dollars_per_million_tokens


def test_speculative_decoding_completes_exact_tokens_and_speeds_up_light_load():
    from posteriorcache.simulator import EngineStats
    from posteriorcache.speculative import SpeculativeDecoding

    reqs = poisson_workload(100, rate=2, seed=3)
    cm = CostModel()
    base = summarize(simulate(reqs, ContinuousBatcher(32)), cm)
    stats = EngineStats()
    spec = SpeculativeDecoding(k=4, alpha=0.8, seed=0)
    out = simulate(reqs, ContinuousBatcher(32), stats=stats, speculative=spec)
    assert all(r.generated == r.output_len for r in out)
    fast = summarize(out, cm)
    assert fast.tpot_p50_s < base.tpot_p50_s / 1.5
    assert stats.mean_accepted_len == pytest.approx(spec.expected_tokens(), rel=0.1)


def test_speculative_decoding_respects_kv_capacity():
    from posteriorcache.speculative import SpeculativeDecoding

    reqs = poisson_workload(60, rate=50, seed=1)
    out = simulate(
        reqs,
        ContinuousBatcher(64),
        kv_capacity_tokens=8192,
        speculative=SpeculativeDecoding(k=4, alpha=0.9),
    )
    assert all(r.generated == r.output_len for r in out)


def _mixed_categories(reqs, seed=0):
    import random

    rng = random.Random(seed)
    for r in reqs:
        r.category = rng.choice(("code", "chat", "creative"))
    return reqs


MIXED_ALPHA = {"code": 0.9, "chat": 0.65, "creative": 0.3}


def test_adaptive_speculation_completes_and_learns_in_simulation():
    from posteriorcache.simulator import EngineStats
    from posteriorcache.speculative import AdaptiveSpeculation

    reqs = _mixed_categories(poisson_workload(150, rate=2, seed=4))
    ad = AdaptiveSpeculation(alpha_by_category=MIXED_ALPHA, seed=0)
    out = simulate(reqs, ContinuousBatcher(32), stats=EngineStats(), speculative=ad)
    assert all(r.generated == r.output_len for r in out)
    for cat, alpha in MIXED_ALPHA.items():
        assert ad.alpha_estimate(cat) == pytest.approx(alpha, abs=0.05)
    assert max(ad.k_hist) >= 3  # long drafts get used at light load


def test_adaptive_speculation_beats_fixed_k_under_heavy_load():
    from posteriorcache.speculative import AdaptiveSpeculation, SpeculativeDecoding

    reqs = _mixed_categories(poisson_workload(400, rate=40, seed=5))
    cm = CostModel()

    def tput(spec):
        return summarize(simulate(reqs, ContinuousBatcher(128), cm, speculative=spec), cm)

    fixed = tput(SpeculativeDecoding(k=4, alpha_by_category=MIXED_ALPHA, seed=0))
    adaptive = tput(AdaptiveSpeculation(alpha_by_category=MIXED_ALPHA, seed=0))
    assert adaptive.throughput_tok_s > fixed.throughput_tok_s


def test_per_request_speculation_cuts_tpot_on_mixed_traffic():
    from posteriorcache.simulator import EngineStats
    from posteriorcache.speculative import AdaptiveSpeculation, PerRequestSpeculation

    alpha = {"code": 0.9, "chat": 0.65, "creative": 0.3}
    reqs = _mixed_categories(poisson_workload(300, rate=30, seed=0))
    cm = CostModel()
    rates = {}
    for cls in (AdaptiveSpeculation, PerRequestSpeculation):
        stats = EngineStats()
        out = simulate(
            reqs,
            ContinuousBatcher(128),
            stats=stats,
            speculative=cls(alpha_by_category=alpha, seed=0),
        )
        assert all(r.generated == r.output_len for r in out)
        rates[cls.__name__] = summarize(out, cm, stats).tpot_p50_s
    assert rates["PerRequestSpeculation"] < 0.95 * rates["AdaptiveSpeculation"]

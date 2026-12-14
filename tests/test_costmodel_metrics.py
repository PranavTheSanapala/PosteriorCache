import math

import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import percentile, summarize
from posteriorcache.workload import Request


def test_prefill_scales_linearly():
    cm = CostModel()
    assert cm.prefill_time(0) == 0
    delta = cm.prefill_time(2000) - cm.prefill_time(1000)
    assert delta == pytest.approx(1000 * cm.prefill_s_per_token)


def test_batched_decode_is_cheaper_per_sequence():
    cm = CostModel()
    single = cm.decode_step_time(1, 500)
    batched = cm.decode_step_time(32, 32 * 500) / 32
    assert batched < single / 5


def test_dollars():
    cm = CostModel(gpu_dollars_per_hour=3.6)
    assert cm.dollars(3600) == pytest.approx(3.6)


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([7], 99) == 7
    assert math.isnan(percentile([], 50))
    with pytest.raises(ValueError):
        percentile([1], 101)


def _finished(i, arrival, first, finish, out, cached=0):
    r = Request(i, arrival, 0, 100, 10, out)
    r.first_token_time, r.finish_time, r.cached_tokens = first, finish, cached
    return r


def test_summarize():
    cm = CostModel(gpu_dollars_per_hour=3600)  # $1 per second
    reqs = [
        _finished(0, 0.0, 0.5, 1.5, out=11, cached=100),
        _finished(1, 1.0, 1.2, 2.0, out=9),
    ]
    s = summarize(reqs, cm)
    assert s.n == 2
    assert s.makespan_s == pytest.approx(2.0)
    assert s.throughput_tok_s == pytest.approx(10.0)
    assert s.ttft_p50_s == pytest.approx(0.35)
    assert s.tpot_p50_s == pytest.approx(0.1)
    assert s.cache_hit_rate == pytest.approx(100 / 220)
    assert s.dollars_per_million_tokens == pytest.approx(2.0 / 20 * 1e6)


def test_summarize_requires_completed():
    with pytest.raises(ValueError):
        summarize([Request(0, 0.0, 0, 1, 1, 1)], CostModel())


def test_attention_makes_deep_tokens_costlier():
    from posteriorcache.costmodel import attn_pairs

    assert attn_pairs(0, 4) == 0 + 1 + 2 + 3
    assert attn_pairs(5, 5) == 0
    cm = CostModel()
    shallow = cm.prefill_time(16, attn_pairs(0, 16))
    deep = cm.prefill_time(16, attn_pairs(8000, 8016))
    # Per token, prefill at position ~8000 is ~30% costlier than at the start.
    o = cm.prefill_overhead_s
    assert (deep - o) / (shallow - o) > 1.25

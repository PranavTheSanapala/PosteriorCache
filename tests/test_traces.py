from pathlib import Path

import pytest

from posteriorcache.cache import BlockHashCache, RadixCache
from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.traces import BlockUnitCache, load_bailian_trace

FIXTURE = Path(__file__).parent / "data" / "bailian_traceA_head300.jsonl"


def test_load_fields_and_sessions():
    reqs = load_bailian_trace(FIXTURE)
    assert len(reqs) == 300
    assert [r.id for r in reqs] == list(range(300))
    for r in reqs:
        assert len(r.prompt_tokens) == -(-r.prompt_len // 16)
        assert r.category in {"text", "search", "image", "file"}
    follow_ups = [r for r in reqs if r.session_id != reqs[0].session_id]
    assert follow_ups


def test_limit_time_scale_and_filters():
    reqs = load_bailian_trace(FIXTURE, limit=50, time_scale=2.0, max_input=1000)
    assert len(reqs) <= 50
    assert all(r.prompt_len <= 1000 for r in reqs)
    base = load_bailian_trace(FIXTURE, limit=50)
    assert reqs[-1].arrival_time >= base[-1].arrival_time
    with pytest.raises(ValueError):
        load_bailian_trace(FIXTURE, time_scale=0)


def test_block_unit_cache_counts_tokens():
    c = BlockUnitCache(RadixCache(100), block_size=16)
    reqs = load_bailian_trace(FIXTURE, limit=1)
    c.insert(reqs[0], 0.0)
    assert c.lookup(reqs[0], 1.0) == len(reqs[0].prompt_tokens) * 16


def test_trace_replay_gets_real_prefix_reuse():
    reqs = load_bailian_trace(FIXTURE, time_scale=3.0)
    cm = CostModel()
    for inner in (RadixCache(20_000), BlockHashCache(20_000, block_size=1)):
        out = simulate(reqs, ContinuousBatcher(64), cm, BlockUnitCache(inner))
        assert summarize(out, cm).cache_hit_rate > 0.1

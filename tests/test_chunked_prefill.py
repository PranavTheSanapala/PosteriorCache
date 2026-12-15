import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import ChunkedPrefillBatcher, ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, poisson_workload


def mixed_workload():
    # Mostly short chats plus occasional 8K-token document prompts.
    short = poisson_workload(300, rate=6, prefix_len=64, suffix_mean=64, output_mean=128, seed=4)
    long = poisson_workload(20, rate=0.4, prefix_len=8000, suffix_mean=16, output_mean=16, seed=5)
    reqs = short + long
    reqs.sort(key=lambda r: r.arrival_time)
    for i, r in enumerate(reqs):
        r.id = i
    return reqs


def test_chunked_prefill_completes_with_correct_tokens():
    out = simulate(mixed_workload(), ChunkedPrefillBatcher(64, chunk_tokens=512))
    assert all(r.finish_time is not None and r.generated == r.output_len for r in out)


def test_chunks_split_a_long_prompt_across_iterations():
    cm = CostModel()
    req = Request(0, 0.0, 0, 2000, 0, 2)
    (out,) = simulate([req], ChunkedPrefillBatcher(chunk_tokens=500), cm)
    # Four chunks of 500 tokens, each with its own overhead, before the first token.
    expected = sum(cm.prefill_time(500, (k * 500 + k * 500 + 499) * 500 // 2) for k in range(4))
    assert out.first_token_time == pytest.approx(expected)


def test_chunking_cuts_decode_stalls():
    cm = CostModel()
    reqs = mixed_workload()
    plain = summarize(simulate(reqs, ContinuousBatcher(64, max_prefill_tokens=16384), cm), cm)
    chunked = summarize(simulate(reqs, ChunkedPrefillBatcher(64, chunk_tokens=512), cm), cm)
    assert chunked.stall_p99_s < plain.stall_p99_s / 2


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        ChunkedPrefillBatcher(chunk_tokens=0)


def test_shortest_first_chunk_order_recovers_ttft():
    cm = CostModel()
    reqs = mixed_workload()
    fifo = summarize(simulate(reqs, ChunkedPrefillBatcher(64, 512), cm), cm)
    srpt = summarize(simulate(reqs, ChunkedPrefillBatcher(64, 512, chunk_order="shortest"), cm), cm)
    assert srpt.ttft_p50_s < fifo.ttft_p50_s / 2
    assert srpt.stall_p99_s <= fifo.stall_p99_s * 1.2
    with pytest.raises(ValueError):
        ChunkedPrefillBatcher(chunk_order="random")

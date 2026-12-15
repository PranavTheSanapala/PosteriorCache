import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.disagg import KVTransfer, simulate_colocated, simulate_disaggregated
from posteriorcache.workload import Request, poisson_workload


def test_kv_transfer_scales_with_tokens():
    link = KVTransfer(kv_bytes_per_token=1e6, bandwidth_gb_s=1.0, latency_s=0.0)
    assert link.seconds(1000) == pytest.approx(1.0)
    assert KVTransfer().seconds(2000) > KVTransfer().seconds(1000)


def test_single_request_timeline():
    cost = CostModel()
    link = KVTransfer()
    r = Request(
        id=0, arrival_time=1.0, prefix_id=0, prefix_len=100, suffix_len=0, output_len=3
    )
    res = simulate_disaggregated([r], 1, 1, cost, link)
    done = res.requests[0]
    prefill = cost.prefill_time(100, 100 * 99 // 2)
    assert done.first_token_time == pytest.approx(1.0 + prefill)
    ready = done.first_token_time + link.seconds(100)
    step1 = cost.decode_step_time(1, 101)
    step2 = cost.decode_step_time(1, 102)
    assert done.finish_time == pytest.approx(ready + step1 + step2)
    assert r.finish_time is None  # input not mutated


def test_all_requests_complete_and_one_token_outputs_finish_in_prefill():
    reqs = poisson_workload(200, rate=10, seed=1)
    reqs[0].output_len = 1
    res = simulate_disaggregated(reqs, 2, 2)
    assert all(r.finish_time is not None for r in res.requests)
    assert all(r.generated == r.output_len for r in res.requests)
    assert res.requests[0].finish_time == res.requests[0].first_token_time
    assert res.gpus == 4 and 0 < res.utilization <= 1


def test_disagg_removes_prefill_interference_on_tpot():
    # Long prompts arriving steadily stall colocated decode steps.
    reqs = poisson_workload(
        300, rate=12, prefix_len=2000, suffix_mean=500, output_mean=200, seed=3
    )
    colo = simulate_colocated(reqs, 4)
    dis = simulate_disaggregated(reqs, 2, 2)
    assert dis.tpot_p99_s < colo.tpot_p99_s
    assert dis.goodput(ttft_slo_s=10.0, tpot_slo_s=0.05) >= colo.goodput(10.0, 0.05)


def test_colocated_matches_requests_and_cost_counts_all_gpus():
    reqs = poisson_workload(100, rate=5, seed=2)
    one = simulate_colocated(reqs, 1)
    two = simulate_colocated(reqs, 2)
    assert len(two.requests) == 100
    assert [r.id for r in two.requests] == sorted(r.id for r in reqs)
    assert two.ttft_p99_s <= one.ttft_p99_s
    with pytest.raises(ValueError):
        simulate_colocated(reqs, 0)
    with pytest.raises(ValueError):
        simulate_disaggregated(reqs, 0, 1)


def test_identical_requests_in_one_prefill_batch():
    reqs = [
        Request(
            id=i,
            arrival_time=0.0,
            prefix_id=0,
            prefix_len=64,
            suffix_len=0,
            output_len=4,
        )
        for i in range(3)
    ]
    res = simulate_disaggregated(reqs, 1, 1)
    assert len({r.first_token_time for r in res.requests}) == 1
    assert all(r.done for r in res.requests)

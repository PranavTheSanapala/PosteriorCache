import math
from collections import deque

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import slo_attainment
from posteriorcache.schedulers import ContinuousBatcher, SLOAwareBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, poisson_workload


def req(i, arrival, category="default"):
    return Request(i, arrival, 0, 0, 10, 4, category=category)


def test_earliest_deadline_first_by_category():
    q = deque([req(0, 0.0, "batch"), req(1, 0.5, "chat")])
    sched = SLOAwareBatcher(max_batch=1, ttft_slo_s=1.0, category_slo_s={"batch": 30.0})
    assert sched.admit(q, [])[0].id == 1  # deadline 1.5 beats 30.0


def test_hopeless_requests_are_deferred():
    q = deque([req(0, 0.0), req(1, 4.5)])
    sched = SLOAwareBatcher(max_batch=1, ttft_slo_s=1.0)
    sched.now = 5.0
    assert sched.admit(q, [])[0].id == 1  # 0 already missed its deadline
    plain = SLOAwareBatcher(max_batch=1, ttft_slo_s=1.0, drop_late=False)
    plain.now = 5.0
    q = deque([req(0, 0.0), req(1, 4.5)])
    assert plain.admit(q, [])[0].id == 0


def test_slo_attainment_counts_ttft_and_tpot():
    a, b, c = req(0, 0.0), req(1, 0.0), req(2, 0.0)
    a.first_token_time, a.finish_time = 0.5, 0.8  # tpot 0.1
    b.first_token_time, b.finish_time = 2.0, 2.3  # misses ttft
    c.first_token_time, c.finish_time = 0.5, 3.5  # tpot 1.0
    assert slo_attainment([a, b, c], 1.0) == 2 / 3
    assert slo_attainment([a, b, c], 1.0, tpot_slo_s=0.2) == 1 / 3
    assert math.isnan(slo_attainment([], 1.0))


def test_slo_aware_raises_goodput_under_overload():
    reqs = poisson_workload(400, 30.0, seed=4)
    cm = CostModel()
    slo = 2.0
    fcfs = slo_attainment(simulate(reqs, ContinuousBatcher(16), cm), slo)
    edf = slo_attainment(simulate(reqs, SLOAwareBatcher(16, ttft_slo_s=slo), cm), slo)
    assert edf > fcfs

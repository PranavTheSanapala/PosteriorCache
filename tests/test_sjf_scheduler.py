from collections import deque

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import summarize
from posteriorcache.schedulers import (
    ContinuousBatcher,
    OutputLengthPredictor,
    ShortestJobFirstBatcher,
)
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, poisson_workload


def req(i, out, arrival=0.0, suffix=10, category="default"):
    return Request(i, arrival, 0, 0, suffix, out, category=category)


def test_oracle_sjf_admits_shortest_output_first():
    q = deque([req(0, 500), req(1, 5), req(2, 50)])
    sched = ShortestJobFirstBatcher(max_batch=1, predictor=OutputLengthPredictor("oracle"))
    assert [r.id for r in sched.admit(q, [])] == [1]
    assert [r.id for r in q] == [2, 0]


def test_uncached_prompt_counts_as_work():
    q = deque([req(0, 10, suffix=4096), req(1, 10, suffix=16)])
    sched = ShortestJobFirstBatcher(max_batch=1, predictor=OutputLengthPredictor("oracle"))
    assert sched.admit(q, [])[0].id == 1


def test_aging_bounds_starvation():
    q = deque([req(0, 500, arrival=0.0), req(1, 5, arrival=9.0)])
    sched = ShortestJobFirstBatcher(
        max_batch=1, predictor=OutputLengthPredictor("oracle"), max_wait_s=2.0
    )
    sched.now = 10.0
    assert sched.admit(q, [])[0].id == 0


def test_category_predictor_learns_running_mean():
    p = OutputLengthPredictor("category", prior=100)
    assert p.predict(req(0, 7, category="api")) == 100
    p.observe(req(1, 10, category="api"))
    p.observe(req(2, 30, category="api"))
    assert p.predict(req(3, 999, category="api")) == 20
    assert p.predict(req(4, 1, category="chat")) == 100


def test_sjf_learns_from_finished_requests_in_simulation():
    reqs = poisson_workload(200, 8.0, seed=1)
    sched = ShortestJobFirstBatcher(max_batch=8)
    out = simulate(reqs, sched, CostModel())
    assert all(r.finish_time is not None for r in out)
    assert sum(sched.predictor._count.values()) >= 199


def test_oracle_sjf_cuts_median_latency_under_overload():
    reqs = poisson_workload(300, 20.0, output_mean=256, seed=3)
    cm = CostModel()
    fcfs = summarize(simulate(reqs, ContinuousBatcher(8), cm), cm)
    sjf_sched = ShortestJobFirstBatcher(8, predictor=OutputLengthPredictor("oracle"))
    sjf = summarize(simulate(reqs, sjf_sched, cm), cm)
    assert sjf.e2e_p50_s < fcfs.e2e_p50_s

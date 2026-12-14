import pytest

from posteriorcache.workload import poisson_workload


def test_reproducible_with_seed():
    a = poisson_workload(50, rate=10, seed=7)
    b = poisson_workload(50, rate=10, seed=7)
    assert a == b


def test_arrivals_sorted_and_rate_roughly_right():
    reqs = poisson_workload(5000, rate=20, seed=1)
    times = [r.arrival_time for r in reqs]
    assert times == sorted(times)
    observed_rate = len(reqs) / times[-1]
    assert 18 < observed_rate < 22


def test_zipf_skew_favours_first_prefix():
    reqs = poisson_workload(5000, rate=10, n_prefixes=10, zipf_s=1.5, seed=2)
    counts = [0] * 10
    for r in reqs:
        counts[r.prefix_id] += 1
    assert counts[0] == max(counts)
    assert counts[0] > 3 * counts[9]


def test_lengths_are_positive_and_capped():
    reqs = poisson_workload(1000, rate=10, max_len=200, seed=3)
    for r in reqs:
        assert 1 <= r.suffix_len <= 200
        assert 1 <= r.output_len <= 200
        assert r.prompt_len == r.prefix_len + r.suffix_len


@pytest.mark.parametrize("kwargs", [{"rate": 0}, {"rate": -1}, {"rate": 1, "n_prefixes": 0}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        poisson_workload(10, **kwargs)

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


def test_session_turns_extend_history():
    from posteriorcache.workload import session_workload

    reqs = session_workload(30, session_rate=1, seed=3)
    by_session = {}
    for r in reqs:
        assert len(r.prompt_tokens) == r.prompt_len
        assert len(r.output_tokens) == r.output_len
        by_session.setdefault(r.session_id, []).append(r)
    multi = [turns for turns in by_session.values() if len(turns) > 1]
    assert multi, "expected some multi-turn sessions"
    for turns in multi:
        for prev, nxt in zip(turns, turns[1:]):
            history = prev.prompt_tokens + prev.output_tokens
            assert nxt.prompt_tokens[: len(history)] == history
            assert nxt.arrival_time >= prev.arrival_time


def test_sessions_share_system_prompts():
    from posteriorcache.workload import session_workload

    reqs = session_workload(50, session_rate=2, n_system_prompts=2, system_len=64, seed=4)
    firsts = {r.prompt_tokens[:64] for r in reqs}
    assert len(firsts) <= 2
    assert [r.id for r in reqs] == list(range(len(reqs)))
    assert [r.arrival_time for r in reqs] == sorted(r.arrival_time for r in reqs)

import pytest

from posteriorcache.gateway.hedging import HedgePolicy


def test_no_delay_until_min_samples():
    h = HedgePolicy(min_samples=3)
    h.observe(0.1)
    h.observe(0.1)
    assert h.delay() is None
    h.observe(0.1)
    assert h.delay() == pytest.approx(0.1)


def test_delay_is_window_quantile():
    h = HedgePolicy(quantile=0.9, min_samples=1, normalize=False)
    for i in range(100):
        h.observe(i / 100)
    assert h.delay() == pytest.approx(0.90)
    assert h.delay(size=50) == pytest.approx(0.90)  # size ignored


def test_normalized_delay_scales_with_request_size():
    h = HedgePolicy(quantile=0.5, min_samples=1)
    for _ in range(10):
        h.observe(1.0, size=100)  # 10 ms per token
    assert h.delay(size=100) == pytest.approx(1.0)
    assert h.delay(size=10) == pytest.approx(0.1)
    assert h.delay(size=0) == pytest.approx(0.01)  # size floors at 1


def test_window_forgets_old_latencies():
    h = HedgePolicy(quantile=0.5, window=4, min_samples=1, normalize=False)
    for _ in range(4):
        h.observe(10.0)
    for _ in range(4):
        h.observe(0.2)
    assert h.delay() == pytest.approx(0.2)


def test_min_delay_floor():
    h = HedgePolicy(min_samples=1, normalize=False, min_delay_s=0.05)
    h.observe(0.001)
    assert h.delay() == pytest.approx(0.05)


def test_budget_caps_hedge_rate():
    h = HedgePolicy(budget=0.1, burst=1)
    allowed = 0
    for _ in range(100):
        h.requests += 1
        allowed += h.allow()
    assert allowed <= 0.1 * 100 + 1
    assert h.denied == 100 - allowed
    assert h.stats()["hedges"] == allowed


def test_invalid_args():
    with pytest.raises(ValueError):
        HedgePolicy(quantile=1.0)
    with pytest.raises(ValueError):
        HedgePolicy(budget=-1)

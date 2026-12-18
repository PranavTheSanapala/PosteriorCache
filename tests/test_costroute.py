import pytest

from posteriorcache.gateway.costroute import LatencyModel


def test_unknown_until_min_samples():
    m = LatencyModel(min_samples=3)
    m.observe(1.0, 10, 0)
    m.observe(1.0, 10, 0)
    assert m.predict(10, 0) is None
    m.observe(1.0, 10, 0)
    assert m.predict(20, 0) == pytest.approx(2.0)


def test_fits_load_slope():
    m = LatencyModel(decay=1.0, min_samples=2)
    for load in range(6):
        m.observe((0.01 + 0.005 * load) * 100, 100, load)
    a, b = m.coefficients()
    assert a == pytest.approx(0.01)
    assert b == pytest.approx(0.005)
    assert m.predict(50, 4) == pytest.approx(50 * 0.03)


def test_constant_load_uses_mean_and_negative_slope_clipped():
    m = LatencyModel(decay=1.0, min_samples=1)
    m.observe(2.0, 10, 3)
    m.observe(4.0, 10, 3)
    assert m.coefficients() == pytest.approx((0.3, 0.0))
    m2 = LatencyModel(decay=1.0, min_samples=1)
    m2.observe(4.0, 10, 0)
    m2.observe(2.0, 10, 4)
    a, b = m2.coefficients()
    assert b == 0.0 and a == pytest.approx(0.3)


def test_decay_tracks_slowdown():
    m = LatencyModel(decay=0.8, min_samples=1)
    for _ in range(50):
        m.observe(1.0, 100, 0)
    for _ in range(30):
        m.observe(5.0, 100, 0)
    assert m.predict(100, 0) == pytest.approx(5.0, rel=0.01)


def test_ignores_bad_samples_and_validates():
    m = LatencyModel(min_samples=1)
    m.observe(1.0, 0, 0)
    m.observe(-1.0, 10, 0)
    assert m.n == 0
    with pytest.raises(ValueError):
        LatencyModel(decay=0.0)

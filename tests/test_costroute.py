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


# --- ReplicaRouter cost_slo policy -------------------------------------------

import asyncio  # noqa: E402

from posteriorcache.gateway.backends import MockBackend  # noqa: E402
from posteriorcache.gateway.costroute import current_deadline  # noqa: E402
from posteriorcache.gateway.router import ReplicaRouter  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TimedBackend:
    """Takes ``s_per_token * max_tokens * (1 + in_flight)`` on a fake clock."""

    def __init__(self, clock: Clock, s_per_token: float):
        self.clock, self.s = clock, s_per_token
        self.calls = 0

    async def complete(self, body):
        self.calls += 1
        n = body["max_tokens"]
        self.clock.t += self.s * n
        return {"choices": [], "usage": {"completion_tokens": n}}


def req(n=10):
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": n}


def seeded(prices, s_per_token, slo_s=None):
    router = ReplicaRouter(
        [MockBackend(time_scale=0) for _ in prices], policy="cost_slo", prices=prices,
        slo_s=slo_s, clock=Clock(),
    )
    for m, s in zip(router.latency, s_per_token):
        for load in range(6):
            m.observe(s * (1 + load) * 10, 10, load)
    return router


def test_cost_slo_picks_cheapest_that_meets_deadline():
    router = seeded([3.0, 1.0], [0.01, 0.05], slo_s=1.0)
    assert router.choose(req(10))[0] == 1  # cheap: 0.5 s <= 1 s
    router.replicas[1].in_flight = 3  # cheap now predicted 2 s
    assert router.choose(req(10))[0] == 0
    assert router.slo_routes == 2 and router.fallback_routes == 0


def test_cost_slo_falls_back_to_fastest_and_reads_context_deadline():
    router = seeded([3.0, 1.0], [0.01, 0.05], slo_s=1.0)
    token = current_deadline.set(0.05)  # 50 ms left on the router clock
    try:
        assert router.choose(req(10))[0] == 0
    finally:
        current_deadline.reset(token)
    assert router.fallback_routes == 1
    loose = seeded([3.0, 1.0], [0.01, 0.05], slo_s=None)
    loose.replicas[1].in_flight = 50
    assert loose.choose(req(10))[0] == 1  # no SLO: cheapest whatever the load


def test_cost_slo_explores_unknown_replicas():
    router = seeded([3.0, 1.0, 2.0], [0.01, 0.5, 0.0], slo_s=1.0)
    router.latency[2] = type(router.latency[2])()  # replica 2 never seen
    assert router.choose(req(10))[0] == 2


def test_cost_slo_learns_online_and_bills():
    clock = Clock()
    backends = [TimedBackend(clock, 0.001), TimedBackend(clock, 0.02)]
    router = ReplicaRouter(
        backends, policy="cost_slo", prices=[4.0, 1.0], slo_s=0.1, clock=clock
    )

    async def go():
        for _ in range(30):
            await router.complete(req(10))  # cheap: 0.2 s > 0.1 s SLO

    asyncio.run(go())
    # Both explored first, then everything goes to the fast replica.
    assert backends[1].calls == router.latency[1].min_samples
    assert backends[0].calls == 30 - backends[1].calls
    assert router.cost == pytest.approx(10 * (4.0 * backends[0].calls + backends[1].calls))
    st = router.stats()
    assert st["replicas"][1]["s_per_token"] == pytest.approx(0.02)
    assert st["replicas"][0]["price"] == 4.0


def test_cost_slo_validates_prices():
    with pytest.raises(ValueError):
        ReplicaRouter([MockBackend(time_scale=0)] * 2, policy="cost_slo", prices=[1.0])


def test_gateway_cli_cost_slo_mixed_mock_fleet():
    from posteriorcache.gateway.__main__ import build_app, build_parser

    args = build_parser().parse_args([
        "--mock-replicas", "3", "--mock-replica-scales", "1,3,3", "--route", "cost_slo",
        "--replica-prices", "3,1,1", "--slo-ms", "500",
    ])
    router = build_app(args).state.backend
    assert router.policy == "cost_slo" and router.prices == [3.0, 1.0, 1.0]
    assert router.slo_s == 0.5
    assert [b.time_scale for b in router.backends][1] == 3 * router.backends[0].time_scale
    with pytest.raises(SystemExit):
        build_app(build_parser().parse_args(["--mock-replicas", "2", "--replica-prices", "1"]))


def test_app_sets_deadline_from_header_and_default_slo():
    import time

    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app

    seen = []

    class Spy(MockBackend):
        async def complete(self, body):
            seen.append(current_deadline.get())
            return await super().complete(body)

    client = TestClient(create_app(Spy(time_scale=0), default_slo_s=2.0))
    t0 = time.monotonic()
    client.post("/v1/chat/completions", json=req(1) | {"user": "a"},
                headers={"X-PosteriorCache-Deadline-Ms": "250", "Cache-Control": "no-store"})
    client.post("/v1/chat/completions", json=req(1) | {"user": "b"},
                headers={"Cache-Control": "no-store"})
    assert t0 + 0.2 < seen[0] < time.monotonic() + 0.25
    assert seen[1] > time.monotonic() + 1.5

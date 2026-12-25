import asyncio

import pytest

from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.costroute import LatencyModel, current_deadline
from posteriorcache.gateway.router import ReplicaRouter


def test_unknown_until_min_samples():
    m = LatencyModel(min_samples=3)
    m.observe(1.0, 10, 0, 0)
    m.observe(1.0, 10, 0, 0)
    assert m.predict(10, 0, 0) is None
    m.observe(1.0, 10, 0, 0)
    assert m.predict(20, 0, 0) == pytest.approx(2.0)


def test_fits_speed_batch_slowdown_and_queue_wait():
    m = LatencyModel(decay=1.0, min_samples=3)
    pts = [(16, 0, 0), (64, 4, 100), (256, 2, 40), (32, 9, 500), (128, 0, 0), (64, 1, 300)]
    for tokens, calls, load in pts:
        m.observe(0.01 * tokens + 0.001 * tokens * calls + 0.002 * load, tokens, calls, load)
    assert m.coefficients() == pytest.approx([0.01, 0.001, 0.002])
    assert m.predict(50, 2, 200) == pytest.approx(0.5 + 0.1 + 0.4)


def test_no_load_spread_and_negative_terms_dropped():
    m = LatencyModel(decay=1.0, min_samples=1)
    m.observe(2.0, 10, 0, 0)
    m.observe(4.0, 10, 0, 0)
    assert m.coefficients() == pytest.approx([0.3, 0.0, 0.0])
    m2 = LatencyModel(decay=1.0, min_samples=1)
    m2.observe(4.0, 10, 0, 0)
    m2.observe(2.0, 10, 4, 40)
    a, b, c = m2.coefficients()
    assert b == 0.0 and c == 0.0 and a > 0


def test_decay_tracks_slowdown():
    m = LatencyModel(decay=0.8, min_samples=1)
    for _ in range(50):
        m.observe(1.0, 100, 0, 0)
    for _ in range(30):
        m.observe(5.0, 100, 0, 0)
    assert m.predict(100, 0, 0) == pytest.approx(5.0, rel=0.01)


def test_bound_learns_margin_from_misses():
    m = LatencyModel(decay=1.0, min_samples=2)
    m.observe(1.0, 10, 0, 0)
    m.observe(1.0, 10, 0, 0)
    for k in range(20):  # actual latency is 1.0-1.5x the point prediction
        m.ratios.append(1.0 + k / 40)
    assert m.bound(10, 0, 0, 0.9) == pytest.approx(1.0 * (1.0 + 18 / 40))
    assert LatencyModel().bound(10, 0, 0, 0.9) is None


def test_ignores_bad_samples_and_validates():
    m = LatencyModel(min_samples=1)
    m.observe(1.0, 0, 0, 0)
    m.observe(-1.0, 10, 0, 0)
    assert m.n == 0
    with pytest.raises(ValueError):
        LatencyModel(decay=0.0)


# --- ReplicaRouter cost_slo policy -------------------------------------------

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
    for m, s in zip(router.latency, s_per_token, strict=True):
        for k in range(6):  # wait = s per token of work ahead
            m.observe(s * (10 + 10 * k * (k % 2)), 10, k % 3, 10 * k * (k % 2))
    return router


def test_cost_slo_picks_cheapest_that_meets_deadline():
    router = seeded([3.0, 1.0], [0.01, 0.05], slo_s=1.0)
    assert router.choose(req(10))[0] == 1  # cheap: 0.5 s <= 1 s
    router.replicas[1].load_tokens = 30  # cheap now predicted 2 s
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
    loose.replicas[1].load_tokens = 5000
    assert loose.choose(req(10))[0] == 1  # no SLO: cheapest whatever the load


def test_cost_slo_explores_unknown_replicas():
    router = seeded([3.0, 1.0, 2.0], [0.01, 0.5, 0.0], slo_s=1.0)
    router.latency[2] = type(router.latency[2])()  # replica 2 never seen
    assert router.choose(req(10))[0] == 2


def test_cost_slo_bills_every_answer_when_the_reply_has_no_usage():
    clock = Clock()

    class Silent(TimedBackend):
        async def complete(self, body):
            return {k: v for k, v in (await super().complete(body)).items() if k != "usage"}

    router = ReplicaRouter([Silent(clock, 0.001)], policy="cost_slo", prices=[2.0], clock=clock)
    asyncio.run(router.complete({**req(10), "n": 3}))
    assert router.cost == pytest.approx(60)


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


# --- batch externality ---------------------------------------------------------


def test_slowdown_is_batch_term_times_remaining_tokens():
    m = LatencyModel(decay=1.0)
    assert m.slowdown(100) == 0.0  # unknown model: no charge
    for calls in range(6):
        m.observe(0.01 * 10 + 0.002 * 10 * calls, 10, calls, 0)
    assert m.slowdown(50) == pytest.approx(0.002 * 50)
    assert m.slowdown(-5) == 0.0


def batching(prices, b, **kw):
    """Two replicas, same idle speed, batch slowdown ``b[i]`` s/token/call."""
    router = ReplicaRouter(
        [MockBackend(time_scale=0) for _ in prices], policy="cost_slo", prices=prices,
        clock=Clock(), **kw,
    )
    for m, bi in zip(router.latency, b, strict=True):
        for calls in range(6):
            m.observe(0.001 * 10 + bi * 10 * calls, 10, calls, 0)
    return router


def test_admit_tracks_calls_and_delays_their_finish():
    router = batching([1.0, 1.0], [0.002, 0.002], slo_s=10.0)
    first, second = req(100), req(100)
    i = router._start(first)
    call = router.replicas[i].calls[id(first)]
    finish0 = call[2]
    assert call[0] == 100 and call[3] == pytest.approx(10.0)
    router.replicas[1 - i].in_flight = 99  # force the second call onto i
    router.replicas[1 - i].load_tokens = 10**6
    assert router._start(second) == i
    assert call[2] == pytest.approx(finish0 + 0.002 * 100)
    assert router.stats()["delay_inflicted_s"] == pytest.approx(0.2)
    router._finish(i, first)
    assert id(first) not in router.replicas[i].calls


def test_delay_price_steers_away_from_a_busy_batch():
    plain = batching([1.0, 1.2], [0.002, 0.002], slo_s=10.0)
    priced = batching([1.0, 1.2], [0.002, 0.002], slo_s=10.0, delay_price=100.0)
    for router in (plain, priced):
        for _ in range(3):  # three 100-token calls in flight on the cheap replica
            router.replicas[0].calls[id(object())] = [100, 0.0, None, None]
    # Without the charge the cheaper replica wins; with it, 3 x 0.2 s x 100
    # = 60 extra outweighs the 0.2 x 10 = 2 price gap.
    assert plain.choose(req(10))[0] == 0
    assert priced.choose(req(10))[0] == 1


def test_protect_inflight_skips_replica_that_would_make_a_call_late():
    router = batching([1.0, 3.0], [0.002, 0.002], slo_s=10.0, protect_inflight=True)
    # In-flight call on the cheap replica: 100 tokens left, finishes at 1.0,
    # deadline 1.1; one more call adds 0.2 s and makes it late.
    router.replicas[0].calls[1] = [100, 0.0, 1.0, 1.1]
    assert router.choose(req(10))[0] == 1
    assert router.protected_routes == 1
    router.replicas[0].calls[1][3] = 1.5  # enough slack: cheap is fine again
    assert router.choose(req(10))[0] == 0
    router.replicas[1].calls[2] = [100, 0.0, 1.0, 1.1]
    router.replicas[0].calls[1][3] = 1.1  # both would be pushed: fall back to price
    assert router.choose(req(10))[0] == 0
    with pytest.raises(ValueError):
        ReplicaRouter([MockBackend(time_scale=0)] * 2, policy="cost_slo", delay_price=-1)


def test_gateway_cli_externality_flags_and_metrics():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.__main__ import build_app, build_parser

    args = build_parser().parse_args([
        "--mock-replicas", "2", "--route", "cost_slo", "--replica-prices", "2,1",
        "--slo-ms", "500", "--delay-price", "40", "--protect-inflight",
        "--latency-feature", "send", "--explore-s", "3",
    ])
    app = build_app(args)
    router = app.state.backend
    assert router.delay_price == 40.0 and router.protect_inflight
    assert router.latency_feature == "send" and router.explore_s == 3.0
    with TestClient(app) as client:
        client.post("/v1/chat/completions", json=req(8))
        text = client.get("/metrics").text
    assert 'posteriorcache_routed_total{route="protected"} 0' in text
    assert 'posteriorcache_routed_total{route="explore"} 0' in text
    assert "posteriorcache_router_delay_inflicted_seconds_total" in text
    assert "delay_inflicted_s" in client.get("/stats").json()["router"]


# --- lifetime concurrency feature and stale-replica probes -----------------------


def recorder(router, i=0):
    seen = []
    router.latency[i].observe = lambda s, t, calls, load: seen.append((s, t, calls, load))
    return seen


def test_lifetime_feature_reports_mean_concurrency_not_send_count():
    clock = Clock()
    for feature, expected in (("lifetime", 1 / 3), ("send", 0)):
        router = ReplicaRouter(
            [MockBackend(time_scale=0)], policy="cost_slo", clock=clock,
            latency_feature=feature,
        )
        seen = recorder(router)
        clock.t = 0.0
        a, b = req(10), req(20)
        router._start(a)
        load_a = router._load_before(0, a)  # A alone when sent
        clock.t = 1.0
        router._start(b)  # B joins A's batch
        load_b = router._load_before(0, b)
        clock.t = 2.0
        router._finish(0, b)
        router._observe(0, 1.0, load_b, b, None)
        clock.t = 3.0
        router._finish(0, a)
        router._observe(0, 0.0, load_a, a, None)
        # B shared all of its second with A; A had company for 1 s of 3.
        assert seen[0][2] == pytest.approx(1.0)
        assert seen[1][2] == pytest.approx(expected)
        assert seen[1][3] == 0 and seen[1][0] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        ReplicaRouter([MockBackend(time_scale=0)], latency_feature="nope")


def test_explore_probes_a_replica_whose_model_went_stale():
    router = seeded([3.0, 1.0], [0.01, 0.5], slo_s=1.0)  # cheap predicted 5 s
    assert router.choose(req(10))[0] == 0  # no probing by default
    router = seeded([3.0, 1.0], [0.01, 0.5], slo_s=1.0)
    router.explore_s = 2.0
    router.clock.t = 1.0
    assert router.choose(req(10))[0] == 0  # fed recently enough (t=0)
    router.clock.t = 2.5
    assert router._start(req(10)) == 1  # stale: one probe call
    assert router.explore_routes == 1
    assert router._start(req(10)) == 0  # only one probe in flight at a time
    router._finish(1, req(10))
    assert router.choose(req(10))[0] == 1  # probe done but model not refreshed
    router._last_obs[1] = 2.5
    assert router.choose(req(10))[0] == 0
    assert router.stats()["explore_routes"] == 2
    with pytest.raises(ValueError):
        ReplicaRouter([MockBackend(time_scale=0)], explore_s=0)

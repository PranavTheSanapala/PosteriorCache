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


# --- ReplicaRouter integration -------------------------------------------

import asyncio  # noqa: E402

from posteriorcache.gateway.backends import MockBackend  # noqa: E402
from posteriorcache.gateway.router import ReplicaRouter  # noqa: E402


class Fixed(MockBackend):
    """Answers after ``delay`` seconds, or raises ``exc``."""

    def __init__(self, delay: float, exc: Exception | None = None):
        super().__init__(time_scale=0)
        self.delay = delay
        self.exc = exc
        self.cancelled = 0

    async def complete(self, body):
        self.calls += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.exc is not None:
            raise self.exc
        return self._response(body, "p", 1, 1)


BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}


def warm(policy: HedgePolicy, latency: float, n: int = 20) -> HedgePolicy:
    for _ in range(n):
        policy.observe(latency)
    return policy


def test_straggler_is_hedged_and_loser_cancelled():
    slow, fast = Fixed(1.0), Fixed(0.01)
    hedge = warm(HedgePolicy(quantile=0.5), 0.02)
    router = ReplicaRouter([slow, fast], policy="round_robin", hedge=hedge)

    async def go():
        t0 = asyncio.get_running_loop().time()
        await router.complete(BODY)
        return asyncio.get_running_loop().time() - t0

    elapsed = asyncio.run(go())
    assert elapsed < 0.2
    assert slow.cancelled == 1 and fast.calls == 1
    assert hedge.hedges == 1 and hedge.hedge_wins == 1
    assert [r.in_flight for r in router.replicas] == [0, 0]
    assert router.stats()["hedging"]["hedge_wins"] == 1


def test_fast_primary_is_not_hedged():
    a, b = Fixed(0.001), Fixed(0.001)
    hedge = warm(HedgePolicy(quantile=0.5), 0.5)
    router = ReplicaRouter([a, b], policy="round_robin", hedge=hedge)
    asyncio.run(router.complete(BODY))
    assert hedge.hedges == 0 and a.calls + b.calls == 1


def test_cold_policy_does_not_hedge():
    slow, fast = Fixed(0.05), Fixed(0.001)
    hedge = HedgePolicy(min_samples=5)
    router = ReplicaRouter([slow, fast], policy="round_robin", hedge=hedge)
    asyncio.run(router.complete(BODY))
    assert hedge.hedges == 0 and fast.calls == 0
    assert hedge.stats()["samples"] == 1


def test_budget_exhausted_waits_for_primary():
    slow, fast = Fixed(0.05), Fixed(0.001)
    hedge = warm(HedgePolicy(quantile=0.5, budget=0.0, burst=0), 0.001)
    router = ReplicaRouter([slow, fast], policy="round_robin", hedge=hedge)
    asyncio.run(router.complete(BODY))
    assert hedge.denied == 1 and fast.calls == 0


def test_failed_primary_falls_back_to_retry():
    dead, ok = Fixed(0.0, ConnectionError("refused")), Fixed(0.001)
    hedge = warm(HedgePolicy(quantile=0.5), 1.0)
    router = ReplicaRouter([dead, ok], policy="round_robin", hedge=hedge)
    resp = asyncio.run(router.complete(BODY))
    assert resp["choices"]
    assert router.retries == 1 and hedge.hedges == 0
    assert router.replicas[0].failures == 1


def test_hedge_failure_keeps_waiting_for_primary():
    slow, dead = Fixed(0.05), Fixed(0.0, ConnectionError("refused"))
    hedge = warm(HedgePolicy(quantile=0.5), 0.001)
    router = ReplicaRouter([slow, dead], policy="round_robin", hedge=hedge)
    resp = asyncio.run(router.complete(BODY))
    assert resp["choices"] and slow.cancelled == 0
    assert hedge.hedges == 1 and hedge.hedge_wins == 0


def test_client_error_is_raised_and_race_cancelled():
    class Bad(Exception):
        response = type("R", (), {"status_code": 400})()

    slow, bad = Fixed(1.0), Fixed(0.0, Bad("400"))
    hedge = warm(HedgePolicy(quantile=0.5), 0.001)
    router = ReplicaRouter([slow, bad], policy="round_robin", hedge=hedge)
    with pytest.raises(Bad):
        asyncio.run(router.complete(BODY))
    assert slow.cancelled == 1
    assert [r.in_flight for r in router.replicas] == [0, 0]


def test_cli_wires_hedging_and_metrics():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.__main__ import build_app, build_parser

    args = build_parser().parse_args(
        ["--mock-replicas", "2", "--mock-time-scale", "0",
         "--hedge-quantile", "0.9", "--hedge-budget", "0.1"]
    )
    app = build_app(args)
    hedge = app.state.backend.hedge
    assert (hedge.quantile, hedge.budget) == (0.9, 0.1)
    text = TestClient(app).get("/metrics").text
    assert 'posteriorcache_hedges_total{outcome="won"} 0' in text

    off = build_app(build_parser().parse_args(["--mock-replicas", "2"]))
    assert off.state.backend.hedge is None

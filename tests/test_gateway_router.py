import asyncio
import random

import pytest

from softmaxx.gateway.backends import MockBackend, OpenAICompatibleBackend
from softmaxx.gateway.router import ReplicaRouter

SYSTEMS = [f"System prompt for app {k}. " * 30 for k in range(4)]


def body(app: int, q: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEMS[app]},
            {"role": "user", "content": q},
        ],
        "max_tokens": 1,
    }


def run_all(router, bodies):
    async def go():
        for b in bodies:
            await router.complete(b)

    asyncio.run(go())


def test_rejects_bad_config():
    with pytest.raises(ValueError):
        ReplicaRouter([])
    with pytest.raises(ValueError):
        ReplicaRouter([MockBackend(time_scale=0)], policy="random")


def test_round_robin_cycles():
    backends = [MockBackend(time_scale=0) for _ in range(3)]
    router = ReplicaRouter(backends, policy="round_robin")
    run_all(router, [body(0, str(i)) for i in range(6)])
    assert [b.calls for b in backends] == [2, 2, 2]


def test_cache_aware_keeps_an_app_on_one_replica():
    backends = [MockBackend(time_scale=0, prefix_cache_blocks=10_000) for _ in range(4)]
    router = ReplicaRouter(backends, policy="cache_aware")
    rng = random.Random(7)
    apps = [rng.randrange(4) for _ in range(40)]
    run_all(router, [body(a, f"question {i}") for i, a in enumerate(apps)])
    # Each app's system prompt is prefilled once, on its own replica.
    assert sorted(b.calls for b in backends) == sorted(apps.count(a) for a in range(4))
    assert router.affinity_routes == 36
    rr = [MockBackend(time_scale=0, prefix_cache_blocks=10_000) for _ in range(4)]
    run_all(
        ReplicaRouter(rr, policy="round_robin"),
        [body(a, f"question {i}") for i, a in enumerate(apps)],
    )
    aware_prefill = sum(b.prompt_tokens_processed for b in backends)
    rr_prefill = sum(b.prompt_tokens_processed for b in rr)
    assert aware_prefill < 0.5 * rr_prefill


def test_cache_aware_falls_back_when_imbalanced():
    router = ReplicaRouter(
        [MockBackend(time_scale=0) for _ in range(2)], balance_abs=2, balance_rel=1.0
    )
    i0 = router._start(body(0, "a"))
    for _ in range(2):  # pile in-flight requests on the warm replica
        assert router._start(body(0, "b")) == i0
    # The fleet is now imbalanced, so the hot prefix spills to the other one.
    assert router._start(body(0, "c")) != i0
    assert router.balanced_routes >= 2


def test_stream_routes_and_releases():
    backends = [MockBackend(time_scale=0) for _ in range(2)]
    router = ReplicaRouter(backends, policy="least_loaded")

    async def go():
        return [c async for c in router.stream(body(1, "hi"))]

    assert asyncio.run(go())
    rep = router.stats()["replicas"][0]
    assert (rep["requests"], rep["in_flight"]) == (1, 0)


def test_gateway_cli_builds_router_over_mock_replicas():
    from fastapi.testclient import TestClient

    from softmaxx.gateway.__main__ import build_app, build_parser

    args = ["--mock-replicas", "3", "--route", "cache_aware", "--mock-time-scale", "0"]
    app = build_app(build_parser().parse_args(args))
    assert isinstance(app.state.backend, ReplicaRouter)
    assert len(app.state.backend.backends) == 3
    client = TestClient(app)
    for i in range(4):
        client.post("/v1/chat/completions", json=body(0, f"question {i}"))
    stats = client.get("/stats").json()["router"]
    assert stats["affinity_routes"] == 3
    assert sum(r["requests"] for r in stats["replicas"]) == 4
    text = client.get("/metrics").text
    assert 'softmaxx_routed_total{route="affinity"} 3' in text
    assert 'softmaxx_replica_requests_total{replica="2"}' in text


def test_gateway_cli_splits_upstream_list():
    from softmaxx.gateway.__main__ import build_app, build_parser

    args = build_parser().parse_args(["--upstream", "http://a/v1, http://b/v1", "--route", "round_robin"])
    router = build_app(args).state.backend
    assert router.policy == "round_robin" and len(router.backends) == 2
    one = build_app(build_parser().parse_args(["--upstream", "http://a/v1"])).state.backend
    assert not isinstance(one, ReplicaRouter)


def _reuse(router):
    names = ("prompt_tokens", "cached_tokens", "expected_cached_tokens")
    return [tuple(r[n] for n in names) for r in router.stats()["replicas"]]


def test_counts_the_tokens_the_servers_say_they_reused():
    backends = [MockBackend(time_scale=0, prefix_cache_blocks=10_000) for _ in range(2)]
    router = ReplicaRouter(backends)
    run_all(router, [body(0, f"question {i}") for i in range(5)])

    async def stream():
        return [c async for c in router.stream(body(0, "streamed"))]

    asyncio.run(stream())
    [(sent, cached, expected), unused] = _reuse(router)
    assert sent == backends[0].prompt_tokens_processed + backends[0].prefix_tokens_reused
    assert cached == backends[0].prefix_tokens_reused > 0
    assert expected == pytest.approx(cached, rel=0.05)
    assert unused == (0, None, 0)


def test_a_restarted_server_shows_as_less_reuse_than_expected():
    backend = MockBackend(time_scale=0, prefix_cache_blocks=10_000)
    router = ReplicaRouter([backend])
    run_all(router, [body(0, "a"), body(0, "b")])
    backend._blocks.clear()  # the server restarted; the router was not told
    run_all(router, [body(0, "c")])
    [(_, cached, expected)] = _reuse(router)
    assert expected > 1.9 * cached  # it expected two hits and got one


def test_a_server_that_reports_nothing_is_not_counted_as_zero():
    from fastapi.testclient import TestClient

    from softmaxx.gateway.app import create_app

    router = ReplicaRouter([MockBackend(time_scale=0) for _ in range(2)])
    client = TestClient(create_app(router))
    client.post("/v1/chat/completions", json=body(0, "hi"))
    assert [r["cached_tokens"] for r in client.get("/stats").json()["router"]["replicas"]] == [None, None]
    text = client.get("/metrics").text
    assert "softmaxx_replica_cached_tokens_total{" not in text
    sent = router.stats()["replicas"][0]["prompt_tokens"]
    assert f'softmaxx_replica_prompt_tokens_total{{replica="0"}} {sent}' in text


def test_a_stream_is_billed_for_the_tokens_it_produced():
    class Short(MockBackend):
        async def stream(self, body):
            yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
            yield {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}

    router = ReplicaRouter([Short()], prices=[2.0])

    async def go():
        async for _ in router.stream({**body(0, "hi"), "max_tokens": 500}):
            pass

    asyncio.run(go())
    assert router.cost == 6.0  # not 1000, the most it could have produced


def test_stats_name_each_server_without_its_password():
    router = ReplicaRouter([
        OpenAICompatibleBackend("http://user:secret@gpu-1:8000/v1"), MockBackend(time_scale=0)])
    urls = [r["url"] for r in router.stats()["replicas"]]
    assert urls[0].startswith("http://gpu-1:8000/v1") and "secret" not in str(router.stats())
    assert urls[1] is None

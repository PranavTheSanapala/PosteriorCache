import asyncio

import pytest

from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.router import ReplicaRouter, is_replica_fault


class Down(MockBackend):
    """A replica that fails every call while ``down`` is set."""

    def __init__(self, exc: Exception | None = None, fail_after_chunks: int = 0):
        super().__init__(time_scale=0)
        self.down = True
        self.exc = exc or ConnectionError("connection refused")
        self.fail_after_chunks = fail_after_chunks
        self.attempts = 0

    async def complete(self, body):
        self.attempts += 1
        if self.down:
            raise self.exc
        return await super().complete(body)

    async def stream(self, body):
        self.attempts += 1
        n = 0
        async for chunk in super().stream(body):
            if self.down and n >= self.fail_after_chunks:
                raise self.exc
            n += 1
            yield chunk


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code


class HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(status_code)
        self.response = _Resp(status_code)


def body(q: str) -> dict:
    return {"messages": [{"role": "user", "content": q}], "max_tokens": 2}


def complete(router, q="hi"):
    return asyncio.run(router.complete(body(q)))


def test_fault_classification():
    assert is_replica_fault(ConnectionError())
    assert is_replica_fault(TimeoutError())
    assert is_replica_fault(HTTPError(503))
    assert is_replica_fault(HTTPError(429))
    assert not is_replica_fault(HTTPError(400))
    assert not is_replica_fault(HTTPError(404))


def test_failed_call_is_retried_on_another_replica():
    down, up = Down(), MockBackend(time_scale=0)
    router = ReplicaRouter([down, up], policy="round_robin")
    resp = complete(router)
    assert resp["choices"]
    assert down.attempts == 1 and up.calls == 1
    st = router.stats()
    assert st["retries"] == 1 and st["failed_requests"] == 0
    assert st["replicas"][0]["failures"] == 1


def test_replica_is_ejected_then_recovers_half_open():
    clock = Clock()
    down, up = Down(), MockBackend(time_scale=0)
    router = ReplicaRouter(
        [down, up], policy="round_robin", fail_threshold=2, eject_s=5.0, clock=clock
    )
    for q in "abcd":
        complete(router, q)
    assert down.attempts == 2  # ejected after the second failure
    assert not router.healthy(0)
    assert router.stats()["replicas"][0]["ejections"] == 1
    for q in "efgh":
        complete(router, q)
    assert down.attempts == 2  # no traffic while ejected
    assert router.retries == 2

    # Half-open: one failure after the ejection ends puts it straight back out.
    clock.t = 6.0
    assert router.healthy(0)
    for q in "ijkl":
        complete(router, q)
    assert down.attempts == 3 and router.stats()["replicas"][0]["ejections"] == 2

    # Back up: one success closes the breaker.
    clock.t = 12.0
    down.down = False
    for q in "mnop":
        complete(router, q)
    assert down.attempts == 5 and router.healthy(0)
    assert router.replicas[0].consecutive_failures == 0


def test_ejection_drops_cached_prefixes():
    clock = Clock()
    down = Down()
    down.down = False
    router = ReplicaRouter([down, MockBackend(time_scale=0)], fail_threshold=1, clock=clock)
    long_q = "shared system prompt " * 20
    complete(router, long_q)
    owner = max(range(2), key=lambda i: len(router.replicas[i].blocks))
    assert owner == 0 and router.replicas[0].blocks
    down.down = True
    complete(router, long_q + "again")  # affinity to 0 fails, retried on 1
    assert not router.replicas[0].blocks and not router.healthy(0)


def test_client_errors_are_not_retried_or_counted():
    bad = Down(HTTPError(400))
    router = ReplicaRouter([bad, MockBackend(time_scale=0)], policy="round_robin")
    with pytest.raises(HTTPError):
        complete(router)
    assert router.retries == 0 and router.replicas[0].failures == 0


def test_gives_up_after_max_attempts():
    replicas = [Down() for _ in range(3)]
    router = ReplicaRouter(replicas, policy="round_robin", max_attempts=2)
    with pytest.raises(ConnectionError):
        complete(router)
    assert sum(r.attempts for r in replicas) == 2
    assert router.failed_requests == 1
    assert all(r.in_flight == 0 for r in router.replicas)


def test_fails_open_when_every_replica_is_ejected():
    clock = Clock()
    a = Down()
    router = ReplicaRouter([a], fail_threshold=1, eject_s=60.0, clock=clock)
    with pytest.raises(ConnectionError):
        complete(router)
    assert not router.healthy(0)
    a.down = False
    assert complete(router)["choices"]  # still tried, and the success heals it
    assert a.attempts == 2


def test_stream_retried_only_before_first_chunk():
    async def collect(router):
        return [c async for c in router.stream(body("hi"))]

    down, up = Down(fail_after_chunks=0), MockBackend(time_scale=0)
    router = ReplicaRouter([down, up], policy="round_robin")
    assert asyncio.run(collect(router))
    assert router.retries == 1 and up.calls == 1

    mid = Down(fail_after_chunks=1)
    router = ReplicaRouter([mid, MockBackend(time_scale=0)], policy="round_robin")
    with pytest.raises(ConnectionError):
        asyncio.run(collect(router))
    assert router.retries == 0 and router.failed_requests == 1
    assert router.replicas[0].in_flight == 0


def test_gateway_fails_over_and_reports_health():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app

    clock = Clock()
    down = Down()
    router = ReplicaRouter(
        [down, MockBackend(time_scale=0)], policy="round_robin", fail_threshold=1, clock=clock
    )
    client = TestClient(create_app(router))
    for i in range(4):
        r = client.post("/v1/chat/completions", json=body(f"q{i}"))
        assert r.status_code == 200
    assert down.attempts == 1
    metrics = client.get("/metrics").text
    assert 'posteriorcache_replica_healthy{replica="0"} 0' in metrics
    assert 'posteriorcache_replica_failures_total{replica="0"} 1' in metrics
    assert "posteriorcache_router_retries_total 1" in metrics
    assert client.get("/stats").json()["router"]["replicas"][0]["ejections"] == 1


def test_gateway_returns_502_when_every_replica_fails():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app

    router = ReplicaRouter([Down(), Down()], policy="round_robin")
    client = TestClient(create_app(router))
    r = client.post("/v1/chat/completions", json=body("x"))
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"
    assert r.headers["X-PosteriorCache"] == "upstream_error"
    assert "upstream_error" in client.get("/metrics").text


def test_cli_wires_failover_flags():
    from posteriorcache.gateway.__main__ import build_app, build_parser

    args = build_parser().parse_args(
        ["--mock-replicas", "2", "--fail-threshold", "5", "--eject-seconds", "2", "--max-attempts", "3"]
    )
    app = build_app(args)
    router = app.state.backend
    assert (router.fail_threshold, router.eject_s, router.max_attempts) == (5, 2.0, 3)

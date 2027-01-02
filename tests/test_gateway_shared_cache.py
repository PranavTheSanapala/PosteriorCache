"""Several gateways over one real Redis, and what happens when it misbehaves."""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import asynccontextmanager

import httpx
import pytest

from softmaxx.gateway.__main__ import build_app, parse_args
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.response_cache import ResponseCache
from softmaxx.gateway.shared_cache import PREFIX, SharedCache, connect
from softmaxx.gateway.tenants import TenantLimiter

pytestmark = pytest.mark.anyio
# CI installs Redis, so there a missing one fails these tests instead of skipping them.
needs_redis = pytest.mark.skipif(
    shutil.which("redis-server") is None and not os.environ.get("CI"), reason="needs redis-server"
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def start_redis(port: int) -> subprocess.Popen:
    server = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 10
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return server
        except OSError:
            assert server.poll() is None and time.monotonic() < deadline, "redis-server did not start"
            time.sleep(0.02)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def redis_port():
    port = free_port()
    server = start_redis(port)
    yield port
    server.kill()
    server.wait()


class Counting(MockBackend):
    def __init__(self):
        super().__init__(time_scale=0)
        self.calls = 0

    async def complete(self, body):
        self.calls += 1
        return await super().complete(body)

    async def stream(self, body):
        self.calls += 1
        async for chunk in super().stream(body):
            yield chunk


@asynccontextmanager
async def gateway(port, **kw):
    shared = SharedCache(connect(f"redis://127.0.0.1:{port}/0"), **kw.pop("shared_kw", {}))
    app = create_app(Counting(), shared=shared, **kw)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        client.app = app
        try:
            yield client
        finally:
            await shared.aclose()


async def ask(client, text="hi", headers=None, **fields):
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": text}], **fields}
    reply = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert reply.status_code == 200, reply.text
    await client.app.state.shared.flush()
    return reply


@needs_redis
async def test_an_answer_one_gateway_paid_for_is_a_hit_on_the_other(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        first = await ask(a)
        second = await ask(b)
        assert (first.headers["x-softmaxx"], second.headers["x-softmaxx"]) == ("miss", "hit")
        assert first.json()["choices"] == second.json()["choices"]
        assert b.app.state.backend.calls == 0
        await ask(b)  # from its own memory now
        assert (await b.get("/stats")).json()["shared_cache"] == {
            "available": True, "hits": 1, "misses": 0, "stored": 0, "errors": 0, "skipped": 0,
        }
        assert 'softmaxx_shared_cache_total{event="hits"} 1' in (await b.get("/metrics")).text


@needs_redis
async def test_streams_and_plain_requests_share_answers_across_gateways(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        await ask(a, stream=True)
        assert (await ask(b)).headers["x-softmaxx"] == "hit"
        await ask(a, "other")
        reply = await ask(b, "other", stream=True)
        assert reply.headers["x-softmaxx"] == "hit" and "data: [DONE]" in reply.text
        assert b.app.state.backend.calls == 0


@needs_redis
async def test_freshness_directives_reach_the_shared_cache(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        await ask(a, "private", headers={"Cache-Control": "no-store"})
        assert (await ask(b, "private")).headers["x-softmaxx"] == "miss"
        await ask(a, "news")
        assert (await ask(b, "news", headers={"Cache-Control": "no-cache"})).headers["x-softmaxx"] == "miss"


@needs_redis
async def test_age_and_lifetime_go_on_from_the_first_answer(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        await ask(a, "x", headers={"X-Softmaxx-TTL": "60"})
        [name] = await a.app.state.shared.client.keys(PREFIX + "*")
        await a.app.state.shared.client.pexpire(name, 20_000)  # as if 40 s had passed
        assert (await ask(b, "x", headers={"Cache-Control": "max-age=30"})).headers["x-softmaxx"] == "miss"
        await b.app.state.shared.client.pexpire(name, 20_000)
        async with gateway(redis_port) as c:
            reply = await ask(c, "x")
            assert reply.headers["x-softmaxx"] == "hit"
            first_ttl = json.loads(await c.app.state.shared.client.get(name))["ttl"]
            assert int(reply.headers["age"]) == pytest.approx(first_ttl - 20, abs=2)


@needs_redis
async def test_a_gateway_never_serves_answers_older_than_its_own_ttl(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port, cache=ResponseCache(ttl_s=10)) as b:
        await ask(a)
        [name] = await a.app.state.shared.client.keys(PREFIX + "*")
        await a.app.state.shared.client.pexpire(name, 3_580_000)  # 20 s old
        assert (await ask(b)).headers["x-softmaxx"] == "miss"


@needs_redis
async def test_tenant_scope_holds_across_gateways(redis_port):
    def kw():
        return {"cache_scope": "tenant", "tenants": TenantLimiter(api_keys={"k1": "one", "k2": "two"})}

    def key(k):
        return {"Authorization": f"Bearer {k}"}

    async with gateway(redis_port, **kw()) as a, gateway(redis_port, **kw()) as b:
        await ask(a, headers=key("k1"))
        assert (await ask(b, headers=key("k2"))).headers["x-softmaxx"] == "miss"
        assert (await ask(b, headers=key("k1"))).headers["x-softmaxx"] == "hit"
        assert b.app.state.cache.owner_entries() == {"one": 1, "two": 1}


@needs_redis
async def test_a_quote_knows_about_the_shared_answer(redis_port):
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        await ask(a)
        quote = await b.post("/v1/chat/completions/quote", json=body)
        assert quote.status_code == 200, quote.text
        assert quote.json()["cache"] == "hit"


@needs_redis
async def test_an_entry_for_another_question_is_not_served(redis_port):
    async with gateway(redis_port) as a:
        shared = a.app.state.shared
        for bad in (b"not json", b"[]", json.dumps({"key": "other", "ttl": 9, "response": {}}).encode()):
            await shared.client.set(PREFIX + "mine", bad, px=9000)
            assert await shared.get("mine") is None
        assert shared.stats()["misses"] == 3 and shared.available


@needs_redis
async def test_clients_that_leave_do_not_mix_up_answers(redis_port):
    """Reads given up half way must not leave their reply for the next reader."""
    async with gateway(redis_port) as a:
        shared = a.app.state.shared
        for i in range(50):
            shared.put(str(i), {"n": i}, 60)
        await shared.flush()

        async def read(i):
            found = await shared.get(str(i))
            return found is None or found.response == {"n": i}

        for turns in range(12):
            tasks = [asyncio.create_task(read(i)) for i in range(50)]
            for _ in range(turns):
                await asyncio.sleep(0)
            for t in tasks[::2]:
                t.cancel()
            done = await asyncio.gather(*tasks, return_exceptions=True)
            assert all(r is True or isinstance(r, asyncio.CancelledError) for r in done)
        assert shared.errors == 0


@needs_redis
async def test_answers_go_on_while_redis_is_down_and_sharing_resumes():
    port, now = free_port(), 0.0
    server = start_redis(port)
    try:
        async with gateway(port, shared_kw={"clock": lambda: now}) as a, gateway(port) as b:
            await ask(a, "before")
            server.kill()
            server.wait()
            assert (await ask(a, "during")).headers["x-softmaxx"] == "miss"
            assert (await ask(a, "before")).headers["x-softmaxx"] == "hit"  # its own memory
            stats = a.app.state.shared.stats()
            assert not stats["available"] and stats["errors"] == 1 and stats["skipped"] >= 1
            server = start_redis(port)
            now = 6.0
            await ask(a, "after")
            assert a.app.state.shared.available
            assert (await ask(b, "after")).headers["x-softmaxx"] == "hit"
    finally:
        server.kill()
        server.wait()


@needs_redis
async def test_a_full_redis_refuses_answers_but_still_gives_them(redis_port):
    async with gateway(redis_port) as a, gateway(redis_port) as b:
        await ask(a, "kept")
        await a.app.state.shared.client.config_set("maxmemory", "1")
        await ask(a, "refused")
        stats = a.app.state.shared.stats()
        assert stats["available"] and stats["errors"] == 1
        assert (await ask(b, "kept")).headers["x-softmaxx"] == "hit"


async def test_a_silent_redis_costs_one_request_a_short_wait():
    """It accepts connections and says nothing, as a stuck host does."""
    async def silent(reader, _writer):
        await reader.read()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        async with gateway(port, shared_kw={"timeout_s": 0.1}) as a:
            start = time.monotonic()
            for i in range(20):
                assert (await ask(a, str(i))).headers["x-softmaxx"] == "miss"
            assert time.monotonic() - start < 1.5  # 20 waits would be 2 s
            assert a.app.state.shared.stats()["errors"] == 1
    finally:
        server.close()


def test_the_flag_and_what_it_refuses(monkeypatch):
    app = build_app(parse_args(["--upstream", "mock", "--shared-cache", "redis://localhost:1/0"]))
    assert app.state.shared is not None  # a Redis that is down does not stop the start
    with pytest.raises(SystemExit) as refused:
        build_app(parse_args(["--upstream", "mock", "--shared-cache", "me:secret@localhost:6379"]))
    assert "secret" not in str(refused.value)
    monkeypatch.setenv("SOFTMAXX_SHARED_CACHE", "redis://elsewhere:6379/2")
    assert parse_args(["--upstream", "mock"]).shared_cache == "redis://elsewhere:6379/2"
    monkeypatch.delenv("SOFTMAXX_SHARED_CACHE")
    assert build_app(parse_args(["--upstream", "mock"])).state.shared is None

import asyncio

import httpx
import pytest

from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.embeddings import (
    BadEmbeddingRequest,
    EmbeddingCache,
    EmbeddingService,
    decode_base64,
    encode_base64,
    normalize_inputs,
)
from posteriorcache.gateway.router import ReplicaRouter


def run(coro):
    return asyncio.run(coro)


def test_normalize_inputs_shapes():
    assert normalize_inputs("a") == ["a"]
    assert normalize_inputs(["a", "b"]) == ["a", "b"]
    assert normalize_inputs([1, 2, 3]) == [[1, 2, 3]]
    assert normalize_inputs([[1, 2], "x"]) == [[1, 2], "x"]
    for bad in (None, [], [None], [[]], 5, [True]):
        with pytest.raises(BadEmbeddingRequest):
            normalize_inputs(bad)


def test_base64_roundtrip_float32():
    vec = [0.5, -1.25, 3.0]
    assert decode_base64(encode_base64(vec)) == vec


def test_mock_embed_is_deterministic_unit_vectors():
    backend = MockBackend(time_scale=0)
    a = run(backend.embed({"model": "m", "input": ["x", "y"]}))
    b = run(backend.embed({"model": "m", "input": "x", "dimensions": 8}))
    v0 = a["data"][0]["embedding"]
    assert len(v0) == 64 and abs(sum(v * v for v in v0) - 1) < 1e-9
    assert a["data"][0]["embedding"] != a["data"][1]["embedding"]
    assert len(b["data"][0]["embedding"]) == 8
    assert backend.embed_calls == 2 and backend.embed_inputs == 3


def test_only_missing_inputs_go_upstream_in_order():
    backend = MockBackend(time_scale=0)
    svc = EmbeddingService(backend.embed)
    first, out1 = run(svc.embed({"model": "m", "input": ["a", "b"]}))
    assert out1.label == "miss" and out1.upstream == 2
    second, out2 = run(svc.embed({"model": "m", "input": ["b", "c", "a", "b"]}))
    assert (out2.hits, out2.upstream, out2.duplicates) == (2, 1, 1)
    assert out2.label == "partial"
    assert backend.embed_inputs == 3  # c was the only new input
    vec = {d["index"]: d["embedding"] for d in second["data"]}
    assert vec[0] == first["data"][1]["embedding"] == vec[3]
    assert vec[2] == first["data"][0]["embedding"]
    assert second["usage"]["prompt_tokens"] == 4  # every input billed, cached or not
    _, out3 = run(svc.embed({"model": "m", "input": "c"}))
    assert out3.label == "hit"


def test_key_includes_model_and_dimensions():
    backend = MockBackend(time_scale=0)
    svc = EmbeddingService(backend.embed)
    run(svc.embed({"model": "m", "input": "a"}))
    run(svc.embed({"model": "m2", "input": "a"}))
    run(svc.embed({"model": "m", "input": "a", "dimensions": 8}))
    run(svc.embed({"model": "m", "input": "a"}, namespace="tenant-b"))
    assert backend.embed_calls == 4


def test_base64_and_float_share_entries():
    backend = MockBackend(time_scale=0)
    svc = EmbeddingService(backend.embed)
    f, _ = run(svc.embed({"model": "m", "input": "a"}))
    b, out = run(svc.embed({"model": "m", "input": "a", "encoding_format": "base64"}))
    assert out.label == "hit"
    got = decode_base64(b["data"][0]["embedding"])
    assert got == pytest.approx(f["data"][0]["embedding"], rel=1e-6)
    with pytest.raises(BadEmbeddingRequest):
        run(svc.embed({"model": "m", "input": "a", "encoding_format": "int8"}))


def test_concurrent_identical_inputs_coalesce():
    backend = MockBackend(time_scale=1.0)

    async def main():
        svc = EmbeddingService(backend.embed)
        results = await asyncio.gather(
            *(svc.embed({"model": "m", "input": ["shared", f"own{i}"]}) for i in range(5))
        )
        return svc, results

    svc, results = run(main())
    assert backend.embed_inputs == 6  # "shared" embedded once, plus five own inputs
    assert sum(out.coalesced for _, out in results) == 4
    vecs = {tuple(r["data"][0]["embedding"]) for r, _ in results}
    assert len(vecs) == 1
    assert svc.stats()["upstream_inputs"] == 6


def test_upstream_error_reaches_waiters_and_nothing_is_cached():
    class Failing:
        calls = 0

        async def embed(self, body):
            self.calls += 1
            await asyncio.sleep(0.01)
            raise httpx.ConnectError("down")

    backend = Failing()

    async def main():
        svc = EmbeddingService(backend.embed)
        res = await asyncio.gather(
            svc.embed({"model": "m", "input": "a"}),
            svc.embed({"model": "m", "input": "a"}),
            return_exceptions=True,
        )
        return svc, res

    svc, res = run(main())
    assert all(isinstance(r, httpx.ConnectError) for r in res)
    assert backend.calls == 1 and len(svc.cache) == 0 and not svc._inflight


def test_bypass_skips_cache():
    backend = MockBackend(time_scale=0)
    svc = EmbeddingService(backend.embed)
    run(svc.embed({"model": "m", "input": "a"}))
    _, out = run(svc.embed({"model": "m", "input": "a"}, use_cache=False))
    assert out.upstream == 1 and backend.embed_calls == 2


def test_cache_lru_eviction():
    cache = EmbeddingCache(capacity=2)
    cache.put("a", [1.0], 1)
    cache.put("b", [2.0], 1)
    assert cache.get("a") is not None
    cache.put("c", [3.0], 1)
    assert cache.get("b") is None and cache.evictions == 1 and len(cache) == 2


def test_cache_snapshot_roundtrip_keeps_lru_order(tmp_path):
    cache = EmbeddingCache(capacity=10)
    cache.put("a", [0.5, -1.25], 3)
    cache.put("b", [2.0, 0.0], 4)
    cache.get("a")  # a is now most recent
    path = tmp_path / "emb.jsonl"
    assert cache.save(path) == 2
    fresh = EmbeddingCache(capacity=10)
    assert fresh.load(path) == 2
    assert fresh.get("a") == ([0.5, -1.25], 3) and fresh.get("b") == ([2.0, 0.0], 4)
    assert list(fresh._entries) == ["a", "b"]  # LRU first: b was touched last above


def test_cache_load_live_entries_win_and_trim(tmp_path):
    old = EmbeddingCache()
    for k in "abc":
        old.put(k, [1.0], 1)
    path = tmp_path / "emb.jsonl"
    old.save(path)
    cache = EmbeddingCache(capacity=3)
    cache.put("c", [9.0], 2)
    cache.put("d", [8.0], 2)
    assert cache.load(path) == 1  # a trimmed, b restored, c kept live
    assert cache.get("a") is None and cache.get("c") == ([9.0], 2)
    assert cache.get("b") == ([1.0], 1) and len(cache) == 3


def test_cache_load_missing_and_bad_files(tmp_path):
    cache = EmbeddingCache()
    assert cache.load(tmp_path / "nope") == 0
    bad = tmp_path / "bad"
    bad.write_text('{"version": 1}\n')
    with pytest.raises(ValueError):
        cache.load(bad)


def test_router_embed_fails_over():
    class Down:
        async def embed(self, body):
            raise httpx.ConnectError("down")

    good = MockBackend(time_scale=0)
    router = ReplicaRouter([Down(), good], policy="least_loaded")
    resp = run(router.embed({"model": "m", "input": ["a", "b"]}))
    assert len(resp["data"]) == 2 and good.embed_calls == 1
    assert router.retries == 1


# --- gateway integration -------------------------------------------------
from fastapi.testclient import TestClient  # noqa: E402

from posteriorcache.gateway.app import create_app  # noqa: E402
from posteriorcache.gateway.tenants import TenantLimiter  # noqa: E402


def test_gateway_embeddings_endpoint_caches_per_input():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    r = client.post("/v1/embeddings", json={"model": "m", "input": ["a", "b"]})
    assert r.status_code == 200 and r.headers["x-posteriorcache"] == "miss"
    assert r.headers["x-posteriorcache-inputs-cached"] == "0/2"
    body = r.json()
    assert body["object"] == "list" and [d["index"] for d in body["data"]] == [0, 1]
    r = client.post("/v1/embeddings", json={"model": "m", "input": ["a", "c"]})
    assert r.headers["x-posteriorcache"] == "partial"
    assert r.headers["x-posteriorcache-inputs-cached"] == "1/2"
    r = client.post("/v1/embeddings", json={"model": "m", "input": "c", "encoding_format": "base64"})
    assert r.headers["x-posteriorcache"] == "hit" and isinstance(r.json()["data"][0]["embedding"], str)
    assert backend.embed_inputs == 3
    r = client.post("/v1/embeddings", json={"model": "m", "input": "c"}, headers={"Cache-Control": "no-cache"})
    assert r.headers["x-posteriorcache"] == "bypass" and backend.embed_inputs == 4
    stats = client.get("/stats").json()["embeddings"]
    assert stats["hits"] == 2 and stats["upstream_inputs"] == 4  # the bypass went upstream too
    metrics = client.get("/metrics").text
    assert 'posteriorcache_embedding_inputs_total{outcome="hits"} 2' in metrics
    assert "posteriorcache_embedding_upstream_calls_total 3" in metrics


def test_gateway_embeddings_rejects_bad_input():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.post("/v1/embeddings", json={"model": "m", "input": []})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_input"
    r = client.post("/v1/embeddings", json=["nope"])
    assert r.status_code == 400


def test_gateway_embeddings_404_without_embed_backend():
    class ChatOnly:
        async def complete(self, body):
            return {}

    client = TestClient(create_app(ChatOnly()))
    assert client.post("/v1/embeddings", json={"model": "m", "input": "a"}).status_code == 404


def test_gateway_embeddings_upstream_error_is_502():
    class Down(MockBackend):
        async def embed(self, body):
            raise httpx.ConnectError("down")

    client = TestClient(create_app(Down(time_scale=0)))
    r = client.post("/v1/embeddings", json={"model": "m", "input": "a"})
    assert r.status_code == 502 and r.headers["x-posteriorcache"] == "upstream_error"


def test_gateway_embedding_hits_are_free_against_token_budget():
    lim = TenantLimiter(tokens_per_minute=1)
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend, tenants=lim))
    assert client.post("/v1/embeddings", json={"model": "m", "input": "abcdefgh"}).status_code == 200
    for _ in range(2):  # budget overdrawn, but repeats never reach the backend
        r = client.post("/v1/embeddings", json={"model": "m", "input": "abcdefgh"})
        assert r.status_code == 200 and r.headers["x-posteriorcache"] == "hit"
    r = client.post("/v1/embeddings", json={"model": "m", "input": ["abcdefgh", "new"]})
    assert r.status_code == 429
    assert backend.embed_calls == 1


def test_gateway_embeddings_tenant_scope_isolates():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend, cache_scope="tenant", tenants=TenantLimiter()))
    for tenant in ("a", "b", "a"):
        client.post(
            "/v1/embeddings", json={"model": "m", "input": "x"}, headers={"X-PosteriorCache-Tenant": tenant}
        )
    assert backend.embed_calls == 2


def test_cli_sizes_embedding_cache():
    from posteriorcache.gateway.__main__ import build_app, parse_args

    app = build_app(parse_args(["--embedding-cache-size", "7"]))
    assert app.state.embeddings.cache.capacity == 7


def test_waiters_get_vectors_when_the_first_caller_is_cancelled():
    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()

    async def slow_embed(body):
        await gate.wait()
        return await backend.embed(body)

    async def main():
        svc = EmbeddingService(slow_embed)
        first = asyncio.create_task(svc.embed({"model": "m", "input": "a"}))
        await asyncio.sleep(0)
        joined = asyncio.create_task(svc.embed({"model": "m", "input": "a"}))
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        gate.set()
        return await asyncio.wait_for(joined, 2)

    reply, out = run(main())
    assert out.label == "coalesced"
    assert len(reply["data"]) == 1
    assert backend.embed_calls == 1


def test_malformed_usage_fails_waiters_instead_of_hanging_them():
    async def bad_usage(body):
        await asyncio.sleep(0.01)
        return {"data": [{"index": 0, "embedding": [1.0]}], "usage": {"prompt_tokens": "many"}}

    async def main():
        svc = EmbeddingService(bad_usage)
        calls = (svc.embed({"model": "m", "input": "a"}) for _ in range(2))
        return await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), 2)

    assert [type(r) for r in run(main())] == [ValueError, ValueError]


def _embedding_race(arrivals, first_headers, joiner_input):
    """One slot, held by a chat call; ``first`` queues an embedding and a
    patient interactive request joins it, then a batch-only rival is behind."""
    import httpx

    from posteriorcache.gateway.ledger import SpendLedger
    from posteriorcache.gateway.scheduler import DeadlineScheduler

    backend = MockBackend(time_scale=0)
    gate, order = asyncio.Event(), []
    inner = backend.embed

    async def slow_embed(b):
        order.append(b["input"])
        await gate.wait()
        return await inner(b)

    backend.embed = slow_embed
    ledger = SpendLedger(prices={"m": (1.0, 0.0)})
    scheduler = DeadlineScheduler(1)
    arrived = arrivals(scheduler)
    app = create_app(backend, scheduler=scheduler, ledger=ledger)
    batch = {"X-PosteriorCache-Priority": "batch"}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            calls = []
            for text, headers in [
                ("running", {}), ("bulk", batch), (["x", "y"], first_headers), (joiner_input, {}),
            ]:
                post = client.post("/v1/embeddings", json={"model": "m", "input": text}, headers=headers)
                calls.append(asyncio.create_task(post))
                await arrived(len(calls))
            await asyncio.sleep(0.1)  # past any 50 ms deadline
            gate.set()
            return await asyncio.wait_for(asyncio.gather(*calls), 5)

    return run(scenario()), order, ledger, app


def test_interactive_embedding_joiner_lifts_a_queued_batch_call(arrivals):
    replies, order, _, _ = _embedding_race(arrivals, {"X-PosteriorCache-Priority": "batch"}, ["y"])
    assert [r.status_code for r in replies] == [200] * 4
    assert order == [["running"], ["x", "y"], ["bulk"]]
    assert replies[3].headers["x-posteriorcache"] == "coalesced"


def test_embedding_joiner_outlives_a_shed_first_caller_and_pays(arrivals):
    replies, order, ledger, app = _embedding_race(arrivals, {"X-PosteriorCache-Deadline-Ms": "50"}, ["y"])
    assert [r.status_code for r in replies] == [200, 200, 429, 200]
    assert order == [["running"], ["x", "y"], ["bulk"]]
    assert replies[3].headers["x-posteriorcache"] == "miss"
    billed = sum(row.billed_input_tokens for row in ledger.rows.values())
    assert billed == app.state.embeddings.totals.upstream_tokens
    assert app.state.embeddings._inflight == {}

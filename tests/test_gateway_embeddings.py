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


def test_router_embed_fails_over():
    class Down:
        async def embed(self, body):
            raise httpx.ConnectError("down")

    good = MockBackend(time_scale=0)
    router = ReplicaRouter([Down(), good], policy="least_loaded")
    resp = run(router.embed({"model": "m", "input": ["a", "b"]}))
    assert len(resp["data"]) == 2 and good.embed_calls == 1
    assert router.retries == 1

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.snapshot import CacheSnapshotter


def body(text="hi"):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0}


def gateway(path, interval=None):
    backend = MockBackend(time_scale=0)
    cache = ResponseCache()
    app = create_app(backend, cache, snapshot=CacheSnapshotter(cache, path, interval))
    return app, backend


def test_restart_serves_hits_from_the_snapshot(tmp_path):
    path = tmp_path / "cache.jsonl"
    app, backend = gateway(path)
    with TestClient(app) as client:
        for q in ("a", "b", "c"):
            assert client.post("/v1/chat/completions", json=body(q)).headers["x-posteriorcache"] == "miss"
    assert path.exists()  # written on shutdown

    app2, backend2 = gateway(path)
    with TestClient(app2) as client:
        r = client.post("/v1/chat/completions", json=body("b"))
        assert r.headers["x-posteriorcache"] == "hit"
        stats = client.get("/stats").json()
        metrics = client.get("/metrics").text
    assert backend2.calls == 0
    assert stats["snapshot"]["restored"] == 3
    assert "posteriorcache_snapshot_restored_entries 3" in metrics


def test_periodic_snapshot_runs_while_serving(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = ResponseCache()
    snap = CacheSnapshotter(cache, path, interval_s=0.01)

    async def scenario():
        await snap.start()
        cache.put("k", {"choices": []})
        deadline = time.monotonic() + 5  # the write is on a thread: a busy disk may delay it
        while not snap.saves and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert snap.saves >= 1 and path.exists()  # before stop(), which saves too
        await snap.stop()

    asyncio.run(scenario())
    assert snap.last_saved_entries == 1


def test_corrupt_snapshot_is_skipped_not_fatal(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text('{"version": 99}\n')
    app, _ = gateway(path)
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=body()).headers["x-posteriorcache"] == "miss"
        assert client.get("/stats").json()["snapshot"]["failures"] == 1
    assert ResponseCache().load(path) == 1  # overwritten with a good one on shutdown


def test_snapshot_must_wrap_the_app_cache(tmp_path):
    with pytest.raises(ValueError):
        create_app(MockBackend(time_scale=0), ResponseCache(),
                   snapshot=CacheSnapshotter(ResponseCache(), tmp_path / "x"))
    with pytest.raises(ValueError):
        CacheSnapshotter(ResponseCache(), tmp_path / "x", interval_s=0)


def test_cli_flags_wire_the_snapshotter(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, build_parser

    path = tmp_path / "c.jsonl"
    app = build_app(build_parser().parse_args(["--cache-snapshot", str(path), "--snapshot-interval", "0"]))
    with TestClient(app) as client:
        client.post("/v1/chat/completions", json=body())
        snap = client.get("/stats").json()["snapshot"]
    assert snap["interval_s"] is None and snap["path"] == str(path)
    assert path.exists()
    assert "snapshot" not in TestClient(build_app(build_parser().parse_args([]))).get("/stats").json()


def test_restart_restores_embedding_cache_too(tmp_path):
    path = tmp_path / "cache.jsonl"
    emb = {"model": "e", "input": ["doc one", "doc two", "doc three"]}
    app, _ = gateway(path)
    with TestClient(app) as client:
        assert client.post("/v1/embeddings", json=emb).headers["x-posteriorcache"] == "miss"
    assert (tmp_path / "cache.jsonl.embeddings").exists()

    app2, backend2 = gateway(path)
    with TestClient(app2) as client:
        first = client.post("/v1/embeddings", json=emb)
        stats = client.get("/stats").json()
        metrics = client.get("/metrics").text
    assert first.headers["x-posteriorcache"] == "hit" and backend2.embed_calls == 0
    assert stats["snapshot"]["embeddings_restored"] == 3
    assert "posteriorcache_snapshot_restored_embeddings 3" in metrics


def test_corrupt_embedding_snapshot_is_skipped(tmp_path):
    path = tmp_path / "cache.jsonl"
    (tmp_path / "cache.jsonl.embeddings").write_text("not json\n")
    app, _ = gateway(path)
    with TestClient(app) as client:
        r = client.post("/v1/embeddings", json={"model": "e", "input": "x"})
        stats = client.get("/stats").json()
    assert r.status_code == 200 and stats["snapshot"]["failures"] == 1


def test_restart_restores_semantic_cache_and_verifier(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, build_parser

    path = tmp_path / "c.jsonl"
    argv = ["--cache-snapshot", str(path), "--semantic-max-error", "0.05", "--semantic-audit", "0"]
    app = build_app(build_parser().parse_args(argv))
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=body("How do I reset my password?")).status_code == 200
        verifier = app.state.semantic.verifier
        same = {"choices": [{"message": {"role": "assistant", "content": "x"}}]}
        for _ in range(60):  # as if 60 near-duplicates had been checked upstream
            verifier.observe("default", 1.0, same, same)
    assert (tmp_path / "c.jsonl.semantic").exists()

    app2 = build_app(build_parser().parse_args(argv))
    with TestClient(app2) as client:
        stats = client.get("/stats").json()
        metrics = client.get("/metrics").text
        near = client.post("/v1/chat/completions", json=body("how do I reset my password"))
    assert stats["snapshot"]["semantic_restored"] == 1
    assert stats["snapshot"]["semantic_verifier_bins_restored"] == 1
    assert 'posteriorcache_snapshot_restored_semantic{kind="entries"} 1' in metrics
    assert near.headers["x-posteriorcache"] == "semantic"

    relearn = build_app(build_parser().parse_args(argv + ["--semantic-restore-weight", "0"]))
    with TestClient(relearn) as client:
        near = client.post("/v1/chat/completions", json=body("how do I reset my password"))
    assert near.headers["x-posteriorcache"] == "miss"  # entry back, but its bin must be relearned


def test_restart_keeps_stored_conversations(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, build_parser

    argv = ["--cache-snapshot", str(tmp_path / "c.jsonl"), "--snapshot-interval", "0"]
    ask = {"model": "m", "input": "hi", "temperature": 0}
    with TestClient(build_app(build_parser().parse_args(argv))) as client:
        kept, dropped = (client.post("/v1/responses", json=ask).json() for _ in range(2))
        assert client.delete(f"/v1/responses/{dropped['id']}").status_code == 200

    app = build_app(build_parser().parse_args(argv))
    with TestClient(app) as client:
        assert client.get(f"/v1/responses/{kept['id']}").json() == kept
        assert client.get(f"/v1/responses/{dropped['id']}").status_code == 404
        follow = client.post("/v1/responses", json={
            **ask, "input": "and then?", "previous_response_id": kept["id"]})
        stats = client.get("/stats").json()["snapshot"]
        metrics = client.get("/metrics").text
    assert follow.status_code == 200
    conversation = app.state.responses.get(follow.json()["id"]).conversation
    assert [m["role"] for m in conversation] == ["user", "assistant", "user", "assistant"]
    assert stats["responses_restored"] == 1 and stats["last_saved_responses"] == 0
    assert "posteriorcache_snapshot_restored_responses 1" in metrics


def test_unreadable_or_disabled_response_store_does_not_stop_the_gateway(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, build_parser

    (tmp_path / "c.jsonl.responses").write_text("not json\n")
    argv = ["--cache-snapshot", str(tmp_path / "c.jsonl")]
    with TestClient(build_app(build_parser().parse_args(argv))) as client:
        assert client.get("/stats").json()["snapshot"]["failures"] == 1
    off = build_app(build_parser().parse_args(argv + ["--response-store-size", "0"]))
    with TestClient(off) as client:
        assert "responses_restored" not in client.get("/stats").json()["snapshot"]


def test_periodic_save_serves_requests_while_it_writes(tmp_path):
    """Requests finish while a save of a full cache is under way, and what
    they add does not disturb the file being written."""
    path = tmp_path / "cache.jsonl"
    cache = ResponseCache(max_entries=5_000)
    for i in range(5_000):
        cache.put(f"k{i}", {"choices": [{"message": {"content": "word " * 100}}]})
    snap = CacheSnapshotter(cache, path, interval_s=None)
    app = create_app(MockBackend(time_scale=0), cache=cache, snapshot=snap)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            save = asyncio.create_task(snap.save_async())
            served = 0
            while not save.done():
                r = await client.post("/v1/chat/completions", json=body(f"new {served}"))
                assert r.status_code == 200
                served += not save.done()
            assert await save == 5_000
        return served

    assert asyncio.run(scenario()) >= 1
    restored = ResponseCache(max_entries=10_000)
    assert restored.load(path) == 5_000


def test_shutdown_in_the_middle_of_a_periodic_save_still_saves(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = ResponseCache(max_entries=5_000)
    for i in range(5_000):
        cache.put(f"k{i}", {"choices": [{"message": {"content": "word " * 100}}]})
    snap = CacheSnapshotter(cache, path, interval_s=0.001)

    async def scenario():
        await snap.start()
        while not (tmp_path / "cache.jsonl.tmp").exists():
            await asyncio.sleep(0)
        cache.put("last", {"choices": []})
        await snap.stop()

    asyncio.run(scenario())
    assert snap.saves == 1  # the interrupted one does not count
    restored = ResponseCache(max_entries=10_000)
    assert restored.load(path) == 5_000 and restored.get("last") == {"choices": []}
    assert not (tmp_path / "cache.jsonl.tmp").exists()

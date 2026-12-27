import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from settling import settle

from posteriorcache.gateway.__main__ import build_app, parse_args
from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, OpenAICompatibleBackend
from posteriorcache.gateway.cascade import CascadeBackend
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.rerank import (
    RerankCache,
    RerankService,
    echo_document,
    text_tokens,
    used_tokens,
)
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.router import ReplicaRouter
from posteriorcache.gateway.snapshot import CacheSnapshotter
from posteriorcache.gateway.tenants import TenantLimiter

DOCS = ["paris is the capital of france", "berlin has many lakes", "the capital of france is paris"]
ASK = {"model": "r", "query": "capital of france", "documents": DOCS}


def run(coro):
    return asyncio.run(coro)


def ranking(reply):
    return [(r["index"], r["relevance_score"]) for r in reply["results"]]


def direct(body):
    return run(MockBackend(time_scale=0).rerank(body))


class Recorder(MockBackend):
    """Keeps the bodies it was sent; ``reply`` replaces its answer."""

    def __init__(self, reply=None):
        super().__init__(time_scale=0)
        self.seen, self.reply = [], reply

    async def rerank(self, body):
        self.seen.append(body)
        return await super().rerank(body) if self.reply is None else self.reply


# --- the service -----------------------------------------------------------


def test_only_unscored_documents_go_upstream_and_the_ranking_is_unchanged():
    backend = Recorder()
    svc = RerankService(backend.rerank)
    first, out = run(svc.rerank(ASK))
    assert out.label == "miss" and ranking(first) == ranking(direct(ASK))
    changed = {**ASK, "documents": [DOCS[2], "lyon is in france", DOCS[0], DOCS[2]]}
    second, out = run(svc.rerank(changed))
    assert (out.hits, out.upstream, out.duplicates) == (2, 1, 1) and out.label == "partial"
    assert backend.seen[1]["documents"] == ["lyon is in france"]
    assert ranking(second) == ranking(direct(changed))
    assert second["usage"] == direct(changed)["usage"]  # every document counted, cached or not


def test_top_n_is_cut_here_so_any_top_n_shares_the_scores():
    backend = Recorder()
    svc = RerankService(backend.rerank)
    top, _ = run(svc.rerank({**ASK, "top_n": 1}))
    assert ranking(top) == ranking(direct(ASK))[:1]
    assert "top_n" not in backend.seen[0]
    for top_n, n in ((None, 3), (0, 3), (2, 2), (99, 3)):
        reply, out = run(svc.rerank({**ASK, "top_n": top_n}))
        assert out.label == "hit" and len(reply["results"]) == n


@pytest.mark.parametrize(
    "change",
    [{"model": "other"}, {"query": "lakes"}, {"instruction": "find lakes"}, {"max_tokens_per_doc": 2}],
    ids=lambda change: next(iter(change)),
)
def test_whatever_may_change_a_score_is_in_the_key(change):
    svc = RerankService(MockBackend(time_scale=0).rerank)
    run(svc.rerank(ASK))
    assert run(svc.rerank({**ASK, **change}))[1].label == "miss"


def test_fields_that_cannot_change_a_score_are_not_in_the_key():
    svc = RerankService(MockBackend(time_scale=0).rerank)
    run(svc.rerank(ASK))
    assert run(svc.rerank({**ASK, "user": "u", "return_documents": False, "seed": None}))[1].label == "hit"


def test_lists_mode_reuses_only_the_same_list_and_sends_it_whole():
    backend = Recorder()
    svc = RerankService(backend.rerank, mode="lists")
    first, out = run(svc.rerank(ASK))
    assert ranking(first) == ranking(direct(ASK)) and out.upstream == 3
    again, out = run(svc.rerank({**ASK, "top_n": 2}))
    assert out.label == "hit" and out.hits == 3 and ranking(again) == ranking(first)[:2]
    _, out = run(svc.rerank({**ASK, "documents": DOCS[:2]}))
    assert out.label == "miss"
    _, out = run(svc.rerank({**ASK, "documents": DOCS[::-1]}))
    assert out.label == "miss"
    assert [len(b["documents"]) for b in backend.seen] == [3, 2, 3]
    assert svc.stats()["upstream_inputs"] == 8


def test_off_mode_keeps_nothing():
    svc = RerankService(MockBackend(time_scale=0).rerank, mode="off")
    assert [run(svc.rerank(ASK))[1].label for _ in range(2)] == ["miss", "miss"]
    assert len(svc.cache) == 0
    with pytest.raises(ValueError):
        RerankService(MockBackend().rerank, mode="pairs")


def test_concurrent_requests_score_a_shared_document_once():
    backend = Recorder()
    gate = asyncio.Event()

    async def slow(body):
        await gate.wait()
        return await backend.rerank(body)

    async def main():
        svc = RerankService(slow)
        a = asyncio.create_task(svc.rerank({**ASK, "documents": DOCS[:2]}))
        b = asyncio.create_task(svc.rerank({**ASK, "documents": DOCS[1:]}))
        await settle()
        gate.set()
        return await asyncio.wait_for(asyncio.gather(a, b), 2)

    (_, _), (reply, out) = run(main())
    assert (out.coalesced, out.upstream) == (1, 1)
    assert sorted(b["documents"] for b in backend.seen) == [DOCS[:2], DOCS[2:]]
    assert ranking(reply) == ranking(direct({**ASK, "documents": DOCS[1:]}))


def test_tokens_from_each_server_and_estimates():
    assert used_tokens({"usage": {"prompt_tokens": 5, "total_tokens": 7}}) == 7
    assert used_tokens({"meta": {"billed_units": {"search_units": 1}, "tokens": {"input_tokens": 9}}}) == 9
    for silent in ({}, {"usage": None, "meta": None}, {"usage": {"total_tokens": "many"}}, {"usage": 3}):
        assert used_tokens(silent) is None
    assert text_tokens("a" * 400) == text_tokens({"text": "a" * 400}) == 100
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 40_000}}
    assert 0 < text_tokens({"content": [picture]}) == text_tokens(picture) < 6_000  # not its base64


def test_echoed_documents():
    part = {"type": "text", "text": "x"}
    assert echo_document("x") == {"text": "x"}
    assert echo_document({"text": "x", "title": "t"}) == {"text": "x", "title": "t"}
    for doc in ({"content": [part]}, [part], part):
        assert echo_document(doc) == {"multi_modal": [part]}


def test_scores_survive_a_snapshot_exactly(tmp_path):
    svc = RerankService(MockBackend(time_scale=0).rerank)
    first, _ = run(svc.rerank(ASK))
    svc.cache.save(tmp_path / "scores")
    restored = RerankCache()
    assert restored.load(tmp_path / "scores") == 3
    again, out = run(RerankService(MockBackend(time_scale=0).rerank, restored).rerank(ASK))
    assert out.label == "hit" and ranking(again) == ranking(first)


# --- the gateway -----------------------------------------------------------


def test_gateway_serves_rerank_and_reports_it():
    backend = Recorder()
    client = TestClient(create_app(backend))
    r = client.post("/v1/rerank", json=ASK)
    assert r.status_code == 200 and r.headers["x-posteriorcache"] == "miss"
    assert r.json()["results"][0]["document"] == {"text": DOCS[r.json()["results"][0]["index"]]}
    r = client.post("/rerank", json={**ASK, "documents": [*DOCS, "new"], "return_documents": False})
    assert r.headers["x-posteriorcache"] == "partial"
    assert r.headers["x-posteriorcache-inputs-cached"] == "3/4"
    assert all("document" not in result for result in r.json()["results"])
    assert backend.seen[1]["return_documents"] is False
    r = client.post("/v1/rerank", json=ASK, headers={"Cache-Control": "no-store"})
    assert r.headers["x-posteriorcache"] == "bypass" and backend.rerank_documents == 7
    stats = client.get("/stats").json()["rerank"]
    assert stats["mode"] == "documents" and stats["hits"] == 3 and stats["entries"] == 4
    metrics = client.get("/metrics").text
    assert 'posteriorcache_rerank_documents_total{outcome="hits"} 3' in metrics
    assert "posteriorcache_rerank_upstream_calls_total 3" in metrics


def test_v2_leaves_documents_out_unless_asked():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    assert "document" not in client.post("/v2/rerank", json=ASK).json()["results"][0]
    asked = client.post("/v2/rerank", json={**ASK, "return_documents": True})
    assert "document" in asked.json()["results"][0]


@pytest.mark.parametrize(
    "change",
    [
        {"query": ""}, {"query": None}, {"documents": []}, {"documents": None},
        {"documents": ["a", 3]}, {"top_n": -1}, {"top_n": "2"}, {"top_n": True},
    ],
    ids=json.dumps,
)
def test_gateway_refuses_bad_requests(change):
    backend = Recorder()
    r = TestClient(create_app(backend)).post("/v1/rerank", json={**ASK, **change})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_input"
    assert backend.seen == []


@pytest.mark.parametrize(
    "reply",
    [
        {}, {"results": None}, {"results": [{"index": 0}]}, ["nope"],
        {"results": [{"index": 0, "relevance_score": 0.5}]},
        {"results": [{"index": i, "relevance_score": 1} for i in (0, 1, 7)]},
        {"results": [{"index": i, "relevance_score": float("nan")} for i in range(3)]},
    ],
    ids=["empty", "null", "no-score", "list", "too-few", "wrong-index", "nan"],
)
def test_unusable_replies_are_a_502_and_not_cached(reply):
    app = create_app(Recorder(reply))
    r = TestClient(app).post("/v1/rerank", json=ASK)
    assert r.status_code == 502 and "upstream" in r.json()["error"]["message"]
    assert len(app.state.rerank.cache) == 0 and app.state.rerank._inflight == {}


def test_backend_without_rerank_is_a_404():
    class ChatOnly:
        async def complete(self, body):
            return {}

    assert TestClient(create_app(ChatOnly())).post("/v1/rerank", json=ASK).status_code == 404


def test_repeats_are_free_and_new_documents_are_billed():
    ledger = SpendLedger(prices={"r": (1.0, 0.0)})
    limits = TenantLimiter(tokens_per_minute=1)
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=limits, ledger=ledger))
    used = client.post("/v1/rerank", json=ASK).json()["usage"]["total_tokens"]
    assert client.post("/v1/rerank", json=ASK).status_code == 200
    assert client.post("/v1/rerank", json={**ASK, "documents": ["new"]}).status_code == 429
    assert sum(row.billed_input_tokens for row in ledger.rows.values()) == used


def test_tenant_scope_keeps_scores_apart():
    backend = Recorder()
    client = TestClient(create_app(backend, cache_scope="tenant", tenants=TenantLimiter()))
    for tenant in ("a", "b", "a"):
        client.post("/v1/rerank", json=ASK, headers={"X-PosteriorCache-Tenant": tenant})
    assert len(backend.seen) == 2


def test_scores_survive_a_gateway_restart(tmp_path):
    path = tmp_path / "cache.jsonl"

    def gateway(backend):
        cache = ResponseCache()
        return create_app(backend, cache, snapshot=CacheSnapshotter(cache, path, None))

    with TestClient(gateway(Recorder())) as client:
        client.post("/v1/rerank", json=ASK)
    after = Recorder()
    with TestClient(gateway(after)) as client:
        assert client.post("/v1/rerank", json=ASK).headers["x-posteriorcache"] == "hit"
        assert client.get("/stats").json()["snapshot"]["rerank_restored"] == 3
        assert "posteriorcache_snapshot_restored_rerank 3" in client.get("/metrics").text
    assert after.seen == []

    (tmp_path / "cache.jsonl.rerank").write_text("not json\n")
    with TestClient(gateway(after)) as client:
        assert client.post("/v1/rerank", json=ASK).headers["x-posteriorcache"] == "miss"


def test_openai_backend_posts_beside_the_chat_endpoint_and_errors_come_through():
    def server(request):
        body = json.loads(request.content)
        assert str(request.url) == "http://up/v1/rerank"
        if body["model"] != "r":
            return httpx.Response(404, json={"error": {"message": "no such model"}})
        return httpx.Response(200, json=direct_reply)

    direct_reply = direct(ASK)
    backend = OpenAICompatibleBackend("http://up/v1")
    backend.client = httpx.AsyncClient(transport=httpx.MockTransport(server), base_url="http://up/v1/")
    client = TestClient(create_app(backend))
    assert ranking(client.post("/v1/rerank", json=ASK).json()) == ranking(direct_reply)
    r = client.post("/v1/rerank", json={**ASK, "model": "x"})
    assert r.status_code == 404 and r.json()["error"]["message"] == "no such model"


def test_router_fails_over_and_cascade_picks_a_tier():
    class Down(MockBackend):
        async def rerank(self, body):
            raise httpx.ConnectError("down")

    good = Recorder()
    router = ReplicaRouter([Down(), good], policy="least_loaded")
    assert ranking(run(router.rerank(ASK))) == ranking(direct(ASK)) and router.retries == 1

    small, large = Recorder(), Recorder()
    cascade = CascadeBackend(small, large, small_model="s", large_model="l", alias="auto")
    for model in ("s", "auto", "r"):
        run(cascade.rerank({**ASK, "model": model}))
    assert [b["model"] for b in small.seen] == ["s"]
    assert [b["model"] for b in large.seen] == ["l", "r"]


def test_cli_picks_mode_and_size():
    app = build_app(parse_args(["--rerank-cache", "lists", "--rerank-cache-size", "7"]))
    assert app.state.rerank.mode == "lists" and app.state.rerank.cache.capacity == 7

"""``/v1/score``: pairs of texts scored through the cache ``/v1/rerank`` uses."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from settling import settle

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, OpenAICompatibleBackend
from posteriorcache.gateway.cascade import CascadeBackend
from posteriorcache.gateway.errors import BadRequest
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.rerank import RerankService
from posteriorcache.gateway.router import ReplicaRouter

DOCS = ["paris is the capital of france", "berlin has many lakes", "the capital of france is paris"]
ASK = {"model": "r", "queries": "capital of france", "documents": DOCS}
RANK = {"model": "r", "query": "capital of france", "documents": DOCS}
PAIRS = {"model": "r", "queries": ["capital of france", "lakes", "paris"], "documents": DOCS}


def run(coro):
    return asyncio.run(coro)


def scores(reply):
    assert [row["index"] for row in reply["data"]] == list(range(len(reply["data"])))
    return [row["score"] for row in reply["data"]]


def direct(body):
    return run(MockBackend(time_scale=0).score(body))


class Recorder(MockBackend):
    """Keeps the bodies it was sent; ``reply`` replaces its answer."""

    def __init__(self, reply=None):
        super().__init__(time_scale=0)
        self.seen, self.reply = [], reply

    async def score(self, body):
        self.seen.append(body)
        return await super().score(body) if self.reply is None else self.reply


def service(backend, mode="documents"):
    return RerankService(backend.rerank, mode=mode, score=backend.score)


# --- the service -----------------------------------------------------------


@pytest.mark.parametrize("mode", ["documents", "lists", "off"])
@pytest.mark.parametrize("body", [ASK, PAIRS], ids=["one-query", "pairs"])
def test_scores_match_the_servers_in_every_mode(body, mode):
    svc = service(Recorder(), mode)
    for label in ("miss", "miss" if mode == "off" else "hit"):
        reply, out = run(svc.score(body))
        assert out.label == label and out.inputs == 3
        assert scores(reply) == scores(direct(body)) and reply["usage"] == direct(body)["usage"]


def test_only_unscored_pairs_go_upstream():
    backend = Recorder()
    svc = service(backend)
    run(svc.score(PAIRS))
    changed = {
        **PAIRS, "queries": [*PAIRS["queries"], "lakes", "lakes"], "documents": [*DOCS, DOCS[0], DOCS[1]]
    }
    reply, out = run(svc.score(changed))
    assert (out.hits, out.upstream, out.duplicates) == (3, 1, 1)
    assert backend.seen[1] == {"model": "r", "queries": "lakes", "documents": [DOCS[0]]}
    assert scores(reply) == scores(direct(changed))


def test_pairs_with_different_queries_stay_pairs():
    backend = Recorder()
    run(service(backend).score(PAIRS))
    assert backend.seen == [PAIRS]


def test_pairs_with_one_query_are_sent_as_one_query_unless_the_model_reads_lists():
    same = {**PAIRS, "queries": ["lakes"] * 3}
    backend = Recorder()
    run(service(backend).score(same))
    assert backend.seen[0]["queries"] == "lakes"
    listwise = Recorder()
    svc = service(listwise, "lists")
    run(svc.score(same))
    assert listwise.seen[0]["queries"] == ["lakes"] * 3
    # scored apart, so of no use to a request that has them read together
    assert run(svc.score({**same, "queries": "lakes"}))[1].label == "miss"


@pytest.mark.parametrize("mode", ["documents", "lists"])
def test_score_and_rerank_share_the_cache(mode):
    svc = service(Recorder(), mode)
    ranked, _ = run(svc.rerank(RANK))
    reply, out = run(svc.score(ASK))
    assert out.label == "hit"
    assert {r["index"]: r["relevance_score"] for r in ranked["results"]} == dict(enumerate(scores(reply)))
    other = service(Recorder(), mode)
    run(other.score(ASK))
    assert run(other.rerank({**RANK, "top_n": 1}))[1].label == "hit"


def test_score_waits_for_a_pair_that_a_rerank_is_having_scored():
    backend, gate = Recorder(), asyncio.Event()

    async def slow(body):
        await gate.wait()
        return await backend.rerank(body)

    async def main():
        svc = RerankService(slow, score=backend.score)
        first = asyncio.create_task(svc.rerank({**RANK, "documents": DOCS[:2]}))
        await settle()
        second = asyncio.create_task(svc.score(ASK))
        await settle()
        gate.set()
        await first
        return await asyncio.wait_for(second, 2)

    reply, out = run(main())
    assert (out.coalesced, out.upstream) == (2, 1)
    assert backend.seen[0]["documents"] == DOCS[2:] and scores(reply) == scores(direct(ASK))


@pytest.mark.parametrize("names", [("queries", "items"), ("data_1", "data_2"), ("text_1", "text_2")])
def test_every_name_for_the_two_sides_shares_scores_and_reaches_the_server(names):
    backend = Recorder()
    svc = service(backend)
    body = {"model": "r", names[0]: ASK["queries"], names[1]: DOCS}
    reply, _ = run(svc.score(body))
    assert backend.seen == [body] and scores(reply) == scores(direct(ASK))
    assert run(svc.score(ASK))[1].label == "hit"


def test_options_are_in_the_key():
    svc = service(Recorder())
    run(svc.score(ASK))
    for change in ({"model": "other"}, {"use_activation": False}, {"instruction": "find lakes"}):
        assert run(svc.score({**ASK, **change}))[1].label == "miss"
    assert run(svc.score({**ASK, "user": "u"}))[1].label == "hit"


def test_a_service_without_a_score_function_says_so():
    with pytest.raises(ValueError, match="no score function"):
        run(RerankService(MockBackend().rerank).score(ASK))


BAD = [
    {"queries": None}, {"queries": []}, {"documents": []}, {"documents": None}, {"documents": ["a", 3]},
    {"queries": ["a", "b"]}, {"queries": [["a"]]}, {"text_1": "x"}, {"items": ["x"]},
    {"label_token_ids": [1, 2]},
]


@pytest.mark.parametrize("change", BAD, ids=json.dumps)
def test_bad_requests_go_nowhere(change):
    backend = Recorder()
    with pytest.raises(BadRequest):
        run(service(backend).score({**ASK, **change}))
    assert backend.seen == []


# --- the gateway -----------------------------------------------------------


def test_gateway_serves_scores_from_what_rerank_cached():
    backend = Recorder()
    client = TestClient(create_app(backend))
    client.post("/v1/rerank", json=RANK)
    r = client.post("/v1/score", json=ASK)
    assert r.status_code == 200 and r.headers["x-posteriorcache"] == "hit"
    assert r.json()["object"] == "list" and scores(r.json()) == scores(direct(ASK))
    r = client.post("/score", json={**ASK, "documents": [*DOCS, "new"]})
    assert r.headers["x-posteriorcache"] == "partial"
    assert r.headers["x-posteriorcache-inputs-cached"] == "3/4"
    r = client.post("/score", json=ASK, headers={"Cache-Control": "no-store"})
    assert r.headers["x-posteriorcache"] == "bypass" and len(backend.seen) == 2
    stats = client.get("/stats").json()["rerank"]
    assert (stats["requests"], stats["score_requests"]) == (4, 3)
    metrics = client.get("/metrics").text
    assert 'posteriorcache_rerank_requests_total{api="rerank"} 1' in metrics
    assert 'posteriorcache_rerank_requests_total{api="score"} 3' in metrics


@pytest.mark.parametrize("change", BAD, ids=json.dumps)
def test_gateway_refuses_bad_requests(change):
    r = TestClient(create_app(Recorder())).post("/v1/score", json={**ASK, **change})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_input"


@pytest.mark.parametrize(
    "reply",
    [
        {}, {"data": [{"index": 0}]}, {"data": [{"index": 0, "score": 1}]},
        {"data": [{"index": i, "score": float("nan")} for i in range(3)]},
        {"results": [{"index": i, "relevance_score": 1} for i in range(3)]},
    ],
    ids=["empty", "no-score", "too-few", "nan", "a-ranking"],
)
def test_unusable_replies_are_a_502_and_not_cached(reply):
    app = create_app(Recorder(reply))
    assert TestClient(app).post("/v1/score", json=ASK).status_code == 502
    assert len(app.state.rerank.cache) == 0


def test_backend_without_scores_is_a_404():
    class RerankOnly:
        async def complete(self, body):
            return {}

        async def rerank(self, body):
            return {}

    r = TestClient(create_app(RerankOnly())).post("/v1/score", json=ASK)
    assert r.status_code == 404 and "scoring" in r.json()["error"]["message"]


def test_a_pair_is_billed_once_across_both_apis():
    ledger = SpendLedger(prices={"r": (1.0, 0.0)})
    client = TestClient(create_app(MockBackend(time_scale=0), ledger=ledger))
    used = client.post("/v1/score", json=ASK).json()["usage"]["total_tokens"]
    client.post("/v1/rerank", json=RANK)
    client.post("/v1/score", json=ASK)
    assert sum(row.billed_input_tokens for row in ledger.rows.values()) == used


def test_openai_backend_posts_beside_the_chat_endpoint_and_errors_come_through():
    def server(request):
        assert str(request.url) == "http://up/v1/score"
        if json.loads(request.content)["model"] != "r":
            return httpx.Response(404, json={"error": {"message": "no such model"}})
        return httpx.Response(200, json=answer)

    answer = direct(ASK)
    backend = OpenAICompatibleBackend("http://up/v1")
    backend.client = httpx.AsyncClient(transport=httpx.MockTransport(server), base_url="http://up/v1/")
    client = TestClient(create_app(backend))
    assert scores(client.post("/v1/score", json=ASK).json()) == scores(answer)
    r = client.post("/v1/score", json={**ASK, "model": "x"})
    assert r.status_code == 404 and r.json()["error"]["message"] == "no such model"


def test_router_fails_over_and_cascade_picks_a_tier():
    class Down(MockBackend):
        async def score(self, body):
            raise httpx.ConnectError("down")

    router = ReplicaRouter([Down(), Recorder()], policy="least_loaded")
    assert scores(run(router.score(ASK))) == scores(direct(ASK)) and router.retries == 1
    small, large = Recorder(), Recorder()
    cascade = CascadeBackend(small, large, small_model="s", large_model="l", alias="auto")
    for model in ("s", "auto", "r"):
        run(cascade.score({**ASK, "model": model}))
    assert [b["model"] for b in small.seen] == ["s"]
    assert [b["model"] for b in large.seen] == ["l", "r"]

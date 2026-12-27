"""Anthropic Message Batches on the gateway's batch store."""

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.batches import BatchError, BatchStore
from posteriorcache.gateway.message_batches import message_batch
from posteriorcache.gateway.tenants import TenantLimiter

URL = "/v1/messages/batches"


def item(cid, text="hello", **params):
    params = {"model": "m", "max_tokens": 32, "temperature": 0,
              "messages": [{"role": "user", "content": text}], **params}
    return {"custom_id": cid, "params": params}


def wait(client, batch_id, headers=None):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        batch = client.get(f"{URL}/{batch_id}", headers=headers).json()
        if batch["processing_status"] == "ended":
            return batch
        time.sleep(0.005)
    raise AssertionError(f"batch did not end: {batch}")


def results(client, batch, headers=None):
    text = client.get(batch["results_url"], headers=headers).text
    return {r["custom_id"]: r["result"] for r in map(json.loads, text.splitlines())}


def test_requests_run_through_the_cache_and_every_one_has_a_result():
    backend = MockBackend(time_scale=0)
    app = create_app(backend, batch_concurrency=1)
    requests = [
        item("a"), item("same"), item("b", "world"),
        item("streamed", stream=True), item("empty", max_tokens=0), item("bad", messages="no"),
    ]
    with TestClient(app) as client:
        made = client.post(URL, json={"requests": requests})
        assert made.status_code == 200, made.text
        assert made.json()["type"] == "message_batch" and made.json()["id"].startswith("msgbatch_")
        assert made.json()["request_counts"]["processing"] == 6
        assert made.json()["results_url"] is None
        batch = wait(client, made.json()["id"])
        found = results(client, batch)
    assert batch["request_counts"] == {
        "processing": 0, "succeeded": 3, "errored": 3, "canceled": 0, "expired": 0
    }
    assert batch["ended_at"].endswith("Z") and batch["cancel_initiated_at"] is None
    assert list(found) == ["a", "same", "b", "streamed", "empty", "bad"]
    assert found["a"]["message"]["type"] == "message"
    assert found["same"]["message"]["content"] == found["a"]["message"]["content"]
    assert backend.calls == 2  # the repeated question came from the cache
    for name in ("streamed", "empty", "bad"):
        assert found[name]["type"] == "errored", name
        assert found[name]["error"]["type"] == "error"
        assert found[name]["error"]["error"]["type"] == "invalid_request_error"
    assert app.state.metrics.by_priority["batch"] >= 3


@pytest.mark.parametrize(
    "body, says",
    [
        ({}, "requests"),
        ({"requests": []}, "requests"),
        ({"requests": ["x"]}, "requests.0"),
        ({"requests": [item("a"), item("a")]}, "requests.1.custom_id"),
        ({"requests": [item("has space")]}, "requests.0.custom_id"),
        ({"requests": [item("x" * 65)]}, "requests.0.custom_id"),
        ({"requests": [item("a\n")]}, "requests.0.custom_id"),
        ({"requests": [{"custom_id": "a"}]}, "requests.0.params"),
        (["not", "an", "object"], "JSON object"),
    ],
    ids=["none", "empty", "string", "twice", "space", "long", "newline", "no-params", "list"],
)
def test_a_batch_that_cannot_be_read_is_refused_in_anthropics_shape(body, says):
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.post(URL, json=body)
    assert r.status_code == 400
    assert r.json()["type"] == "error" and r.json()["error"]["type"] == "invalid_request_error"
    assert says in r.json()["error"]["message"]
    assert client.get(URL).json()["data"] == []


def test_batches_belong_to_their_api_key_and_to_their_api():
    tenants = TenantLimiter(api_keys={"k1": "alice", "k2": "bob"})
    app = create_app(MockBackend(time_scale=0), tenants=tenants)
    alice, bob = {"x-api-key": "k1"}, {"x-api-key": "k2"}
    with TestClient(app) as client:
        made = client.post(URL, json={"requests": [item("a")]}, headers=alice).json()
        batch = wait(client, made["id"], alice)
        assert results(client, batch, alice)["a"]["type"] == "succeeded"
        assert set(tenants.usage) == {"alice"}
        for path in (f"{URL}/{made['id']}", batch["results_url"]):
            refused = client.get(path, headers=bob)
            assert refused.status_code == 404
            assert refused.json()["error"]["type"] == "not_found_error"
        assert client.get(URL, headers=bob).json()["data"] == []
        unknown = client.get(URL, headers={"x-api-key": "nope"})
        assert unknown.status_code == 401
        assert unknown.json()["error"]["type"] == "authentication_error"
        # The Batch API neither lists it nor hands out its files.
        bearer = {"Authorization": "Bearer k1"}
        assert client.get("/v1/batches", headers=bearer).json()["data"] == []
        assert client.get(f"/v1/batches/{made['id']}", headers=bearer).status_code == 404
        for file_id in app.state.batches.files:
            assert client.get(f"/v1/files/{file_id}/content", headers=bearer).status_code == 404


def store_with(send, **kwargs):
    return BatchStore(send, concurrency=1, **kwargs)


def kinds(store, batch_id):
    lines = store.message_results(batch_id, None).content.decode().splitlines()
    return [json.loads(x)["result"]["type"] for x in lines]


def test_canceled_requests_are_in_the_results():
    async def scenario():
        started, gate = asyncio.Event(), asyncio.Event()

        async def send(url, body, headers):
            started.set()
            await gate.wait()
            return 200, {"type": "message"}, {}

        store = store_with(send)
        made = store.create_message_batch({"requests": [item(str(i)) for i in range(4)]}, None, {})
        await started.wait()
        with pytest.raises(BatchError, match="cancel it first"):
            store.delete_message_batch(made["id"], None)
        with pytest.raises(BatchError, match="no results"):
            store.message_results(made["id"], None)
        canceling = message_batch(store.cancel(made["id"], None, messages=True), "http://gw/")
        gate.set()
        await store.tasks[made["id"]]
        return store, made["id"], canceling

    store, batch_id, canceling = asyncio.run(scenario())
    assert canceling["processing_status"] == "canceling" and canceling["cancel_initiated_at"]
    assert canceling["request_counts"]["processing"] == 4
    ended = message_batch(store.get_batch(batch_id, None, messages=True), "http://gw/")
    assert ended["request_counts"] == {
        "processing": 0, "succeeded": 1, "errored": 0, "canceled": 3, "expired": 0
    }
    assert ended["results_url"] == f"http://gw{URL}/{batch_id}/results"
    assert kinds(store, batch_id) == ["succeeded", "canceled", "canceled", "canceled"]


def test_a_batch_survives_a_restart_and_expires(tmp_path):
    now = [1000.0]
    sent = []

    async def scenario():
        started = asyncio.Event()

        async def first(url, body, headers):
            if sent:
                started.set()
                await asyncio.Event().wait()
            sent.append(body["messages"][0]["content"])
            return 200, {"type": "message"}, {}

        async def second(url, body, headers):
            assert url == "/v1/messages"
            sent.append(body["messages"][0]["content"])
            now[0] += 25 * 3600
            return 200, {"type": "message"}, {}

        store = store_with(first, state_dir=tmp_path, clock=lambda: now[0])
        requests = [item(str(i), f"q{i}") for i in range(4)]
        made = store.create_message_batch({"requests": requests}, None, {})
        await started.wait()
        await store.aclose()
        store = store_with(second, state_dir=tmp_path, clock=lambda: now[0])
        assert await store.resume() == [made["id"]]
        await store.tasks[made["id"]]
        return made["id"]

    batch_id = asyncio.run(scenario())
    assert sent == ["q0", "q1"]
    store = store_with(None, state_dir=tmp_path, clock=lambda: now[0])  # and once more after it ended
    assert kinds(store, batch_id) == ["succeeded", "succeeded", "expired", "expired"]
    store.delete_message_batch(batch_id, None)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_the_official_sdk_runs_lists_and_deletes_batches():
    anthropic = pytest.importorskip("anthropic")
    app = create_app(MockBackend(time_scale=0))
    with TestClient(app) as http:
        sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver", http_client=http)
        made = [sdk.messages.batches.create(requests=[item("a", f"q{i}")]).id for i in range(5)]
        for batch_id in made:
            wait(http, batch_id)
        [line] = sdk.messages.batches.results(made[0])
        assert line.custom_id == "a" and line.result.type == "succeeded"
        assert line.result.message.content[0].text
        assert sdk.messages.batches.retrieve(made[0]).request_counts.succeeded == 1
        assert [b.id for b in sdk.messages.batches.list(limit=2)] == made[::-1]
        newer = sdk.messages.batches.list(limit=2, before_id=made[0])
        assert [b.id for b in newer.data] == [made[2], made[1]] and newer.has_more
        assert sdk.messages.batches.cancel(made[0]).processing_status == "ended"
        gone = sdk.messages.batches.delete(made[0])
        assert gone.id == made[0] and gone.type == "message_batch_deleted"
        with pytest.raises(anthropic.NotFoundError):
            sdk.messages.batches.retrieve(made[0])
        with pytest.raises(anthropic.BadRequestError):
            sdk.messages.batches.list(limit=0)


def test_the_routes_go_away_with_the_batch_api():
    transport = httpx.ASGITransport(app=create_app(MockBackend(time_scale=0), batch_api=False))

    async def status():
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            return (await client.get(URL)).status_code

    assert asyncio.run(status()) == 404

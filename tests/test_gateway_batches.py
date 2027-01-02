import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.batches import BatchStore, parse_batch_file
from softmaxx.gateway.scheduler import DeadlineScheduler
from softmaxx.gateway.tenants import TenantLimiter

URL = "/v1/chat/completions"


def line(cid, text, url=URL, **extra):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0}
    return json.dumps({"custom_id": cid, "method": "POST", "url": url, "body": body, **extra})


def jsonl(*lines):
    return ("\n".join(lines) + "\n").encode()


async def run_batch(app, content, headers=None, spec=None):
    """Upload, start, wait for the batch; return (batch, output, errors)."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw", headers=headers) as c:
        up = await c.post("/v1/files", files={"file": ("in.jsonl", content)}, data={"purpose": "batch"})
        assert up.status_code == 200, up.text
        assert up.json()["object"] == "file" and up.json()["bytes"] == len(content)
        spec = {"input_file_id": up.json()["id"], "endpoint": URL, "completion_window": "24h", **(spec or {})}
        batch = (await c.post("/v1/batches", json=spec)).json()
        for _ in range(500):
            if batch["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.01)
            batch = (await c.get(f"/v1/batches/{batch['id']}")).json()

        async def read(file_id):
            if file_id is None:
                return []
            text = (await c.get(f"/v1/files/{file_id}/content")).text
            return [json.loads(x) for x in text.splitlines()]

        return batch, await read(batch["output_file_id"]), await read(batch["error_file_id"])


def test_batch_runs_every_line_through_the_cache():
    backend = MockBackend(time_scale=0)
    app = create_app(backend)
    content = jsonl(line("a", "hello"), line("b", "world"), line("c", "hello"))
    batch, out, errors = asyncio.run(run_batch(app, content, spec={"metadata": {"job": "x"}}))
    assert batch["status"] == "completed" and batch["metadata"] == {"job": "x"}
    assert batch["request_counts"] == {"total": 3, "completed": 3, "failed": 0}
    assert [r["custom_id"] for r in out] == ["a", "b", "c"]
    assert all(r["response"]["status_code"] == 200 and r["error"] is None for r in out)
    assert out[0]["response"]["body"]["choices"] == out[2]["response"]["body"]["choices"]
    assert errors == [] and backend.calls == 2  # the repeated prompt was a cache hit
    assert app.state.metrics.by_priority["batch"] == 3


def test_invalid_file_fails_the_batch_with_line_errors():
    bad = jsonl(line("a", "x"), "{not json", line("a", "y"), line("b", "z", url="/v1/embeddings"))
    batch, out, _ = asyncio.run(run_batch(create_app(MockBackend(time_scale=0)), bad))
    assert batch["status"] == "failed" and out == []
    codes = [(e["code"], e["line"]) for e in batch["errors"]["data"]]
    assert codes == [("invalid_json_line", 2), ("duplicate_custom_id", 3), ("mismatched_url", 4)]


def test_parse_rejects_empty_file():
    _, errors = parse_batch_file(b"\n\n", URL)
    assert errors[0]["code"] == "empty_file"


def test_non_2xx_lines_go_to_the_error_file():
    app = create_app(MockBackend(time_scale=0))
    content = jsonl(line("ok", "fine"), line("bad", "x", body="oops"))
    # body must be an object: the file itself is rejected
    batch, _, _ = asyncio.run(run_batch(app, content))
    assert batch["status"] == "failed"

    class Flaky(MockBackend):
        async def complete(self, body):
            if "boom" in body["messages"][0]["content"]:
                raise httpx.ConnectError("upstream down")
            return await super().complete(body)

    app = create_app(Flaky(time_scale=0))
    batch, out, errors = asyncio.run(run_batch(app, jsonl(line("ok", "fine"), line("bad", "boom"))))
    assert batch["status"] == "completed"
    assert batch["request_counts"] == {"total": 2, "completed": 1, "failed": 1}
    assert [r["custom_id"] for r in out] == ["ok"]
    assert errors[0]["custom_id"] == "bad" and errors[0]["response"]["status_code"] == 502


def test_shed_batch_lines_are_retried_until_served():
    sched = DeadlineScheduler(max_concurrency=2, batch_reserve=1, max_batch_queue=1)
    backend = MockBackend(time_scale=0.001)
    app = create_app(backend, scheduler=sched, batch_concurrency=8)
    app.state.batches.max_retry_after = 0.01  # don't sleep the full Retry-After: 1
    content = jsonl(*(line(str(i), f"prompt {i}") for i in range(12)))
    batch, _, _ = asyncio.run(run_batch(app, content))
    assert batch["request_counts"]["completed"] == 12
    assert app.state.batches.retries > 0  # max_batch_queue=1 shed some lines with 429
    assert backend.calls == 12


def test_cancel_stops_pending_lines():
    async def scenario():
        started = asyncio.Event()

        async def slow_send(url, body, headers):
            started.set()
            await asyncio.sleep(0.05)
            return 200, {"ok": True}, {}

        store = BatchStore(slow_send, concurrency=1)
        f = store.add_file(jsonl(*(line(str(i), "x") for i in range(20))), "batch", "in", None)
        b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, None, {})
        await started.wait()
        assert store.cancel(b["id"], None)["status"] == "cancelling"
        await store.tasks[b["id"]]
        return store.get_batch(b["id"], None)

    batch = asyncio.run(scenario())
    assert batch["status"] == "cancelled"
    assert batch["request_counts"]["completed"] < 20


def test_files_and_batches_are_private_to_their_tenant():
    tenants = TenantLimiter(api_keys={"k1": "alice", "k2": "bob"})
    app = create_app(MockBackend(time_scale=0), tenants=tenants)
    alice = {"Authorization": "Bearer k1"}
    batch, out, _ = asyncio.run(run_batch(app, jsonl(line("a", "hi")), headers=alice))
    assert batch["status"] == "completed" and len(out) == 1
    client = TestClient(app)
    bob = {"Authorization": "Bearer k2"}
    assert client.get(f"/v1/batches/{batch['id']}", headers=bob).status_code == 404
    assert client.get(f"/v1/files/{batch['output_file_id']}", headers=bob).status_code == 404
    assert client.get("/v1/batches", headers=alice).json()["data"][0]["id"] == batch["id"]
    assert client.get("/v1/batches", headers=bob).json()["data"] == []
    assert client.get("/v1/batches", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_bad_specs_are_400_or_404():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.post("/v1/files", files={"file": ("x", b"{}")}, data={"purpose": "fine-tune"})
    assert r.status_code == 400
    fid = client.post("/v1/files", files={"file": ("x", jsonl(line("a", "b")))}, data={"purpose": "batch"}).json()["id"]
    assert client.post("/v1/batches", json={"input_file_id": fid, "endpoint": "/v1/models"}).status_code == 400
    assert client.post("/v1/batches", json={"input_file_id": fid, "endpoint": URL, "completion_window": "1h"}).status_code == 400
    missing = client.post("/v1/batches", json={"input_file_id": "file-x", "endpoint": URL})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "file_not_found"
    assert client.delete(f"/v1/files/{fid}").json()["deleted"] is True
    assert client.get(f"/v1/files/{fid}").status_code == 404


def test_batch_api_can_be_turned_off():
    client = TestClient(create_app(MockBackend(time_scale=0), batch_api=False))
    assert client.get("/v1/batches").status_code == 404
    assert "batches" not in client.get("/stats").json()


@pytest.mark.parametrize("concurrency", [0])
def test_store_rejects_bad_concurrency(concurrency):
    with pytest.raises(ValueError):
        BatchStore(lambda *a: None, concurrency=concurrency)


def test_cli_batch_concurrency_flag():
    from softmaxx.gateway.__main__ import build_app, parse_args

    assert build_app(parse_args(["--batch-concurrency", "4"])).state.batches.concurrency == 4
    assert build_app(parse_args(["--batch-concurrency", "0"])).state.batches is None


@pytest.mark.parametrize(
    "url, item, again",
    [
        ("/v1/embeddings", {"input": ["a", "b"]}, {"input": ["b", "a", "c"]}),
        ("/v1/score", {"queries": "a", "documents": ["a", "b"]}, {"queries": "a", "documents": ["b", "a", "c"]}),
        ("/v1/rerank", {"query": "a", "documents": ["a", "b"]}, {"query": "a", "documents": ["b", "a", "c"]}),
    ],
    ids=["embeddings", "score", "rerank"],
)
def test_batches_of_embeddings_and_scores_share_the_per_item_caches(url, item, again):
    def item_line(cid, body):
        body = {"model": "m", **body}
        return json.dumps({"custom_id": cid, "method": "POST", "url": url, "body": body})

    app = create_app(MockBackend(time_scale=0), batch_concurrency=1)
    content = jsonl(item_line("a", item), item_line("b", again), item_line("c", {}))
    batch, out, errors = asyncio.run(run_batch(app, content, spec={"endpoint": url}))
    assert batch["request_counts"] == {"total": 3, "completed": 2, "failed": 1}
    first, second = (r["response"]["body"] for r in out)
    rows = "results" if url == "/v1/rerank" else "data"
    assert len(first[rows]) == 2 and len(second[rows]) == 3
    assert errors[0]["custom_id"] == "c" and errors[0]["response"]["status_code"] == 400
    service = app.state.embeddings if url == "/v1/embeddings" else app.state.rerank
    assert service.stats()["hits"] == 2 and service.stats()["upstream_inputs"] == 3


def test_a_line_that_asks_for_a_stream_is_refused_on_its_own():
    streamed = json.loads(line("s", "hello"))
    streamed["body"]["stream"] = True
    backend = MockBackend(time_scale=0)
    batch, out, errors = asyncio.run(
        run_batch(create_app(backend), jsonl(json.dumps(streamed), line("a", "hello")))
    )
    assert [r["custom_id"] for r in out] == ["a"] and backend.calls == 1
    assert errors[0]["response"]["status_code"] == 400
    assert errors[0]["response"]["body"]["error"]["param"] == "stream"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_unescaped_line_separators_do_not_split_a_line(newline):
    # JavaScript's JSON.stringify leaves U+2028 and U+0085 as they are.
    prompt = "one\u2028two\u0085three"
    raw = json.dumps(json.loads(line("a", prompt)), ensure_ascii=False)
    requests, errors = parse_batch_file(newline.join([raw, line("b", "x"), ""]).encode(), URL)
    assert errors == [] and len(requests) == 2
    assert requests[0]["body"]["messages"][0]["content"] == prompt


def test_lines_are_billed_to_the_tenant_named_in_the_header():
    tenants = TenantLimiter()
    app = create_app(MockBackend(time_scale=0), tenants=tenants)
    asyncio.run(run_batch(app, jsonl(line("a", "hi")), headers={"X-Softmaxx-Tenant": "alice"}))
    assert set(tenants.usage) == {"alice"}


def test_openai_sdk_pages_through_batches_to_the_end():
    openai = pytest.importorskip("openai")
    app = create_app(MockBackend(time_scale=0))
    with TestClient(app) as http:
        sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1", http_client=http)
        f = sdk.files.create(file=("in.jsonl", jsonl(line("a", "hi"))), purpose="batch")
        made = [
            sdk.batches.create(input_file_id=f.id, endpoint=URL, completion_window="24h").id
            for _ in range(5)
        ]
        seen = []
        for batch in sdk.batches.list(limit=2):
            seen.append(batch.id)
            assert len(seen) <= 5, "the same page came back"
        assert seen == made[::-1]
        assert http.get("/v1/batches", params={"after": "batch_x"}).status_code == 404


def test_a_running_batch_expires_after_its_window():
    now = [1000.0]

    async def send(url, body, headers):
        now[0] += 10 * 3600  # each line takes ten hours
        return 200, {"ok": True}, {}

    async def scenario():
        store = BatchStore(send, concurrency=1, clock=lambda: now[0])
        f = store.add_file(jsonl(*(line(str(i), "x") for i in range(5))), "batch", "in", None)
        b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, None, {})
        await store.tasks[b["id"]]
        return store.public(store.get_batch(b["id"], None))

    batch = asyncio.run(scenario())
    assert batch["status"] == "expired" and batch["expired_at"]
    assert batch["request_counts"] == {"total": 5, "completed": 3, "failed": 0}


def test_responses_lines_leave_the_conversation_store_to_live_clients():
    url = "/v1/responses"

    def response_line(cid, **body):
        body = {"model": "m", "input": "hello", "temperature": 0, **body}
        return json.dumps({"custom_id": cid, "method": "POST", "url": url, "body": body})

    backend = MockBackend(time_scale=0)
    app = create_app(backend, batch_concurrency=1)
    client = TestClient(app)
    live = client.post(url, json={"model": "m", "input": "I am live"}).json()
    content = jsonl(
        response_line("a"),
        response_line("kept", store=True),
        response_line("next", input="and then?", previous_response_id=live["id"]),
        response_line("lost", previous_response_id="resp_missing"),
    )
    batch, out, errors = asyncio.run(run_batch(app, content, spec={"endpoint": url}))
    assert batch["request_counts"] == {"total": 4, "completed": 3, "failed": 1}
    bodies = {r["custom_id"]: r["response"]["body"] for r in out}
    assert all(b["object"] == "response" and b["status"] == "completed" for b in bodies.values())
    assert backend.calls == 3  # "kept" was answered from the cache
    assert client.get(f"{url}/{bodies['a']['id']}").status_code == 404
    assert client.get(f"{url}/{bodies['kept']['id']}").status_code == 200
    assert errors[0]["custom_id"] == "lost"
    assert errors[0]["response"]["body"]["error"]["code"] == "previous_response_not_found"


def stuck_store(**kwargs):
    """A store whose first line is answered and whose others never get a turn."""
    gone = []

    async def send(url, body, headers):
        if body["messages"][0]["content"] == "first":
            return 200, {"ok": True}, {}
        try:
            await asyncio.Event().wait()
        finally:
            gone.append(body["messages"][0]["content"])

    store = BatchStore(send, concurrency=2, **kwargs)
    f = store.add_file(jsonl(line("0", "first"), *(line(str(i), "x") for i in range(1, 6))), "batch", "in", None)
    return store, store.create_batch({"input_file_id": f["id"], "endpoint": URL}, None, {})["id"], gone


def test_cancelling_ends_lines_that_wait_for_a_slot(monkeypatch):
    monkeypatch.setattr(BatchStore, "stop_grace_s", 0.05)

    async def scenario():
        store, batch_id, gone = stuck_store()
        task = store.tasks[batch_id]
        await asyncio.sleep(0.01)
        assert store.cancel(batch_id, None)["status"] == "cancelling"
        store.cancel(batch_id, None)  # asking twice is fine
        await asyncio.wait_for(task, 5)
        return store.public(store.get_batch(batch_id, None)), gone

    batch, gone = asyncio.run(scenario())
    assert batch["status"] == "cancelled" and batch["output_file_id"]
    assert batch["request_counts"] == {"total": 6, "completed": 1, "failed": 0}
    assert gone == ["x", "x"]  # the two in flight; the others were never sent


def test_a_batch_expires_on_time_though_its_lines_still_wait(monkeypatch):
    async def scenario():
        start = time.time()
        # a day passes in 0.1 s
        store, batch_id, gone = stuck_store(clock=lambda: start + (time.time() - start) * 864_000)
        await asyncio.wait_for(store.tasks[batch_id], 5)
        return store.public(store.get_batch(batch_id, None)), gone

    monkeypatch.setattr(BatchStore, "expiry_check_s", 0.02)
    monkeypatch.setattr(BatchStore, "stop_grace_s", 0.05)
    batch, gone = asyncio.run(scenario())
    assert batch["status"] == "expired" and batch["output_file_id"]
    assert batch["request_counts"] == {"total": 6, "completed": 1, "failed": 0}
    assert gone == ["x", "x"]

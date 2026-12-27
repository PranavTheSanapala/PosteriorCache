import asyncio
import json
import os
import stat

from posteriorcache.gateway.batches import BatchStore

URL = "/v1/chat/completions"


def line(cid, text):
    body = {"model": "m", "messages": [{"role": "user", "content": text}]}
    return json.dumps({"custom_id": cid, "method": "POST", "url": URL, "body": body})


def jsonl(n):
    return ("\n".join(line(str(i), f"q{i}") for i in range(n)) + "\n").encode()


class Upstream:
    """Counts calls per custom prompt; ``gate`` blocks after ``allow`` calls."""

    def __init__(self, allow=None):
        self.sent: list[str] = []
        self.allow = allow
        self.gate = asyncio.Event()

    async def __call__(self, url, body, headers):
        self.sent.append(body["messages"][0]["content"])
        if self.allow is not None and len(self.sent) > self.allow:
            await self.gate.wait()
        return 200, {"echo": body["messages"][0]["content"], "auth": headers.get("authorization")}, {}


async def crash_after(tmp_path, n_lines, allow, headers=None):
    """Start a batch, let ``allow`` lines finish, then shut the store down."""
    up = Upstream(allow=allow)
    store = BatchStore(up, concurrency=1, state_dir=tmp_path)
    f = store.add_file(jsonl(n_lines), "batch", "in.jsonl", "alice")
    b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, "alice", headers or {})
    while len(up.sent) <= allow:
        await asyncio.sleep(0)
    await store.aclose()
    return b["id"], up


def read_output(store, batch):
    content = store.get_file(batch["output_file_id"], "alice").content.decode()
    return [json.loads(x) for x in content.splitlines()]


def test_restart_resumes_only_unfinished_lines(tmp_path):
    async def scenario():
        batch_id, first = await crash_after(tmp_path, 10, allow=4, headers={"authorization": "Bearer k"})
        up = Upstream()
        store = BatchStore(up, concurrency=4, state_dir=tmp_path)
        assert store.get_batch(batch_id, "alice")["status"] == "in_progress"
        assert await store.resume() == [batch_id]
        await store.tasks[batch_id]
        return first, up, store, store.get_batch(batch_id, "alice")

    first, up, store, batch = asyncio.run(scenario())
    assert batch["status"] == "completed"
    assert batch["request_counts"] == {"total": 10, "completed": 10, "failed": 0}
    assert sorted(up.sent) == sorted(f"q{i}" for i in range(4, 10))  # q4 was in flight
    out = read_output(store, batch)
    assert [r["custom_id"] for r in out] == [str(i) for i in range(10)]
    assert all(r["response"]["body"]["auth"] == "Bearer k" for r in out)
    assert store.stats()["skipped_lines"] == 4 and store.stats()["resumed_lines"] == 6
    assert not (tmp_path / "batches" / f"{batch['id']}.done.jsonl").exists()


def test_finished_batches_and_files_survive_a_restart(tmp_path):
    async def scenario():
        store = BatchStore(Upstream(), state_dir=tmp_path)
        f = store.add_file(jsonl(3), "batch", "in.jsonl", "alice")
        b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, "alice", {})
        await store.tasks[b["id"]]
        return b["id"]

    batch_id = asyncio.run(scenario())
    store = BatchStore(Upstream(), state_dir=tmp_path)
    batch = store.get_batch(batch_id, "alice")
    assert batch["status"] == "completed" and len(read_output(store, batch)) == 3
    assert asyncio.run(store.resume()) == []
    assert store.list_batches("alice")["data"][0]["id"] == batch_id
    assert store.list_batches("bob")["data"] == []
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_batch_past_its_window_expires_with_partial_results(tmp_path):
    async def scenario():
        batch_id, _ = await crash_after(tmp_path, 6, allow=2)
        later = BatchStore(Upstream(), state_dir=tmp_path, clock=lambda: 2e10)
        await later.resume()
        return later, later.get_batch(batch_id, "alice")

    store, batch = asyncio.run(scenario())
    assert batch["status"] == "expired" and batch["expired_at"] == int(2e10)
    assert batch["completed_at"] is None
    assert [r["custom_id"] for r in read_output(store, batch)] == ["0", "1"]


def test_cancelling_batch_is_finished_on_restart(tmp_path):
    async def scenario():
        up = Upstream(allow=1)
        store = BatchStore(up, concurrency=1, state_dir=tmp_path)
        f = store.add_file(jsonl(5), "batch", "in.jsonl", "alice")
        b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, "alice", {})
        while len(up.sent) <= 1:
            await asyncio.sleep(0)
        store.cancel(b["id"], "alice")
        await store.aclose()
        again = BatchStore(Upstream(), state_dir=tmp_path)
        await again.resume()
        return again.get_batch(b["id"], "alice")

    batch = asyncio.run(scenario())
    assert batch["status"] == "cancelled" and batch["request_counts"]["completed"] == 1


def test_torn_journal_line_is_resent(tmp_path):
    async def scenario():
        batch_id, _ = await crash_after(tmp_path, 4, allow=2)
        journal = tmp_path / "batches" / f"{batch_id}.done.jsonl"
        with open(journal, "a") as fh:
            fh.write('{"i": 3, "resu')  # crash mid-write
        up = Upstream()
        store = BatchStore(up, state_dir=tmp_path)
        await store.resume()
        await store.tasks[batch_id]
        return up, store.get_batch(batch_id, "alice")

    up, batch = asyncio.run(scenario())
    assert sorted(up.sent) == ["q2", "q3"] and batch["request_counts"]["completed"] == 4


def test_deleted_files_are_removed_from_disk(tmp_path):
    store = BatchStore(Upstream(), state_dir=tmp_path)
    f = store.add_file(jsonl(1), "batch", "in.jsonl", None)
    store.delete_file(f["id"], None)
    assert list((tmp_path / "files").iterdir()) == []
    assert BatchStore(Upstream(), state_dir=tmp_path).files == {}


def test_gateway_resumes_batches_across_app_restarts(tmp_path):
    import httpx

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    async def scenario():
        first = MockBackend(time_scale=0.02)
        app = create_app(first, batch_concurrency=1, batch_state_dir=str(tmp_path))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
                fid = (await c.post("/v1/files", files={"file": ("in", jsonl(12))},
                                    data={"purpose": "batch"})).json()["id"]
                spec = {"input_file_id": fid, "endpoint": URL, "completion_window": "24h"}
                batch_id = (await c.post("/v1/batches", json=spec)).json()["id"]
                while app.state.batches.batches[batch_id]["request_counts"]["completed"] < 3:
                    await asyncio.sleep(0.005)
        second = MockBackend(time_scale=0)
        app2 = create_app(second, batch_state_dir=str(tmp_path))
        async with app2.router.lifespan_context(app2):
            await app2.state.batches.tasks[batch_id]
            transport = httpx.ASGITransport(app=app2)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
                batch = (await c.get(f"/v1/batches/{batch_id}")).json()
                out = (await c.get(f"/v1/files/{batch['output_file_id']}/content")).text
                metrics = (await c.get("/metrics")).text
        return first, second, batch, out, metrics

    first, second, batch, out, metrics = asyncio.run(scenario())
    assert batch["status"] == "completed"
    assert batch["request_counts"] == {"total": 12, "completed": 12, "failed": 0}
    assert len(out.splitlines()) == 12
    assert first.calls + second.calls <= 13  # at most the in-flight line is sent twice
    assert second.calls < 12
    assert 'posteriorcache_batch_resumed_lines_total{action="kept"}' in metrics
    assert 'posteriorcache_batches{status="completed"} 1' in metrics
    size = sum(f.stat().st_size for f in (tmp_path / "files").glob("*.bin"))
    assert "posteriorcache_batch_files 2\n" in metrics
    assert f"posteriorcache_batch_file_bytes {size}\n" in metrics


def test_cli_batch_state_dir_flag(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, parse_args

    app = build_app(parse_args(["--batch-state-dir", str(tmp_path / "state")]))
    assert app.state.batches.state_dir == tmp_path / "state"
    assert (tmp_path / "state" / "batches").is_dir()


def test_file_contents_stay_on_disk(tmp_path):
    async def scenario(store):
        f = store.add_file(jsonl(3), "batch", "in.jsonl", "alice")
        b = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, "alice", {})
        await store.tasks[b["id"]]
        return f, store.get_batch(b["id"], "alice")

    store = BatchStore(Upstream(), state_dir=tmp_path)
    f, batch = asyncio.run(scenario(store))
    for again in (store, BatchStore(Upstream(), state_dir=tmp_path)):
        assert [x.data for x in again.files.values()] == [None, None]
        assert again.get_file(f["id"], "alice").content == jsonl(3)
        assert again.get_file(f["id"], "alice").as_dict()["bytes"] == len(jsonl(3))
        assert len(read_output(again, batch)) == 3
    asyncio.run(scenario(in_memory := BatchStore(Upstream())))
    assert all(x.path is None and x.content for x in in_memory.files.values())

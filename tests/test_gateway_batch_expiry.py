"""Batch files and results are deleted when their time is up."""

import asyncio
import json
import os

import openai
import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.batches import DAY, RECORD_S, BatchError, BatchStore
from posteriorcache.gateway.message_batches import message_batch

URL = "/v1/chat/completions"
T0 = 1_800_000_000


class Clock:
    def __init__(self):
        self.now = float(T0)

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def jsonl(n=2):
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    lines = [{"custom_id": str(i), "method": "POST", "url": URL, "body": body} for i in range(n)]
    return "".join(json.dumps(line) + "\n" for line in lines).encode()


async def answer(url, body, headers):
    return 200, {"ok": True}, {}


async def run(store, **spec):
    f = store.add_file(jsonl(), "batch", "in.jsonl", None)
    made = store.create_batch({"input_file_id": f["id"], "endpoint": URL, **spec}, None, {"authorization": "Bearer k"})
    await store.tasks[made["id"]]
    return store.get_batch(made["id"], None)


async def run_messages(store):
    params = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    made = store.create_message_batch({"requests": [{"custom_id": "a", "params": params}]}, None, {})
    await store.tasks[made["id"]]
    return store.get_batch(made["id"], None, messages=True)


def on_disk(tmp_path):
    return sorted(p.name for p in tmp_path.rglob("*") if p.is_file())


def test_files_then_the_batch_itself_are_forgotten(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    batch = asyncio.run(run(store))
    output = store.get_file(batch["output_file_id"], None)
    assert output.as_dict()["expires_at"] == T0 + 30 * DAY
    clock.now += 30 * DAY - 1
    assert store.get_file(output.id, None).content
    clock.now += 1
    with pytest.raises(BatchError, match="No such File"):
        store.get_file(output.id, None)
    assert on_disk(tmp_path) == [f"{batch['id']}.json"]
    assert store.stats()["expired_files"] == 2 and store.stats()["files"] == 0
    # What the batch was stays visible for longer.
    assert store.get_batch(batch["id"], None)["output_file_id"] == output.id
    clock.now = T0 + RECORD_S
    assert store.list_batches(None)["data"] == []
    assert on_disk(tmp_path) == []


def test_zero_days_keeps_everything(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock, retention_s=None)
    batch = asyncio.run(run(store))
    messages = asyncio.run(run_messages(store))
    clock.now += 1000 * DAY
    assert store.get_file(batch["output_file_id"], None).as_dict()["expires_at"] is None
    assert store.list_batches(None)["data"]
    assert store.message_results(messages["id"], None).content


def test_turning_expiry_on_gives_old_files_a_full_period(tmp_path, clock):
    before = BatchStore(answer, state_dir=tmp_path, clock=clock, retention_s=None)
    batch = asyncio.run(run(before))
    for path in (tmp_path / "files").glob("*.json"):  # as written before files could expire
        meta = json.loads(path.read_text())
        del meta["expires_at"]
        path.write_text(json.dumps(meta))
    clock.now += 100 * DAY
    BatchStore(answer, state_dir=tmp_path, clock=clock)
    clock.now += 10 * DAY  # a second start does not begin the period again
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    expires_at = store.get_file(batch["output_file_id"], None).expires_at
    assert expires_at == T0 + 130 * DAY


def test_a_client_can_ask_for_less_but_not_for_more(clock):
    store = BatchStore(answer, clock=clock, retention_s=2 * DAY)

    def expiry(seconds):
        policy = {"anchor": "created_at", "seconds": seconds}
        return store.add_file(b"x", "batch", "f", None, policy)["expires_at"] - T0

    assert expiry(3600) == 3600
    assert expiry(20 * DAY) == 2 * DAY
    batch = asyncio.run(run(store, output_expires_after={"anchor": "created_at", "seconds": 7200}))
    assert store.get_file(batch["output_file_id"], None).expires_at == T0 + 7200
    assert store.get_file(batch["input_file_id"], None).expires_at == T0 + 2 * DAY


@pytest.mark.parametrize(
    "policy",
    [
        {"anchor": "created_at", "seconds": 3599},
        {"anchor": "created_at", "seconds": 30 * DAY + 1},
        {"anchor": "created_at", "seconds": "7200"},
        {"anchor": "created_at", "seconds": True},
        {"anchor": "created_at"},
        {"anchor": "last_active_at", "seconds": 7200},
        7200,
    ],
)
def test_a_bad_policy_is_refused(policy, clock):
    store = BatchStore(answer, clock=clock)
    with pytest.raises(BatchError, match="^expires_after"):
        store.add_file(b"x", "batch", "f", None, policy)
    f = store.add_file(jsonl(), "batch", "f", None)
    spec = {"input_file_id": f["id"], "endpoint": URL, "output_expires_after": policy}
    with pytest.raises(BatchError, match="^output_expires_after"):
        store.create_batch(spec, None, {})
    assert store.batches == {}


def test_the_input_of_a_running_batch_outlives_its_expiry(tmp_path, clock):
    async def scenario():
        started, gate = asyncio.Event(), asyncio.Event()

        async def slow(url, body, headers):
            started.set()
            await gate.wait()
            return await answer(url, body, headers)

        store = BatchStore(slow, state_dir=tmp_path, clock=clock)
        policy = {"anchor": "created_at", "seconds": 3600}
        f = store.add_file(jsonl(), "batch", "in", None, policy)
        batch = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, None, {})
        await started.wait()
        clock.now += 7200
        with pytest.raises(BatchError, match="No such File"):
            store.get_file(f["id"], None)
        await store.aclose()  # a restart after the file expired
        again = BatchStore(answer, state_dir=tmp_path, clock=clock)
        assert await again.resume() == [batch["id"]]
        assert f["id"] in again.files
        await again.tasks[batch["id"]]
        done = again.get_batch(batch["id"], None)
        assert f["id"] not in again.files
        return done

    batch = asyncio.run(scenario())
    assert batch["status"] == "completed"
    assert batch["request_counts"] == {"total": 2, "completed": 2, "failed": 0}


def test_message_results_go_after_29_days_and_the_batch_says_so(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    batch = asyncio.run(run_messages(store))
    assert len(store.files) == 1  # the requests went when the batch ended
    clock.now += 29 * DAY - 1
    assert store.message_results(batch["id"], None).content
    clock.now += 1
    for reader in (store, BatchStore(answer, state_dir=tmp_path, clock=clock)):
        shown = message_batch(reader.get_batch(batch["id"], None, messages=True), "http://gw")
        assert shown["results_url"] is None and shown["processing_status"] == "ended"
        assert shown["archived_at"] == "2027-02-13T08:00:00Z"
        with pytest.raises(BatchError, match="have expired"):
            reader.message_results(batch["id"], None)


def test_the_api_key_is_forgotten_when_the_batch_ends(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    batch = asyncio.run(run(store))
    path = tmp_path / "batches" / f"{batch['id']}.json"
    assert "Bearer k" not in path.read_text()
    # A state directory of an earlier version still has it.
    path.write_text(json.dumps({**batch, "_headers": {"authorization": "Bearer k"}}))
    BatchStore(answer, state_dir=tmp_path, clock=clock)
    assert "Bearer k" not in path.read_text()


def test_leftovers_of_a_crash_are_removed(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    asyncio.run(run(store))
    kept = on_disk(tmp_path)
    names = ["files/file-a.bin", "files/file-b.json", "files/file-c.bin.tmp", "batches/batch_d.done.jsonl"]
    for name in names:
        (tmp_path / name).write_text("{}")
    BatchStore(answer, state_dir=tmp_path, clock=clock)
    assert len(on_disk(tmp_path)) == len(kept) + 4  # maybe another process is writing them
    for name in names:
        os.utime(tmp_path / name, (0, 0))
    BatchStore(answer, state_dir=tmp_path, clock=clock)
    assert on_disk(tmp_path) == kept


def test_a_full_disk_does_not_fail_reads(tmp_path, clock, monkeypatch):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    batch = asyncio.run(run_messages(store))
    clock.now += 30 * DAY

    def full(path, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store, "_write", full)
    assert store.get_batch(batch["id"], None, messages=True)["status"] == "completed"
    assert list((tmp_path / "files").iterdir()) == []


def test_an_idle_gateway_deletes_expired_files(tmp_path, clock, monkeypatch):
    monkeypatch.setattr("posteriorcache.gateway.batches.SWEEP_S", 0)

    async def scenario():
        store = BatchStore(answer, state_dir=tmp_path, clock=clock)
        await run(store)
        await store.start()
        clock.now += 30 * DAY

        async def emptied():
            while store.files:
                await asyncio.sleep(0)

        await asyncio.wait_for(emptied(), 10)
        await store.aclose()

    asyncio.run(scenario())
    assert list((tmp_path / "files").iterdir()) == []


def test_the_official_sdk_sets_and_reads_expiry():
    app = create_app(MockBackend(time_scale=0), batch_retention_s=5 * DAY)
    with TestClient(app) as http:
        sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1", http_client=http)
        f = sdk.files.create(file=("in", jsonl()), purpose="batch")
        assert f.expires_at == f.created_at + 5 * DAY
        policy = {"anchor": "created_at", "seconds": 7200}
        f = sdk.files.create(file=("in", jsonl()), purpose="batch", expires_after=policy)
        assert f.expires_at == f.created_at + 7200
        with pytest.raises(openai.BadRequestError, match="expires_after.seconds"):
            sdk.files.create(
                file=("in", b""), purpose="batch",
                expires_after={"anchor": "created_at", "seconds": 1},
            )
        assert "posteriorcache_batch_files_expired_total 0\n" in http.get("/metrics").text


@pytest.mark.parametrize(("days", "seconds"), [("7", 7 * DAY), ("0", None), (None, 30 * DAY)])
def test_cli_batch_file_days(days, seconds):
    from posteriorcache.gateway.__main__ import build_app, parse_args

    app = build_app(parse_args(["--batch-file-days", days] if days else []))
    assert app.state.batches.retention_s == seconds


def test_files_are_listed_for_their_owner(tmp_path, clock):
    store = BatchStore(answer, state_dir=tmp_path, clock=clock)
    made = []
    for i in range(4):
        policy = {"anchor": "created_at", "seconds": 3600} if i == 0 else None
        made.append(store.add_file(b"x", "batch", f"{i}", "alice", policy)["id"])
        clock.now += 1
    store.add_file(b"x", "batch", "b", "bob")
    output = store.add_file(b"x", "batch_output", "o", "alice")["id"]

    def ids(store, **query):
        return [f["id"] for f in store.list_files("alice", **query)["data"]]

    for reader in (store, BatchStore(answer, state_dir=tmp_path, clock=clock)):
        assert ids(reader) == [output, *made[::-1]]
        assert ids(reader, order="asc", purpose="batch") == made
        assert ids(reader, purpose="batch_output") == [output]
        assert ids(reader, after=made[2], limit=1) == [made[1]]
        assert reader.list_files("alice", limit=1)["has_more"]
        for bad in ({"order": "up"}, {"limit": 0}, {"after": "file-x"}):
            with pytest.raises(BatchError):
                reader.list_files("alice", **bad)
    clock.now += 3600
    assert made[0] not in ids(store) and len(ids(store)) == 4


def test_the_official_sdk_pages_through_files():
    app = create_app(MockBackend(time_scale=0), batch_concurrency=1)
    params = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as http:
        sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1", http_client=http)
        made = [sdk.files.create(file=("in", jsonl()), purpose="batch").id for _ in range(5)]
        batch = {"requests": [{"custom_id": "a", "params": params}]}
        assert http.post("/v1/messages/batches", json=batch).status_code == 200
        seen = []
        for f in sdk.files.list(limit=2):  # not the message batch's own files
            seen.append(f.id)
            assert len(seen) <= 5, "the same page came back"
        assert seen == made[::-1]
        for file_id in seen:
            assert sdk.files.delete(file_id).deleted
        assert sdk.files.list().data == []

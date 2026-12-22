import asyncio
import itertools
import json
import os
import stat
import threading

import pytest

from posteriorcache.gateway.embeddings import EmbeddingCache
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.responses import ResponseStore
from posteriorcache.gateway.snapshot_file import Snapshot, write_snapshot, write_snapshot_async


def reply(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def stored(i):
    return {"id": f"resp_{i}", "output": []}


def test_async_write_lets_other_tasks_run_until_it_is_done(tmp_path):
    path = tmp_path / "snap"
    gate = threading.Event()

    def lines():
        yield "one"
        assert gate.wait(5)  # only set by the event loop, while this is writing
        yield "two"

    async def scenario():
        task = asyncio.create_task(write_snapshot_async(path, Snapshot(2, lines())))
        while not (tmp_path / "snap.tmp").exists():
            await asyncio.sleep(0.001)
        assert not path.exists()
        gate.set()
        assert await task == 2

    asyncio.run(scenario())
    assert path.read_text() == "one\ntwo\n"


def test_cancelled_write_keeps_the_previous_snapshot(tmp_path):
    path = tmp_path / "snap"
    path.write_text("good\n")

    async def scenario():
        task = asyncio.create_task(
            write_snapshot_async(path, Snapshot(1, itertools.repeat("endless")))
        )
        while not (tmp_path / "snap.tmp").exists():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert os.listdir(tmp_path) == ["snap"]  # the thread has stopped already

    asyncio.run(scenario())
    assert path.read_text() == "good\n"


def test_failed_write_leaves_no_partial_file(tmp_path):
    def broken():
        yield "one"
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_snapshot(tmp_path / "snap", Snapshot(2, broken()))
    assert os.listdir(tmp_path) == []


def test_snapshots_are_private_even_over_a_leftover_tmp_file(tmp_path):
    leftover = tmp_path / "snap.tmp"
    leftover.write_text("x" * 100)
    leftover.chmod(0o644)
    write_snapshot(tmp_path / "snap", Snapshot(1, ["one"]))
    assert (tmp_path / "snap").read_text() == "one\n"
    assert stat.S_IMODE((tmp_path / "snap").stat().st_mode) == 0o600


def test_snapshot_holds_the_captured_moment(tmp_path):
    cache = ResponseCache(max_entries=2)
    cache.put("a", reply("A"))
    cache.put("b", reply("B"))
    embeddings = EmbeddingCache(2)
    embeddings.put("x", [1.0], 1)
    pending, pending_embeddings = cache.snapshot(), embeddings.snapshot()
    cache.put("c", reply("C"))  # evicts "a" before anything was written
    embeddings.put("y", [2.0], 1)
    assert write_snapshot(tmp_path / "c", pending) == 2
    assert write_snapshot(tmp_path / "e", pending_embeddings) == 1
    keys = [json.loads(line).get("key") for line in (tmp_path / "c").read_text().splitlines()]
    assert keys == [None, "a", "b"]
    assert len((tmp_path / "e").read_text().splitlines()) == 2


def test_response_deleted_while_its_snapshot_is_written_stays_deleted(tmp_path):
    path = tmp_path / "responses"
    store = ResponseStore()
    for i in range(3):
        store.put(stored(i), [{"role": "user", "content": f"secret {i}"}])
    snapshot = store.snapshot()
    assert store.delete("resp_1")
    write_snapshot(path, snapshot)
    assert store.delete("resp_2")  # after the rename: noted in the new file

    restored = ResponseStore()
    assert restored.load(path) == 1
    assert restored.get("resp_0") and not restored.get("resp_1") and not restored.get("resp_2")
    store.save(path)  # and the next save drops the text itself
    assert "secret 1" not in path.read_text() and "deleted" not in path.read_text()


def test_deletion_waits_for_a_snapshot_that_is_being_renamed(tmp_path, monkeypatch):
    """A DELETE between the last line and the rename would otherwise be noted
    in the file that is about to be replaced, and lost."""
    path = tmp_path / "responses"
    store = ResponseStore()
    store.put(stored(0), [])
    store.save(path)
    deleter = threading.Thread(target=store.delete, args=("resp_0",))
    replace = os.replace

    def slow_replace(src, dst):
        deleter.start()
        deleter.join(0.05)
        assert deleter.is_alive()  # waiting for the rename
        replace(src, dst)

    monkeypatch.setattr(os, "replace", slow_replace)
    store.save(path)
    deleter.join()
    assert ResponseStore().load(path) == 0

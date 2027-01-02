import asyncio

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.__main__ import build_app, parse_args
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.meaning import DenseBucket, ServerEmbedder, VectorShelf
from softmaxx.gateway.semantic import SemanticCache
from softmaxx.gateway.snapshot_file import write_snapshot

# Two questions about a lost card, and one about something else.
VECTORS = {
    "I lost my card": [1.0, 0.0, 0.1],
    "My card got lost": [1.0, 0.1, 0.0],
    "What is the exchange rate?": [0.0, 1.0, 0.0],
}


class FakeServer:
    def __init__(self):
        self.asked = []
        self.fail: Exception | None = None

    async def __call__(self, body):
        self.asked.append(body["input"][0])
        if self.fail is not None:
            raise self.fail
        # not of length 1, as some servers answer
        vector = [3 * x for x in VECTORS.get(body["input"][0], [0.0, 0.0, 1.0])]
        return {"data": [{"index": 0, "embedding": vector}]}


def body(text, **extra):
    return {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": text}], **extra}


def meaning_cache(server, threshold=0.95, clock=None, **options):
    embedder = ServerEmbedder(server, "embedder", **({"clock": clock} if clock else {}))
    return SemanticCache(threshold=threshold, meaning=embedder, **options)


def ask(cache, text, answer=None, namespace=""):
    """Look ``text`` up and, on a miss, store ``answer``."""
    hit = asyncio.run(cache.lookup(body(text), namespace))
    if hit is None and answer is not None:
        cache.put(body(text), answer, namespace)
    return hit


def test_finds_a_rewording_that_shares_little_spelling():
    server = FakeServer()
    cache = meaning_cache(server)
    assert ask(cache, "I lost my card", {"a": 1}) is None
    answer, similarity = ask(cache, "My card got lost")
    assert answer == {"a": 1} and 0.98 < similarity < 1
    assert ask(cache, "What is the exchange rate?") is None
    assert server.asked == list(VECTORS)  # once each: storing an answer asks for no second vector
    assert ask(cache, "I lost my card", namespace="other tenant") is None


def test_the_same_text_passes_a_threshold_of_one():
    cache = meaning_cache(FakeServer(), threshold=1.0)
    ask(cache, "I lost my card", {"a": 1})
    assert ask(cache, "I lost my card") is not None
    assert ask(cache, "My card got lost") is None


def test_questions_with_other_numbers_are_never_matched():
    cache = meaning_cache(FakeServer())  # gives every unknown text the same vector
    ask(cache, "Where is order 12345678?", {"a": 1})
    assert ask(cache, "Where is order 12345679?") is None
    assert ask(cache, "Do you know where order 12345678 is?") is not None


def test_a_failing_server_is_a_miss_and_is_left_alone_for_a_while():
    server, now = FakeServer(), [0.0]
    cache = meaning_cache(server, clock=lambda: now[0])
    server.fail = httpx.ConnectError("down")
    for _ in range(3):
        assert ask(cache, "I lost my card", {"a": 1}) is None
    assert ask(cache, "My card got lost") is None
    assert server.asked == ["I lost my card"] * 3 and len(cache) == 0
    stats = cache.stats()["embeddings"]
    assert (stats["calls"], stats["errors"], stats["skipped"]) == (3, 3, 1)
    now[0] = 6.0
    ask(cache, "I lost my card")  # tests the server: still down, so left alone again
    ask(cache, "I lost my card")
    assert len(server.asked) == 4
    server.fail, now[0] = None, 12.0
    ask(cache, "I lost my card", {"a": 1})
    assert ask(cache, "My card got lost") is not None


def test_a_failure_now_and_then_does_not_switch_the_cache_off():
    server = FakeServer()
    cache = meaning_cache(server, clock=lambda: 0.0)
    for i in range(20):
        server.fail = httpx.ReadError("cut") if i % 3 else None  # two of three fail
        ask(cache, f"question {i}")
    assert len(server.asked) == 20 and cache.stats()["embeddings"]["skipped"] == 0


def test_one_question_at_a_time_tests_a_server_that_was_down():
    gate, asked, now = asyncio.Event(), [], [0.0]

    async def slow(body):
        asked.append(body["input"][0])
        if len(asked) <= 3:
            raise httpx.ConnectError("down")
        await gate.wait()
        return {"data": [{"embedding": [1.0, 0.0]}]}

    async def main():
        embed = ServerEmbedder(slow, "embedder", clock=lambda: now[0])
        for i in range(3):
            await embed(f"q{i}")
        now[0] = 6.0
        test = asyncio.create_task(embed("test"))
        while len(asked) < 4:
            await asyncio.sleep(0)
        assert await embed("other") is None  # does not wait for the test
        gate.set()
        assert await test is not None and await embed("other") is not None

    asyncio.run(main())


def test_a_text_the_server_refuses_does_not_pause_it():
    server = FakeServer()
    cache = meaning_cache(server)
    request = httpx.Request("POST", "http://embedder/embeddings")
    server.fail = httpx.HTTPStatusError("too long", request=request, response=httpx.Response(400))
    assert ask(cache, "a very long text") is None
    server.fail = None
    ask(cache, "I lost my card", {"a": 1})
    assert ask(cache, "My card got lost") is not None


def test_a_slow_server_does_not_hold_the_request():
    async def never(_):
        await asyncio.Event().wait()

    cache = SemanticCache(meaning=ServerEmbedder(never, "embedder", timeout_s=0.01))
    assert ask(cache, "I lost my card") is None
    assert cache.stats()["embeddings"]["errors"] == 1


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan"), 1.0], None, "text"])
def test_nonsense_from_the_server_is_a_miss(vector):
    async def nonsense(_):
        return {"data": [{"embedding": vector}]}

    cache = SemanticCache(meaning=ServerEmbedder(nonsense, "embedder"))
    assert ask(cache, "I lost my card", {"a": 1}) is None
    assert len(cache) == 0


def test_a_server_that_changes_its_model_starts_over(monkeypatch):
    server = FakeServer()
    cache = meaning_cache(server)
    ask(cache, "I lost my card", {"a": 1})
    monkeypatch.setitem(VECTORS, "My card got lost", [1.0, 0.1])
    assert ask(cache, "My card got lost", {"a": 2}) is None
    assert ask(cache, "My card got lost")[0] == {"a": 2}


def test_a_refreshed_answer_replaces_the_old_one_without_a_lookup():
    cache = meaning_cache(FakeServer())
    ask(cache, "I lost my card", {"a": "old"})
    cache.meaning._recent.clear()  # long ago
    cache.put(body("I lost my card"), {"a": "new"})
    assert ask(cache, "My card got lost")[0] == {"a": "new"}


def test_snapshot_keeps_the_vectors_and_belongs_to_one_model(tmp_path):
    path = tmp_path / "semantic.jsonl"
    cache = meaning_cache(FakeServer())
    ask(cache, "I lost my card", {"a": 1})
    assert cache.save(path) == 1
    server = FakeServer()
    restored = meaning_cache(server)
    assert restored.load(path) == 1 and server.asked == []
    assert ask(restored, "My card got lost")[0] == {"a": 1}
    other = SemanticCache(meaning=ServerEmbedder(FakeServer(), "another model"))
    assert other.load(path) == 0
    assert SemanticCache().load(path) == 0


def test_dense_bucket_agrees_with_comparing_one_by_one():
    rng = np.random.default_rng(0)
    bucket, kept = DenseBucket(), {}
    for step in range(400):
        name = f"q{rng.integers(60)}"
        if rng.random() < 0.4:
            bucket.remove(name)
            kept.pop(name, None)
        else:
            v = rng.normal(size=8).astype(np.float32)
            kept[name] = v / np.linalg.norm(v)
            bucket.add(name, kept[name])
        assert len(bucket) == len(kept)
        if step % 10 == 0 and kept:
            query = rng.normal(size=8).astype(np.float32)
            query /= np.linalg.norm(query)
            best = max(kept, key=lambda m: float(kept[m] @ query))
            name, score = bucket.nearest(query, -1.0)
            assert name == best and score == pytest.approx(float(kept[best] @ query), abs=1e-5)


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_answers_a_rewording_and_reports_the_embeddings(stream):
    server, backend = FakeServer(), MockBackend(time_scale=0)
    client = TestClient(create_app(backend, semantic=meaning_cache(server)))
    first = client.post("/v1/chat/completions", json=body("I lost my card"))
    again = client.post("/v1/chat/completions", json=body("My card got lost", stream=stream))
    assert first.headers["x-softmaxx"] == "miss" and again.headers["x-softmaxx"] == "semantic"
    server.fail = httpx.ConnectError("down")
    other = client.post("/v1/chat/completions", json=body("Something new", stream=stream))
    assert other.status_code == 200 and other.headers["x-softmaxx"] == "miss"
    metrics = client.get("/metrics").text
    assert 'softmaxx_semantic_embedding_requests_total{result="ok"} 2' in metrics
    assert 'softmaxx_semantic_embedding_requests_total{result="error"} 1' in metrics


def test_flags():
    url = ["--upstream", "mock", "--semantic-embeddings", "http://localhost:8001/v1"]
    with pytest.raises(SystemExit, match="--semantic-embedding-model"):
        build_app(parse_args(url))
    app = build_app(parse_args([*url, "--semantic-embedding-model", "e"]))
    assert app.state.semantic.threshold == 0.95 and app.state.semantic.meaning.model == "e"


def test_a_lone_question_shares_its_vector_until_a_second_one_comes():
    one, two, three = np.eye(3, dtype=np.float32)
    bucket = DenseBucket()
    bucket.add("one", one)
    assert np.shares_memory(bucket._matrix, one)
    bucket.add("one", two)  # asked again, with another vector
    assert bucket.nearest(two, 0.9) == ("one", 1.0)
    bucket.add("three", three)
    bucket.add("one", one)
    bucket.remove("three")
    assert bucket.nearest(one, 0.9) == ("one", 1.0)
    assert bucket.nearest(three, 0.9) is None
    # Its caller's vectors were never written to.
    assert np.array_equal([one, two, three], np.eye(3))


async def vector_per_question(body):
    """A server that gives question i a vector of its own."""
    vector = np.random.default_rng(int(body["input"][0].split()[-1])).normal(size=16)
    return {"data": [{"index": 0, "embedding": vector.tolist()}]}


def test_the_shelf_uses_a_row_again_once_its_vector_is_gone():
    shelf = VectorShelf()
    for i in range(5 * shelf.ROWS):
        kept = shelf.put(i, np.full(4, i, dtype=np.float32))
        assert kept[0] == i
        shelf.drop(i - 10)
    assert len(shelf._blocks) == 1
    assert shelf.put(0, np.ones(6, dtype=np.float32)).shape == (6,)  # another model
    shelf.drop(5 * shelf.ROWS - 1)  # a vector of the one before
    assert shelf.put(1, np.zeros(6, dtype=np.float32)).sum() == 0


def test_a_cache_that_turned_over_many_times_still_finds_the_right_answers():
    cache = meaning_cache(vector_per_question, max_entries=20)
    for i in range(3000):
        n = i % 7 if i % 3 == 0 else i  # some come back all the time
        hit = ask(cache, f"question {n}", {"n": n})
        assert hit is None or hit[0] == {"n": n}
    for (_, message), (vector, _) in cache._entries.items():
        assert np.allclose(vector, cache.meaning.recent(message))
    assert len(cache._shelf._blocks) == 1 and len(cache._shelf._row_of) == 20


def test_a_snapshot_keeps_its_vectors_while_the_cache_moves_on(tmp_path):
    cache = meaning_cache(vector_per_question, max_entries=10)
    for i in range(10):
        ask(cache, f"question {i}", {"n": i})
    then = {key: vector.copy() for key, (vector, _) in cache._entries.items()}
    snapshot = cache.snapshot()  # written on another thread while requests go on
    for i in range(10, 2 * cache._shelf.ROWS):
        ask(cache, f"question {i}", {"n": i})
    path = tmp_path / "semantic.jsonl"
    assert write_snapshot(path, snapshot) == 10
    restored = meaning_cache(vector_per_question)
    assert restored.load(path) == 10
    for key, (vector, _) in restored._entries.items():
        assert np.array_equal(vector, then[key])
    del snapshot
    blocks = len(cache._shelf._blocks)
    for i in range(3 * cache._shelf.ROWS):  # the rows it held are free again
        ask(cache, f"question {i}", {"n": i})
    assert len(cache._shelf._blocks) == blocks

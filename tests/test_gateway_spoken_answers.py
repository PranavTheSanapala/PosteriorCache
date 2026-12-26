"""Answers a model speaks: streamed, replayed, cached and billed."""

import base64
import json
import time

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.audio import cache_lifetime, join_base64
from posteriorcache.gateway.cascade import default_accept
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.streaming import StreamAccumulator, response_to_chunks
from posteriorcache.gateway.verified import response_text

PCM = bytes(range(256)) * 250  # 64,000 bytes, 1.33 s
ASK = {
    "model": "m", "temperature": 0, "modalities": ["text", "audio"],
    "audio": {"voice": "alloy", "format": "pcm16"},
    "messages": [{"role": "user", "content": "Say hello to the whole world"}],
}


def spoken(expires_at=None, transcript="hello there world"):
    audio = {"id": "audio_1", "data": base64.b64encode(PCM).decode(), "transcript": transcript}
    if expires_at is not None:
        audio["expires_at"] = expires_at
    message = {"role": "assistant", "content": None, "audio": audio}
    return {
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def folded(chunks):
    acc = StreamAccumulator()
    for c in chunks:
        acc.add(c)
    return acc


class Speaker:
    """A model server that answers out loud."""

    def __init__(self, lives=3600):
        self.lives, self.calls = lives, 0

    def reply(self):
        self.calls += 1
        return spoken(None if self.lives is None else int(time.time() + self.lives))

    async def complete(self, body):
        return self.reply()

    async def stream(self, body):
        for c in response_to_chunks(self.reply()):
            yield c


def ask(client, stream, **extra):
    reply = client.post("/v1/chat/completions", json={**ASK, **extra, "stream": stream})
    assert reply.status_code == 200
    if not stream:
        return reply.headers["X-PosteriorCache"], reply.json()["choices"][0]["message"]
    lines = [line[6:] for line in reply.text.splitlines() if line.startswith("data: ")]
    chunks = [json.loads(line) for line in lines if line != "[DONE]"]
    return reply.headers["X-PosteriorCache"], folded(chunks).response()["choices"][0]["message"]


def test_a_replayed_answer_folds_back_into_itself():
    answer = spoken(expires_at=99)
    chunks = list(response_to_chunks(answer))
    assert folded(chunks).response() == answer
    deltas = [c["choices"][0]["delta"].get("audio") for c in chunks]
    deltas = [d for d in deltas if d]
    assert all(d["id"] == "audio_1" for d in deltas)
    # every piece of sound can be played on its own as it arrives
    assert b"".join(base64.b64decode(d["data"]) for d in deltas if "data" in d) == PCM
    assert max(len(json.dumps(d)) for d in deltas) < 64 * 1024


@pytest.mark.parametrize("cut", [3000, 1000, 1])  # whole groups, padded, tiny
def test_pieces_encoded_one_by_one_make_one_sound(cut):
    pieces = [base64.b64encode(PCM[i : i + cut]).decode() for i in range(0, 9000, cut)]
    assert base64.b64decode(join_base64(pieces)) == PCM[:9000]


def test_base64_cut_anywhere_is_put_together():
    text = base64.b64encode(PCM[:100]).decode()
    assert join_base64([text[:7], text[7:50], text[50:]]) == text
    assert join_base64([]) == ""
    assert join_base64(["A=", "junk"]) == "A=junk"  # not base64: left as it came


@pytest.mark.parametrize("first, second", [(False, True), (True, False), (True, True)])
def test_a_cached_answer_keeps_its_sound(first, second):
    server = Speaker()
    client = TestClient(create_app(server))
    outcomes = [ask(client, first), ask(client, second)]
    assert [o for o, _ in outcomes] == ["miss", "hit"]
    assert outcomes[0][1] == outcomes[1][1]
    assert outcomes[1][1]["audio"]["transcript"] == "hello there world"
    assert server.calls == 1


def test_an_answer_leaves_the_cache_while_it_can_still_be_replied_to():
    now = [0.0]
    server = Speaker(lives=600)
    client = TestClient(create_app(server, cache=ResponseCache(ttl_s=3600, clock=lambda: now[0])))
    assert ask(client, False)[0] == "miss"
    now[0] = 290
    assert ask(client, True)[0] == "hit"
    now[0] = 301  # the model server forgets it at 600
    assert ask(client, False)[0] == "miss"


def test_cache_lifetime():
    assert cache_lifetime(spoken()) is None
    assert cache_lifetime(spoken(expires_at=0)) is None
    assert cache_lifetime(spoken(expires_at="soon")) is None
    assert cache_lifetime(spoken(expires_at=time.time() - 5)) == 0
    assert cache_lifetime(spoken(expires_at=time.time() + 600)) == pytest.approx(300, abs=5)
    assert cache_lifetime({"choices": [{"message": {"content": "hi"}}]}) is None


@pytest.mark.parametrize("lives, outcome", [(3600, "miss"), (None, "semantic")])
def test_semantic_cache_only_keeps_answers_that_do_not_expire(lives, outcome):
    client = TestClient(create_app(Speaker(lives), semantic=SemanticCache(threshold=0.7)))
    ask(client, False)
    reworded = [{"role": "user", "content": "Say hello to the whole world!!"}]
    assert ask(client, False, messages=reworded)[0] == outcome


def test_an_abandoned_answer_is_billed_for_its_sound():
    acc = folded(response_to_chunks(spoken()))
    assert acc.generated_text() == "hello there world"
    assert acc.spoken_tokens() == 27  # 1.33 s at 20 a second
    assert folded(response_to_chunks({"choices": [{"message": {"content": "hi"}}]})).spoken_tokens() == 0


def test_a_stream_without_usage_is_billed_for_its_sound():
    ledger = SpendLedger()
    client = TestClient(create_app(Speaker(), ledger=ledger))
    ask(client, True)
    totals = client.get("/v1/usage").json()["totals"]
    assert totals["billed_output_tokens"] == 27 + 4  # the sound, and its transcript


def test_transcripts_are_compared_and_judged_like_text():
    assert response_text(spoken()) == "hello there world"
    assert default_accept(spoken())
    assert not default_accept(spoken(transcript=" "))

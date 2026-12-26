"""Sound sent to a model: its length, its tokens, and which replica hears it."""

import asyncio
import base64
import struct

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.audio import Base64Bytes, audio_seconds
from posteriorcache.gateway.backends import MockBackend, prompt_text, prompt_tokens
from posteriorcache.gateway.media import part_tokens
from posteriorcache.gateway.router import ReplicaRouter


def b64(data):
    return base64.b64encode(data).decode()


def wav(seconds, rate=8000, claims=None, before=b"", fill=0):
    """16-bit mono; ``claims`` is the size its data chunk says it has."""
    data = bytes([fill]) * int(seconds * rate * 2)
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
    size = len(data) if claims is None else claims
    return b"RIFF\0\0\0\0WAVE" + before + fmt + b"data" + struct.pack("<I", size) + data


def mp3(size, header=b"\xff\xfb\x50\xc0", frames=None, tag=0):
    """``size`` bytes of 64 kbit/s, 44.1 kHz mono, unless ``header`` differs."""
    info = b"\0" * 17 + b"Xing\0\0\0\1" + struct.pack(">I", frames) if frames else b""
    out = (header + info).ljust(size, b"\0")
    if tag:
        length = bytes(tag >> s & 0x7F for s in (21, 14, 7, 0))
        out = b"ID3\x04\0\0" + length + b"\xff\xfb\x90" * (tag // 3) + b"\0" * (tag % 3) + out
    return out


def flac(seconds, rate=44_100):
    layout = rate << 44 | 15 << 36 | seconds * rate
    return b"fLaC\0\0\0\x22" + b"\0" * 10 + layout.to_bytes(8, "big") + b"\0" * 16


def clip(data, kind="wav"):
    return {"type": "input_audio", "input_audio": {"data": b64(data), "format": kind}}


def ask(question, *parts):
    content = [*parts, {"type": "text", "text": question}]
    return {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": content}]}


@pytest.mark.parametrize("size", range(7))
def test_parts_of_base64_read_like_the_whole(size):
    raw = bytes(range(size))
    data = Base64Bytes("data:," + b64(raw), 6)
    assert data.size == size
    for i in range(size + 1):
        for n in range(size + 1):
            assert data.read(i, n) == raw[i : i + n]


@pytest.mark.parametrize("data, kind, seconds", [
    (wav(2.5), "wav", 2.5),
    (wav(2.5), None, 2.5),  # recognised without being told
    (wav(2.5, before=b"LIST\x03\0\0\0abc\0"), "wav", 2.5),
    (wav(2.5, claims=0xFFFFFFFF), "wav", 2.5),  # written to a pipe
    (wav(2.5, claims=0), "wav", 2.5),
    (mp3(16_000), "mp3", 2.0),
    (mp3(16_000, tag=200_000), "mp3", 2.0),  # cover art first
    (mp3(16_000, frames=441), "mp3", 441 * 1152 / 44_100),  # varying bit rate
    (mp3(16_000, header=b"\xff\xf3\x48\xc4"), "mp3", 4.0),  # MPEG 2, 32 kbit/s
    (flac(3), "flac", 3.0),
    (b"\0" * 48_000, "pcm16", 1.0),
    (b"OggS" + b"\0" * 15_996, "ogg", 2.0),  # guessed from the size
    (b"RIFF\0\0\0\0WAVEfmt ", "wav", 16 / 8000),
    (b"\xff" * 8000, "mp3", 1.0),
    (b"", "wav", 0.0),
])
def test_length_from_the_header(data, kind, seconds):
    assert audio_seconds(b64(data), kind) == pytest.approx(seconds)


def test_audio_part_tokens():
    url = "data:audio/wav;base64," + b64(wav(4))
    assert part_tokens(clip(wav(4))) == 50
    assert part_tokens({"type": "audio_url", "audio_url": {"url": url}}) == 50
    assert part_tokens({"type": "audio_url", "audio_url": {"url": "https://x/y.mp3"}}) == 375
    assert part_tokens(clip(b"")) == 1
    for broken in (None, {}, {"data": 3}):
        assert part_tokens({"type": "input_audio", "input_audio": broken}) == 375
    assert part_tokens({"type": "input_audio", "input_audio": {"data": "%%%", "format": "wav"}}) >= 1


def test_quote_counts_the_recording():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    counts = [
        client.post("/v1/chat/completions/quote", json=body).json()["prompt_tokens"]
        for body in (ask("what is said?"), ask("what is said?", clip(wav(60))))
    ]
    assert counts[1] - counts[0] == pytest.approx(750, abs=1)  # and the space between the parts


def test_cache_aware_routing_keeps_a_recording_on_one_replica():
    backends = [MockBackend(time_scale=0, prefix_cache_blocks=10_000) for _ in range(3)]
    router = ReplicaRouter(backends, policy="cache_aware")
    clips = [clip(wav(30, fill=i)) for i in range(3)]

    async def go():
        for round_ in range(5):
            for c in clips:
                await router.complete(ask(f"question {round_}", c))

    asyncio.run(go())
    assert [b.calls for b in backends] == [5, 5, 5]


def test_an_earlier_spoken_answer_tells_prompts_apart():
    def body(audio_id):
        turn = {"role": "assistant", "content": None, "audio": {"id": audio_id}}
        return {"messages": [{"role": "user", "content": "hi"}, turn, {"role": "user", "content": "more"}]}

    assert prompt_text(body("audio_1")) == prompt_text(body("audio_1")) != prompt_text(body("audio_2"))
    assert prompt_tokens(body("audio_1")) < 20  # only its id is known here


def test_responses_api_takes_a_recording():
    seen = []

    class Upstream(MockBackend):
        async def complete(self, body):
            seen.append(body)
            return await super().complete(body)

    client = TestClient(create_app(Upstream(time_scale=0)))
    part = clip(wav(1))
    content = [part, {"type": "input_text", "text": "what is said?"}]
    reply = client.post("/v1/responses", json={"model": "m", "input": [{"role": "user", "content": content}]})
    assert reply.status_code == 200
    assert seen[0]["messages"][-1]["content"][0] == part
    content[0] = {"type": "input_audio", "input_audio": "junk"}
    reply = client.post("/v1/responses", json={"model": "m", "input": [{"role": "user", "content": content}]})
    assert reply.status_code == 400

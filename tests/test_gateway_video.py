"""Video sent to a model: its length and size, its tokens, and which replica
watches it."""

import asyncio
import base64
import struct

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, prompt_text
from posteriorcache.gateway.media import part_tokens
from posteriorcache.gateway.router import ReplicaRouter
from posteriorcache.gateway.video import MAX_VIDEO_TOKENS, video_info, video_tokens

GUESS = (1280, 720)


def b64(data):
    return base64.b64encode(data).decode()


def box(kind, *parts, large=False):
    body = b"".join(parts)
    if large:
        return struct.pack(">I4sQ", 1, kind, len(body) + 16) + body
    return struct.pack(">I4s", len(body) + 8, kind) + body


def mvhd(seconds, long=False):
    if long:
        return box(b"mvhd", b"\1" + b"\0" * 19, struct.pack(">IQ", 600, seconds * 600))
    return box(b"mvhd", b"\0" * 12, struct.pack(">II", 600, int(seconds * 600)))


def track(width, height, long=False):
    head = b"\1" + b"\0" * 87 if long else b"\0" * 76
    return box(b"trak", box(b"tkhd", head, struct.pack(">II", width << 16, height << 16)), box(b"mdia", b"\0" * 9))


def mp4(seconds=10, width=640, height=360, fill=0):
    """The index after the frames, as most cameras write it."""
    frames = box(b"mdat", bytes([fill]) * 5000)
    return box(b"ftyp", b"isom") + frames + box(b"moov", mvhd(seconds), track(0, 0), track(width, height))


def element(kind, *parts, unknown=False):
    body = b"".join(parts)
    size = b"\x01" + b"\xff" * 7 if unknown else (1 << 56 | len(body)).to_bytes(8, "big")
    return bytes.fromhex(kind) + size + body


def webm(duration=None, scale=1_000_000, width=640, height=360, live=False):
    info = [element("2ad7b1", scale.to_bytes(4, "big"))]
    if duration is not None:
        info.append(element("4489", struct.pack(">d", duration)))
    size = [element("b0", width.to_bytes(2, "big")), element("ba", height.to_bytes(2, "big"))]
    tracks = element("1654ae6b", element("ae", element("83", b"\2")), element("ae", element("e0", *size)))
    cluster = element("1f43b675", b"\0" * 5000, unknown=live)
    parts = [element("1549a966", *info), tracks, cluster]
    return element("1a45dfa3", b"\x42\x86\x81\x01") + element("18538067", *parts, unknown=live)


def clip(data, kind="video/mp4"):
    return {"type": "video_url", "video_url": {"url": f"data:{kind};base64,{b64(data)}"}}


def ask(question, *parts):
    content = [*parts, {"type": "text", "text": question}]
    return {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": content}]}


def guessed(data):
    return pytest.approx(len(data) / 250_000)


@pytest.mark.parametrize("data, seconds, size", [
    (mp4(), 10, (640, 360)),
    (mp4(2.5), 2.5, (640, 360)),
    (box(b"moov", mvhd(7200, long=True), track(1920, 1080, long=True)), 7200, (1920, 1080)),
    (box(b"mdat", b"\0" * 99, large=True) + box(b"moov", mvhd(3), track(64, 64)), 3, (64, 64)),
    (box(b"moov", track(320, 240), track(64, 64), mvhd(3)), 3, (320, 240)),  # with a cover picture
    (box(b"moov", mvhd(0), box(b"mvex", box(b"mehd", b"\0" * 4, struct.pack(">I", 5400)))), 9, GUESS),
    (webm(8000.0), 8, (640, 360)),
    (webm(8000.0, live=True), 8, (640, 360)),
    (webm(800.0, scale=10_000_000), 8, (640, 360)),
], ids=["mp4", "fraction", "64-bit", "large-frames", "cover", "fragments", "webm", "webm-live", "scale"])
def test_length_and_size_from_the_index(data, seconds, size):
    assert video_info(b64(data)) == (pytest.approx(seconds), size)


@pytest.mark.parametrize("data, size", [
    (webm(live=True), (640, 360)),  # a browser's recording
    (webm(float("nan")), (640, 360)),
    (box(b"moov", mvhd(0), track(640, 360)) + box(b"moof", b"\0" * 900), (640, 360)),
    (box(b"moov", box(b"mvhd", b"\0" * 12, struct.pack(">I", 600), b"\xff" * 4)), GUESS),
    (b"RIFF\0\0\0\0AVI " + b"\0" * 5000, GUESS),
    (mp4()[:-240], GUESS),  # cut off before the length
    (b"\x1aE\xdf\xa3", GUESS),
    (struct.pack(">I4s", 2, b"free") * 9, GUESS),  # a box smaller than its own header
    (b"", GUESS),
], ids=["browser", "nan", "fragments", "unknown", "avi", "cut-off", "bare", "tiny-boxes", "empty"])
def test_length_guessed_from_the_file_size(data, size):
    assert video_info(b64(data)) == (guessed(data), size)


def test_an_endless_index_is_given_up_on():
    data = struct.pack(">I4s", 8, b"free") * 50_000 + mp4()
    assert video_info(b64(data)) == (guessed(data), GUESS)


def test_tokens_follow_length_and_size():
    assert video_tokens(10, (640, 352)) == 10 * 20 * 11  # 20 frames, in pairs
    assert video_tokens(0.1, (640, 352)) == 2 * 20 * 11  # never fewer than 4 frames
    assert video_tokens(3600, (1920, 1080)) == video_tokens(float("inf"), GUESS) == MAX_VIDEO_TOKENS
    assert video_tokens(10, (8, 8)) == 10


def test_video_part_tokens():
    known = part_tokens(clip(mp4()))
    assert known == video_tokens(10, (640, 360)) == part_tokens(clip(webm(10_000.0), "video/webm"))
    assert part_tokens({"type": "video_url", "video_url": clip(mp4())["video_url"]["url"]}) == known
    unseen = video_tokens(30, GUESS)
    for video in ({"url": "https://x/y.mp4"}, None, {}, {"url": 3}, "data:video/mp4,abc"):
        assert part_tokens({"type": "video_url", "video_url": video}) == unseen
    assert part_tokens({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,%%%%%"}}) >= 1


def test_a_video_sent_as_pictures():
    jpeg = b64(b"\xff\xd8\xff\xc0\0\x11\x08" + struct.pack(">HH", 352, 640) + b"\0" * 20)

    def frames(n, picture=jpeg):
        url = "data:video/jpeg;base64," + ",".join([picture] * n)
        return part_tokens({"type": "video_url", "video_url": {"url": url}})

    assert [frames(n) for n in (1, 8, 9)] == [220, 4 * 220, 5 * 220]
    assert frames(32) == frames(500)  # vLLM reads no more
    assert frames(2, "junk") == 40 * 22


def test_quote_counts_the_video():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    counts = [
        client.post("/v1/chat/completions/quote", json=body).json()["prompt_tokens"]
        for body in (ask("what happens?"), ask("what happens?", clip(mp4())))
    ]
    assert counts[1] - counts[0] == pytest.approx(video_tokens(10, (640, 360)), abs=1)


def test_cache_aware_routing_keeps_a_video_on_one_replica():
    backends = [MockBackend(time_scale=0, prefix_cache_blocks=100_000) for _ in range(3)]
    router = ReplicaRouter(backends, policy="cache_aware")
    clips = [clip(mp4(fill=i)) for i in range(3)]

    async def go():
        for round_ in range(5):
            for c in clips:
                await router.complete(ask(f"question {round_}", c))

    asyncio.run(go())
    assert [b.calls for b in backends] == [5, 5, 5]


class RemembersMedia(MockBackend):
    """Like vLLM: a part may leave its media out if this server has had it
    under the same ``uuid``."""

    def __init__(self):
        super().__init__(time_scale=0)
        self.seen = set()

    async def complete(self, body):
        for message in body["messages"]:
            for part in message["content"] if isinstance(message["content"], list) else ():
                if "uuid" in part:
                    if part[part["type"]] is None:
                        assert part["uuid"] in self.seen, "media not known here"
                    self.seen.add(part["uuid"])
        return await super().complete(body)


@pytest.mark.parametrize("part", [
    clip(mp4()),
    {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
    {"type": "input_audio", "input_audio": {"data": b64(b"\0" * 96_000), "format": "pcm16"}},
], ids=["video", "image", "sound"])
def test_a_later_turn_that_only_names_its_media_reaches_the_server_that_has_it(part):
    servers = [RemembersMedia() for _ in range(3)]
    router = ReplicaRouter(servers, policy="cache_aware")

    async def go():
        for i in range(6):
            body = ask("what is this?", {**part, "uuid": f"item-{i}"})
            answer = (await router.complete(body))["choices"][0]["message"]
            again = ask("what is this?", {"type": part["type"], part["type"]: None, "uuid": f"item-{i}"})
            again["messages"] += [answer, {"role": "user", "content": "and why?"}]
            await router.complete(again)

    asyncio.run(go())
    assert all(s.seen for s in servers)  # and they still share the work


def test_named_media_are_told_apart():
    def text(**part):
        return prompt_text(ask("q", {**clip(mp4()), **part}))

    assert text(uuid="a") == text(uuid="a", video_url=None) != text(uuid="b")
    assert text(uuid=3) == text(uuid=3) != text(uuid=4)  # not a name: compared as a whole
    assert text(uuid="a") != text(uuid="a", type="image_url")

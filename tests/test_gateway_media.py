"""Images in token estimates and in cache-aware routing."""

import asyncio
import base64

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, prompt_text, prompt_tokens
from posteriorcache.gateway.media import (
    HEADER_BYTES,
    MAX_IMAGE_TOKENS,
    image_size,
    part_tokens,
    stand_in,
)
from posteriorcache.gateway.router import ReplicaRouter

# The first bytes of 300x170 images written by Pillow.
FILES = {
    "png": "iVBORw0KGgoAAAANSUhEUgAAASwAAACqCAIAAACYgeVTAAAB70lEQQ==",
    "gif": "R0lGODdhLAGqAIEAAP8AAAAAAAAAAAAAACwAAAAALAGqAEAI/wABCA==",
    "webp lossy": "UklGRrIAAABXRUJQVlA4IKYAAADwDgCdASosAaoAPm02mUmkIyKhIA==",
    "webp lossless": "UklGRiQAAABXRUJQVlA4TBcAAAAvK0EqAAcQ/Y/+BwQkif//UxH9Tw==",
    "webp extended": "UklGRuAAAABXRUJQVlA4WAoAAAAIAAAAKwEAqQAAVlA4IKYAAADwDg==",
}


def png(width, height, fill=b""):
    size = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + size + b"\x08\x02\0\0\0" + b"\0" * 4 + fill


def jpeg(width, height, before=b""):
    """A JPEG up to its frame header, with ``before`` in a profile segment."""
    profile = b"\xff\xe2" + (len(before) + 2).to_bytes(2, "big") + before
    size = height.to_bytes(2, "big") + width.to_bytes(2, "big")
    return b"\xff\xd8" + profile + b"\xff\xc2\0\x11\x08" + size + b"\x03" + b"\0" * 9


def image(data, **extra):
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": url, **extra}}


def ask(question, *parts):
    content = [*parts, {"type": "text", "text": question}]
    return {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": content}]}


@pytest.mark.parametrize("name", FILES)
def test_image_size_from_the_header(name):
    assert image_size(base64.b64decode(FILES[name])) == (300, 170)


def test_jpeg_size_is_found_behind_a_colour_profile():
    assert image_size(jpeg(300, 170, before=b"\xff\xc0" * 30_000)) == (300, 170)


@pytest.mark.parametrize("data", [
    b"", b"\xff\xd8", b"\xff\xd8\xff\xe0\0\0" * 9, png(0, 10), png(5, 5)[:20], b"RIFF....WEBP" + b"?" * 30, b"x" * 99,
])
def test_unreadable_images_have_no_size(data):
    assert image_size(data) is None


@pytest.mark.parametrize("part, tokens", [
    (image(png(280, 280)), 100),
    (image(png(281, 280)), 110),  # a started patch counts
    (image(png(1, 1)), 1),
    (image(png(8000, 6000)), MAX_IMAGE_TOKENS),
    (image(png(1024, 512), detail="low"), 19 * 10),
    (image(png(280, 280, fill=b"\0" * 2 * HEADER_BYTES)), 100),  # only its start is read
    (image(b"not an image"), 37 * 37),
    ({"type": "image_url", "image_url": {"url": "https://x/y.png"}}, 37 * 37),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,%%%"}}, 37 * 37),
    ({"type": "image_url", "image_url": None}, 37 * 37),
    ({"type": "input_audio", "input_audio": {"data": "AAAA"}}, 0),
    ({"type": "text", "text": "hi"}, 0),
    ("junk", 0),
])
def test_part_tokens(part, tokens):
    assert part_tokens(part) == tokens


def test_prompt_tokens_add_images_to_the_text():
    assert prompt_tokens(ask("what is it?", image(png(280, 280)))) == prompt_tokens(ask("what is it?")) + 100


def test_stand_in_is_unique_and_as_long_as_the_image():
    a, b = image(png(280, 280, b"a")), image(png(280, 280, b"b"))
    assert len(stand_in(a)) == 400 and stand_in(a) == stand_in(dict(a)) != stand_in(b)
    audio = {"type": "input_audio", "input_audio": {"data": "AAAA"}}
    assert stand_in(audio) in prompt_text(ask("hi", audio))


def test_count_tokens_and_quote_include_images():
    data = base64.b64encode(png(280, 280)).decode()
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    question = {"type": "text", "text": "what is it?"}
    client = TestClient(create_app(MockBackend(time_scale=0)))
    counts = [
        client.post("/v1/messages/count_tokens", json={
            "model": "m", "messages": [{"role": "user", "content": content}],
        }).json()["input_tokens"]
        for content in ([question], [block, question])
    ]
    assert counts[1] - counts[0] == 100
    quote = client.post("/v1/chat/completions/quote", json=ask("what is it?", image(png(280, 280))))
    assert quote.json()["prompt_tokens"] == counts[1]


def test_cache_aware_routing_keeps_an_image_on_one_replica():
    backends = [MockBackend(time_scale=0, prefix_cache_blocks=10_000) for _ in range(3)]
    router = ReplicaRouter(backends, policy="cache_aware")
    images = [image(png(560, 560, bytes([i]))) for i in range(3)]

    async def go():
        for round_ in range(5):
            for img in images:
                await router.complete(ask(f"question {round_}", img))

    asyncio.run(go())
    assert [b.calls for b in backends] == [5, 5, 5]
    # Each image (400 tokens) is prefilled once; every later question reuses it.
    assert sum(b.prefix_tokens_reused for b in backends) >= 12 * 380

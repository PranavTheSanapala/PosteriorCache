"""Images, sound, video and PDFs in chat requests: what they cost in tokens, and telling
them apart.

Token counts are estimates, like the text ones. Current vision models charge
one token per 28x28 patch (Claude, Qwen2.5-VL) or 32x32 patch (Qwen3-VL,
OpenAI), and shrink large images first. We count 28x28 patches up to the limit
of Claude's high-resolution tier. The size is read from the image's own header,
so nothing is decoded and no image library is needed. An image given as a web
address is not fetched: it counts as one of ``UNKNOWN_SIZE``.

A PDF is charged per page, for its text and for a picture of it. A page of
text takes 1,500 to 3,000 tokens and its picture up to 1,568 on Claude; we
count the middle and the maximum. One whose pages cannot be counted (sent by
id, encrypted) counts as a single page. Sound is charged by the second, see
audio.py, and video by the frames a model looks at, see video.py.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import struct
from typing import Any

from .audio import data_url, heard_tokens
from .pdf import page_count
from .video import (
    MAX_SENT_FRAMES,
    UNKNOWN_SECONDS,
    frame_tokens,
    video_info,
    video_tokens,
)
from .video import UNKNOWN_SIZE as UNKNOWN_VIDEO_SIZE

PATCH = 28
PAGE_TOKENS = 2_250 + 1_568
MAX_IMAGE_TOKENS = 4_784
LOW_DETAIL_SIDE = 512  # ``detail: low`` shrinks an image to fit this square
UNKNOWN_SIZE = (1024, 1024)
NAMED_TOKENS = 1_024  # what a part with a ``uuid`` weighs in cache-aware routing
HEADER_BYTES = 256 * 1024  # JPEGs may hold a preview and a colour profile first

# The text of a tool result that has none.
IMAGES_BELOW = "[image, shown below]"
FILES_BELOW = "[file, shown below]"


def split_tool_output(call_id: Any, parts: list[dict]) -> tuple[str, list[dict]]:
    """What a tool returned, as the text of its tool message, which holds
    nothing else in the chat API, and the user message parts that show its
    images and files. With several calls in one turn, only the label on those
    says whose they are."""
    text = "\n".join(p["text"] for p in parts if p["type"] == "text")
    media = [p for p in parts if p["type"] != "text"]
    if not media:
        return text, []
    images = all(p["type"] == "image_url" for p in media)
    label = {"type": "text", "text": f"[returned by tool call {call_id}]"}
    return text or (IMAGES_BELOW if images else FILES_BELOW), [label, *media]


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    i = 2
    while i + 9 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xFF:  # padding
            i += 1
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        else:
            i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    kind = data[12:16]
    if kind == b"VP8X":
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
    if kind == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return 1 + (bits & 0x3FFF), 1 + (bits >> 14 & 0x3FFF)
    if kind == b"VP8 ":
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return None


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the start of a PNG, JPEG, GIF or WebP file, or
    None if it is something else or broken."""
    size = None
    if data[:2] == b"\xff\xd8":
        size = _jpeg_size(data)
    elif len(data) >= 30:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            size = struct.unpack(">II", data[16:24])
        elif data[:4] == b"GIF8":
            size = struct.unpack("<HH", data[6:10])
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            size = _webp_size(data)
    return size if size and min(size) > 0 else None


def _data_url_size(url: str) -> tuple[int, int] | None:
    inline = data_url(url)
    if not inline:
        return None
    start = inline[1]
    # whole groups of four characters, so that a cut-off file still decodes
    chars = min(len(url) - start, HEADER_BYTES // 3 * 4) // 4 * 4
    try:
        return image_size(base64.b64decode(url[start : start + chars]))
    except (binascii.Error, ValueError):
        return None


def _file_tokens(file: Any) -> int:
    data = file.get("file_data") if isinstance(file, dict) else None
    pages = 0
    if isinstance(data, str):
        try:
            pages = page_count(base64.b64decode(data.rpartition(",")[2]))
        except (binascii.Error, ValueError):
            pass
    return max(1, pages) * PAGE_TOKENS


def _video_tokens(video: Any) -> int:
    url = video.get("url") if isinstance(video, dict) else video
    inline = data_url(url)
    if not inline:
        return video_tokens(UNKNOWN_SECONDS, UNKNOWN_VIDEO_SIZE)
    kind, start = inline
    if kind == "video/jpeg":  # vLLM: the frames as pictures, separated by commas
        frames = min(url.count(",", start) + 1, MAX_SENT_FRAMES)
        first = url[: url.find(",", start) if frames > 1 else len(url)]
        return frame_tokens(frames, _data_url_size(first) or UNKNOWN_VIDEO_SIZE)
    return video_tokens(*video_info(url, start))


def part_tokens(part: Any) -> int:
    """Estimated input tokens of a content part that is an image, a sound, a
    video or a file, 0 for any other (text is counted elsewhere)."""
    kind = part.get("type") if isinstance(part, dict) else None
    if kind == "file":
        return _file_tokens(part.get("file"))
    if kind in ("input_audio", "audio_url"):
        return heard_tokens(part)
    if kind == "video_url":
        return _video_tokens(part.get("video_url"))
    if kind != "image_url":
        return 0
    image = part.get("image_url")
    if not isinstance(image, dict):
        image = {"url": image}
    url = image.get("url")
    width, height = (isinstance(url, str) and _data_url_size(url)) or UNKNOWN_SIZE
    if image.get("detail") == "low":
        shrink = min(1.0, LOW_DETAIL_SIDE / max(width, height))
        width, height = max(1, int(width * shrink)), max(1, int(height * shrink))
    return min(-(-width // PATCH) * -(-height // PATCH), MAX_IMAGE_TOKENS)


def media_tokens(messages: Any) -> int:
    """Estimated input tokens of the images, sounds, videos and files in a conversation."""
    return sum(
        part_tokens(part)
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
    )


def is_text(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type", "text") == "text"


def part_digest(part: Any) -> str:
    """Identifies an image, sound, video or file by its content."""
    h = hashlib.blake2b(digest_size=16)
    kind = part.get("type") if isinstance(part, dict) else None
    holder = part.get(kind) if isinstance(kind, str) else None
    if isinstance(holder, dict):
        holder = dict(holder)
        for name in ("url", "data", "file_data"):  # often megabytes: hash it as it is
            if isinstance(holder.get(name), str):
                h.update(holder.pop(name).encode())
        part = {**part, kind: holder}
    h.update(json.dumps(part, sort_keys=True).encode())
    return h.hexdigest()


def stand_in(part: Any) -> str:
    """Text to stand for an image, sound, video or file where prompts are
    compared by their text: unique to its content, and as long as text of its
    token count, so that a shared image weighs as much as the prefill it saves.

    vLLM lets a client name a part with a ``uuid`` and leave the media out from
    then on. Only the server that got the media can answer that, so a named
    part is told apart by its name alone, with or without its media, and always
    has the same length."""
    name = part.get("uuid") if isinstance(part, dict) else None
    if isinstance(name, str) and name:
        digest = part_digest({"type": part.get("type"), "uuid": name})
        chars = 4 * NAMED_TOKENS
    else:
        digest = part_digest(part)
        chars = max(len(digest), 4 * part_tokens(part))
    return (digest * (chars // len(digest) + 1))[:chars]

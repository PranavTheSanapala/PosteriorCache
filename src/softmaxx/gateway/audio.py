"""Sound in chat requests and replies: how long it is, and what it costs.

Audio models charge by the second. Qwen3-Omni hears 12.5 tokens a second and
OpenAI's models 10; we count 12.5. OpenAI's models speak 20 tokens a second.
The length is read from the file's own headers, so nothing is decoded and no
audio library is needed: WAV, MP3 and FLAC say it, and for anything else it is
guessed from the file's size.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
import time
from typing import Any

HEARD_PER_SECOND = 12.5
SPOKEN_PER_SECOND = 20
UNKNOWN_SECONDS = 30.0  # a clip given as a web address, which is not fetched
PCM_BYTES_PER_SECOND = 24_000 * 2  # ``pcm16``: 24 kHz, one channel
OTHER_BYTES_PER_SECOND = 64_000 // 8  # a usual rate for compressed speech
SEARCH_BYTES = 64 * 1024  # how far to look for a header
REPLAY_CHARS = 32_000  # of base64 in one replayed chunk, half a second of pcm16


class Base64Bytes:
    """Reads parts of a base64 text without decoding all of it: recordings
    are megabytes, their headers a few bytes. Raises ``ValueError`` if the part
    asked for is not base64."""

    def __init__(self, text: str, start: int = 0):
        self.text, self.start = text, start
        end = len(text) - 2
        padding = text.count("=", max(start, end))
        self.size = max(0, (len(text) - start) * 3 // 4 - padding)

    def read(self, offset: int, n: int) -> bytes:
        first = offset // 3
        last = -(-(offset + n) // 3)
        chars = self.text[self.start + first * 4 : self.start + last * 4]
        try:
            data = base64.b64decode(chars[: len(chars) // 4 * 4])
        except binascii.Error as e:
            raise ValueError(str(e)) from None
        return data[offset - first * 3 :][:n]


def data_url(url: Any) -> tuple[str, int] | None:
    """The type of the file inside a base64 ``data:`` address and where its
    base64 starts, or None if ``url`` is anything else."""
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    head, comma, _ = url[:200].partition(",")
    if not (comma and head.endswith(";base64")):
        return None
    return head[len("data:") :].partition(";")[0].lower(), len(head) + 1


def _wav_seconds(data: Base64Bytes) -> float | None:
    offset, rate = 12, 0
    while offset < SEARCH_BYTES:
        head = data.read(offset, 8)
        if len(head) < 8:
            return None
        size = int.from_bytes(head[4:], "little")
        if head[:4] == b"fmt ":
            rate = int.from_bytes(data.read(offset + 16, 4), "little")
        elif head[:4] == b"data":
            # a file written while recording may claim any size, or none
            left = data.size - offset - 8
            return min(size or left, left) / rate if rate else None
        offset += 8 + size + size % 2
    return None


# kbit/s by header value, for MPEG 1 and for MPEG 2 / 2.5, layer III.
_MP3_KBITS = (
    (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
)
_MP3_HERTZ = (44_100, 48_000, 32_000)


def _mp3_seconds(data: Base64Bytes) -> float | None:
    start, head = 0, data.read(0, 10)
    if head[:3] == b"ID3" and len(head) == 10:  # tags, often with cover art, come first
        size = 0
        for byte in head[6:10]:
            size = size << 7 | byte & 0x7F
        start = 10 + size
    window = data.read(start, 4096)
    for i in range(len(window) - 3):
        if window[i] != 0xFF or window[i + 1] & 0xE6 != 0xE2:  # sync, layer III
            continue
        version = window[i + 1] >> 3 & 3  # 3 is MPEG 1, 2 is MPEG 2, 0 is MPEG 2.5
        bits, hertz = window[i + 2] >> 4, window[i + 2] >> 2 & 3
        if version == 1 or bits in (0, 15) or hertz == 3:
            continue
        rate = _MP3_HERTZ[hertz] // {3: 1, 2: 2, 0: 4}[version]
        mono = window[i + 3] >> 6 == 3
        # A file of varying bit rate says how many frames it has.
        side = (17 if mono else 32) if version == 3 else (9 if mono else 17)
        info = window[i + 4 + side :][:12]
        if info[:4] in (b"Xing", b"Info") and len(info) == 12 and info[7] & 1:
            return int.from_bytes(info[8:12], "big") * (1152 if version == 3 else 576) / rate
        kbits = _MP3_KBITS[version != 3][bits]
        return (data.size - start - i) / (kbits * 125)
    return None


def _flac_seconds(data: Base64Bytes) -> float | None:
    info = data.read(18, 8)  # 20 bits of rate, 8 of layout, 36 of samples
    if len(info) < 8:
        return None
    value = int.from_bytes(info, "big")
    rate, samples = value >> 44, value & (1 << 36) - 1
    return samples / rate if rate and samples else None


def audio_seconds(text: str, kind: str | None = None, start: int = 0) -> float:
    """Length of the audio file in ``text``, base64 from ``start`` on.
    ``kind`` is the format it is said to have; only ``pcm16``, which has no
    header, needs it."""
    data = Base64Bytes(text, start)
    seconds = None
    try:
        head = data.read(0, 12)
        if head[:4] == b"RIFF" and head[8:] == b"WAVE":
            seconds = _wav_seconds(data)
        elif kind in ("pcm16", "pcm"):
            seconds = data.size / PCM_BYTES_PER_SECOND
        elif head[:4] == b"fLaC":
            seconds = _flac_seconds(data)
        elif head[:3] == b"ID3" or kind in ("mp3", "mpeg"):
            seconds = _mp3_seconds(data)
    except ValueError:
        pass
    return data.size / OTHER_BYTES_PER_SECOND if seconds is None else max(0.0, seconds)


def heard_tokens(part: dict) -> int:
    """Estimated input tokens of an ``input_audio`` part (OpenAI) or an
    ``audio_url`` part (vLLM)."""
    seconds = UNKNOWN_SECONDS
    if part.get("type") == "input_audio":
        clip = part.get("input_audio")
        if isinstance(clip, dict) and isinstance(clip.get("data"), str):
            seconds = audio_seconds(clip["data"], clip.get("format"))
    else:
        clip = part.get("audio_url")
        url = clip.get("url") if isinstance(clip, dict) else clip
        inline = data_url(url)
        if inline:
            kind, start = inline
            seconds = audio_seconds(url, kind.rpartition("/")[2], start)
    return max(1, math.ceil(seconds * HEARD_PER_SECOND))


def join_base64(pieces: list[str]) -> str:
    """One base64 text for the bytes of several. A server may encode every
    piece on its own, and padding in the middle would end the sound there."""
    text = "".join(pieces)
    if "=" not in text.rstrip("="):
        return text
    try:
        parts = [base64.b64decode(p) for p in re.findall("[^=]+=*", text)]
    except binascii.Error:
        return text
    return base64.b64encode(b"".join(parts)).decode()


class SpokenAnswer:
    """The ``audio`` of a streamed answer so far: its sound and transcript come
    in pieces, its id and expiry date whole."""

    def __init__(self) -> None:
        self.fields: dict[str, Any] = {}
        self.data: list[str] = []
        self.transcript: list[str] = []

    def add(self, delta: dict[str, Any]) -> None:
        for k, v in delta.items():
            if k == "data" and isinstance(v, str):
                self.data.append(v)
            elif k == "transcript" and isinstance(v, str):
                self.transcript.append(v)
            elif v is not None:
                self.fields[k] = v

    def whole(self) -> dict[str, Any]:
        return {**self.fields, "data": join_base64(self.data), "transcript": "".join(self.transcript)}

    def tokens(self) -> int:
        """Estimated output tokens of the sound, without its transcript.
        Streamed sound is ``pcm16`` unless it says otherwise."""
        seconds = audio_seconds(join_base64(self.data), "pcm16")
        return math.ceil(seconds * SPOKEN_PER_SECOND)


def spoken_deltas(audio: dict[str, Any], words: list[str]) -> list[dict[str, Any]]:
    """``audio`` as a server streams it: the transcript in ``words``, then the
    sound, then the rest. Every piece names the answer it belongs to."""
    data = audio.get("data") or ""
    pieces = [{"transcript": w} for w in words]
    pieces += [{"data": data[i : i + REPLAY_CHARS]} for i in range(0, len(data), REPLAY_CHARS)]
    rest = {k: v for k, v in audio.items() if k not in ("id", "data", "transcript")}
    if rest or not pieces:
        pieces.append(rest)
    name = {"id": audio["id"]} if audio.get("id") else {}
    return [{**name, **piece} for piece in pieces]


def message_text(message: dict[str, Any]) -> str:
    """What an answer says, written or spoken."""
    audio = message.get("audio")
    spoken = audio.get("transcript") if isinstance(audio, dict) else None
    return message.get("content") or spoken or ""


def cache_lifetime(response: dict[str, Any]) -> float | None:
    """How many seconds a reply may be cached because of the sound in it, None
    if there is no limit. The model server forgets a spoken answer at its
    ``expires_at``, and refuses a conversation that refers to it from then on.
    Half the time that is left goes to the cache, so that whoever gets the
    answer last still has the other half to reply."""
    limits = []
    for choice in response.get("choices") or []:
        audio = (choice.get("message") or {}).get("audio")
        expires = audio.get("expires_at") if isinstance(audio, dict) else None
        if isinstance(expires, (int, float)) and expires > 0:
            limits.append(max(0.0, (expires - time.time()) / 2))
    return min(limits, default=None)

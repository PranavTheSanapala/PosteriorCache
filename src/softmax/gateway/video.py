"""Video in chat requests: how long and how large it is, and what it costs.

A video model looks at a sample of the frames. Qwen3-VL takes two a second,
merges each pair, and charges one token per 32x32 patch of a pair, up to a
budget for the whole video; we count like that. Length and size are read from
the file's own index, so nothing is decoded and no video library is needed.
MP4, MOV, WebM and Matroska files have one; for anything else, and for a
recording whose length was never filled in, the length is guessed from the
file's size.
"""

from __future__ import annotations

import struct

from .audio import Base64Bytes

FRAMES_PER_SECOND = 2
MIN_FRAMES, MAX_FRAMES = 4, 768
PATCH = 32
MAX_VIDEO_TOKENS = 12_288  # Qwen's advice: 24,576 patches, over pairs of frames
MAX_SENT_FRAMES = 32  # vLLM's limit for a video sent as separate pictures
UNKNOWN_SECONDS = 30.0  # a video given as a web address, which is not fetched
UNKNOWN_SIZE = (1280, 720)
BYTES_PER_SECOND = 2_000_000 // 8  # a usual rate for 720p
MAX_STEPS = 2_000  # entries of a file's index to look at, whatever it claims


def frame_tokens(frames: int, size: tuple[int, int]) -> int:
    """Estimated input tokens of ``frames`` pictures of a video."""
    width, height = size
    patches = max(1, round(width / PATCH)) * max(1, round(height / PATCH))
    return min(-(-frames // 2) * patches, MAX_VIDEO_TOKENS)


def video_tokens(seconds: float, size: tuple[int, int]) -> int:
    """Estimated input tokens of a video."""
    # bounded first: a file may claim a length no integer can hold
    frames = int(min(seconds * FRAMES_PER_SECOND, MAX_FRAMES))
    return frame_tokens(max(frames, MIN_FRAMES), size)


class _Found:
    """What a file's index says so far. A file may have several pictures,
    such as a cover: the largest one counts."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.width = self.height = 0

    def add_size(self, width: int, height: int) -> None:
        if width * height > self.width * self.height:
            self.width, self.height = width, height


def _read_mp4(data: Base64Bytes, found: _Found) -> None:
    offset, scale = 0, 0
    for _ in range(MAX_STEPS):
        head = data.read(offset, 16)
        if len(head) < 8:
            return
        size, kind, start = int.from_bytes(head[:4], "big"), head[4:8], offset + 8
        if size == 1:  # too large for four bytes, so given in the next eight
            size, start = int.from_bytes(head[8:16], "big"), offset + 16
        if kind in (b"moov", b"trak", b"mvex"):  # go on with what is inside
            offset = start
            continue
        if kind == b"moof" or size < start - offset:  # the frames, or the last box
            return
        long = data.read(start, 1) == b"\x01"  # 64-bit times
        if kind == b"mvhd":
            n = 12 if long else 8
            times = data.read(start + (20 if long else 12), n)
            if len(times) == n:
                scale, raw = int.from_bytes(times[:4], "big"), times[4:]
                if scale and raw.strip(b"\xff"):  # all ones: not known
                    found.seconds = int.from_bytes(raw, "big") / scale
        elif kind == b"mehd" and scale and not found.seconds:  # a file in fragments
            raw = data.read(start + 4, 8 if long else 4)
            found.seconds = int.from_bytes(raw, "big") / scale
        elif kind == b"tkhd":
            sides = data.read(start + (88 if long else 76), 8)
            if len(sides) == 8:
                width, height = struct.unpack(">II", sides)  # 16.16 fixed point
                found.add_size(width >> 16, height >> 16)
        offset += size


def _vint(data: bytes, keep_marker: bool) -> tuple[int, int]:
    """A Matroska number of variable length, and that length (0 if there is
    none). -1 stands for "unknown"."""
    n = 9 - data[0].bit_length() if data else 9
    if n > 8 or len(data) < n:
        return 0, 0
    value = int.from_bytes(data[:n], "big")
    if keep_marker:
        return value, n
    ones = (1 << 7 * n) - 1
    return (-1 if value & ones == ones else value & ones), n


_SEGMENT, _INFO, _TRACKS, _TRACK, _VIDEO = 0x18538067, 0x1549A966, 0x1654AE6B, 0xAE, 0xE0
_SCALE, _DURATION, _WIDTH, _HEIGHT, _CLUSTER = 0x2AD7B1, 0x4489, 0xB0, 0xBA, 0x1F43B675


def _read_matroska(data: Base64Bytes, found: _Found) -> None:
    offset, nanoseconds, duration, width = 0, 1_000_000, 0.0, 0
    for _ in range(MAX_STEPS):
        head = data.read(offset, 12)
        kind, n = _vint(head, True)
        size, m = _vint(head[n:], False)
        if not n or not m or kind == _CLUSTER:  # the frames
            break
        offset += n + m
        if kind in (_SEGMENT, _INFO, _TRACKS, _TRACK, _VIDEO):  # go on with what is inside
            continue
        if size < 0:
            break
        if kind in (_SCALE, _DURATION, _WIDTH, _HEIGHT) and size <= 8:
            raw = data.read(offset, size)
            if kind == _DURATION and len(raw) in (4, 8):
                duration = struct.unpack(">f" if len(raw) == 4 else ">d", raw)[0]
            elif kind == _SCALE:
                nanoseconds = int.from_bytes(raw, "big")
            elif kind == _WIDTH:
                width = int.from_bytes(raw, "big")
            elif kind == _HEIGHT:
                found.add_size(width, int.from_bytes(raw, "big"))
        offset += size
    if duration > 0:  # not for NaN either
        found.seconds = duration * nanoseconds / 1e9


def video_info(text: str, start: int = 0) -> tuple[float, tuple[int, int]]:
    """Length in seconds and (width, height) of the video file in ``text``,
    base64 from ``start`` on. What the file does not say is guessed."""
    data, found = Base64Bytes(text, start), _Found()
    try:
        if data.read(0, 4) == b"\x1aE\xdf\xa3":
            _read_matroska(data, found)
        else:
            _read_mp4(data, found)
    except ValueError:  # not base64
        pass
    size = (found.width, found.height) if found.width and found.height else UNKNOWN_SIZE
    return found.seconds or data.size / BYTES_PER_SECOND, size

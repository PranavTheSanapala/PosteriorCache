"""Run a Python module and write down, every half minute, where its memory is.

A process that grows has either more in it or more holes in it, and the size of the
process (RSS) cannot tell which. Python keeps objects of up to 512 bytes in pools of
its own. Everything larger, and the numbers of every numpy array however small, comes
from the C heap. That heap can give memory back only where no block is left, so a
few small blocks that live long keep a lot of free space resident.

    python benchmarks/heap_log.py heap.jsonl softmaxx.gateway --port 8080 ...

Each line has, in MB, ``rss``, ``python_used`` of ``python_held`` for the pools, and
``c_used``, ``c_free`` and ``c_mapped`` for the C heap. ``used`` that rises is a leak or a
table that fills; ``c_free`` that rises is holes. ``soak.py --heap`` starts the gateway
this way. Needs glibc 2.33 or later.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import runpy
import sys
import tempfile
import threading
import time

EVERY_S = 30
MB = 1024 * 1024


class MallInfo(ctypes.Structure):
    """glibc's ``struct mallinfo2``."""

    _fields_ = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


def pools() -> dict[str, float]:
    """What Python's own allocator holds and how much of it is in use. CPython
    only prints that, to stderr, so stderr goes to a file for a moment."""
    with tempfile.TemporaryFile() as tmp:
        stderr = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            sys._debugmallocstats()
        finally:
            os.dup2(stderr, 2)
            os.close(stderr)
        tmp.seek(0)
        text = tmp.read().decode()
    arenas, arena_bytes = re.search(r"(\d+) arenas \* (\d+) bytes/arena", text).groups()
    used = re.search(r"# bytes in allocated blocks\s*=\s*([\d,]+)", text).group(1)
    return {"python_held": int(arenas) * int(arena_bytes) / MB, "python_used": int(used.replace(",", "")) / MB}


def heap() -> dict[str, float]:
    libc = ctypes.CDLL(None)
    libc.mallinfo2.restype = MallInfo
    info = libc.mallinfo2()
    return {"c_used": info.uordblks / MB, "c_free": info.fordblks / MB, "c_mapped": info.hblkhd / MB}


def rss() -> float:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS")) / 1024


def look() -> dict[str, float]:
    return {k: round(v, 2) for k, v in ({"rss": rss()} | pools() | heap()).items()}


def log_to(path: str) -> None:
    start = time.monotonic()
    while True:
        time.sleep(EVERY_S)
        with open(path, "a") as f:
            f.write(json.dumps({"t": round(time.monotonic() - start), **look()}) + "\n")


if __name__ == "__main__":
    out, module = sys.argv[1:3]
    open(out, "w").close()
    threading.Thread(target=log_to, args=(out,), daemon=True).start()
    sys.path.pop(0)  # benchmarks/, which `python -m` would not have there either
    sys.argv = sys.argv[2:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)

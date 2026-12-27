"""How many pages a PDF has, near enough to estimate its tokens.

Nothing is parsed: page objects are recognised by their ``/Type /Page``, in
the file itself or in the compressed object streams that newer PDFs keep them
in. A file that was edited in place may count an edited page twice.
"""

from __future__ import annotations

import re
import zlib

PAGE = re.compile(rb"/Type\s*/Page(?![A-Za-z])")
OBJECT_STREAM = re.compile(rb"/Type\s*/ObjStm\b")
STREAM = re.compile(rb"stream\r?\n")
MAX_INFLATED = 32 * 1024 * 1024  # over a whole file, against zip bombs


def page_count(data: bytes) -> int:
    """Pages found in a PDF, 0 if none can be (broken or encrypted)."""
    pages = len(PAGE.findall(data))
    budget, at = MAX_INFLATED, 0
    while budget > 0 and (found := OBJECT_STREAM.search(data, at)):
        start = STREAM.search(data, found.end())
        at = data.find(b"endstream", start.end()) if start else -1
        if at < 0:
            break
        try:
            objects = zlib.decompressobj().decompress(data[start.end():at], budget)
        except zlib.error:
            continue
        budget -= len(objects)
        pages += len(PAGE.findall(objects))
    return pages

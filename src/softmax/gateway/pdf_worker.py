"""Reads one PDF from stdin and writes its text to stdout, as JSON.

:mod:`.pdf_text` runs this in a process of its own for every PDF, because PDFium
is C++ code reading a stranger's file: whatever a broken or hostile PDF does to
it (a crash, an endless loop, a runaway allocation) ends with this process, not
with the gateway.

The reply is ``{"pages": [text, ...]}`` or ``{"error": message for the client}``.
"""

from __future__ import annotations

import json
import sys

UNREADABLE = "the PDF is damaged or not a PDF"
LOCKED = "the PDF is protected by a password"
TOO_LONG = "the PDF holds more text than the gateway accepts"


def limit_memory(limit: int) -> None:
    try:
        import resource
    except ImportError:  # Windows has no such limit; the timeout still holds
        return
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (OSError, ValueError):  # macOS refuses
        pass


def read(data: bytes, max_chars: int) -> dict:
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError:
        locked = pdfium_c.FPDF_GetLastError() == pdfium_c.FPDF_ERR_PASSWORD
        return {"error": LOCKED if locked else UNREADABLE}
    pages, chars = [], 0
    for i in range(len(document)):
        try:
            page = document[i]
            text = page.get_textpage().get_text_bounded(errors="ignore")
            page.close()
        except pdfium.PdfiumError:
            text = ""  # one bad page; the others are still worth reading
        # PDFium marks a hyphen at a line's end with U+FFFE or U+0002
        text = text.replace("\r\n", "\n").replace("\ufffe", "-").replace("\x02", "-").replace("\0", "")
        pages.append(text.strip())
        chars += len(text)
        if chars > max_chars:
            return {"error": TOO_LONG}
    return {"pages": pages}


def main() -> None:
    max_chars, max_memory = map(int, sys.argv[1:])
    limit_memory(max_memory)
    try:
        reply = read(sys.stdin.buffer.read(), max_chars)
    except MemoryError:
        reply = {"error": "the PDF takes too much memory to read"}
    sys.stdout.write(json.dumps(reply))  # ASCII, whatever the locale


if __name__ == "__main__":
    main()

"""PDFs as text, for model servers that cannot read PDFs.

A PDF in a chat request is a ``file`` part, which few open model servers take.
:func:`read_pdfs` replaces it by the PDF's text in ``<document>`` tags, the form
the gateway gives every other document, so any server can answer about it.

Each PDF is read once (:mod:`.pdf_worker`, a short-lived process with a time and
a memory limit) and its text is kept, because a conversation about a PDF sends
the whole file again with every question.

Only text is read. Pictures, charts and scans are lost, and a PDF that has no
text at all is refused rather than sent as an empty document.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .documents import PDF_NAME, PDF_START, PDF_URL, document_parts, text_part
from .pdf_worker import UNREADABLE

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKER = (sys.executable, "-m", "softmaxx.gateway.pdf_worker")
# The worker reads untrusted files, so it does not get the gateway's API keys.
WORKER_ENV = ("PATH", "PYTHONPATH", "HOME", "LD_LIBRARY_PATH", "SYSTEMROOT", "TEMP", "TMPDIR")
NO_TEXT = "the PDF has no text in it (is it a scan?)"


class UnreadablePdf(ValueError):
    """The PDF's text cannot be had. The message is for the client."""


def available() -> bool:
    return find_spec("pypdfium2") is not None


def join_pages(pages: Sequence[str]) -> str:
    """Pages under their numbers, so that a question can name a page."""
    if not any(pages):
        raise UnreadablePdf(NO_TEXT)
    if len(pages) == 1:
        return pages[0]
    return "\n\n".join(
        f"[page {i}]\n{text}" if text else f"[page {i}: no text]" for i, text in enumerate(pages, 1)
    )


class PdfReader:
    """Text of PDFs, read at most ``workers`` at a time, each within
    ``timeout_s`` and ``max_memory`` bytes. The texts used last are kept, up to
    ``cache_chars`` characters and ``cache_texts`` PDFs in all: a few words cost
    hundreds of bytes to remember, which a limit on characters alone would not see."""

    def __init__(
        self,
        timeout_s: float = 20.0,
        workers: int = 2,
        max_chars: int = 8_000_000,
        max_memory: int = 1 << 30,
        cache_chars: int = 64_000_000,
        cache_texts: int = 5_000,
        command: Sequence[str] = WORKER,
    ) -> None:
        self.timeout_s, self.max_chars, self.max_memory = timeout_s, max_chars, max_memory
        self.cache_chars, self.cache_texts, self.command = cache_chars, cache_texts, tuple(command)
        self._slots = asyncio.Semaphore(workers)
        self._texts: OrderedDict[str, str] = OrderedDict()
        self._chars = 0
        self._reading: dict[str, asyncio.Task[str]] = {}
        self.read = self.reused = self.failed = 0
        self.seconds = 0.0

    async def text(self, data: str, namespace: str = "") -> str:
        """The text of a PDF given in base64. ``namespace`` keeps one tenant
        from telling, by the time it takes, what another one has sent."""
        key = f"{namespace}:{hashlib.blake2b(data.encode(), digest_size=16).hexdigest()}"
        if key in self._texts:
            self._texts.move_to_end(key)
            self.reused += 1
            return self._texts[key]
        task = self._reading.get(key)
        if task is None:
            # A task of its own: whoever asked first may leave, others wait too.
            task = self._reading[key] = asyncio.create_task(self._read(data))
            task.add_done_callback(lambda done: self._keep(key, done))
        else:
            self.reused += 1
        return await asyncio.shield(task)

    def _keep(self, key: str, done: asyncio.Task[str]) -> None:
        del self._reading[key]
        if done.cancelled() or done.exception() is not None:
            self.failed += 1
            return
        self.read += 1
        text = self._texts[key] = done.result()
        self._chars += len(text)
        while self._chars > self.cache_chars or len(self._texts) > self.cache_texts:
            self._chars -= len(self._texts.popitem(last=False)[1])

    async def _read(self, data: str) -> str:
        try:
            raw = await asyncio.to_thread(base64.b64decode, data)
        except (binascii.Error, ValueError):
            raise UnreadablePdf("the PDF is not valid base64") from None
        async with self._slots:
            start = time.perf_counter()
            try:
                reply = await self._run(raw)
            finally:
                self.seconds += time.perf_counter() - start
        if "error" in reply:
            raise UnreadablePdf(reply["error"])
        return join_pages(reply["pages"])

    async def _run(self, raw: bytes) -> dict[str, Any]:
        process = await asyncio.create_subprocess_exec(
            *self.command, str(self.max_chars), str(self.max_memory),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=PACKAGE_ROOT,
            env={k: os.environ[k] for k in WORKER_ENV if k in os.environ},
        )
        try:
            out, _ = await asyncio.wait_for(process.communicate(raw), self.timeout_s)
        except asyncio.TimeoutError:
            raise UnreadablePdf(f"the PDF took longer than {self.timeout_s:g} s to read") from None
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if process.returncode != 0:  # it crashed on this file
            raise UnreadablePdf(UNREADABLE)
        return json.loads(out)

    def stats(self) -> dict[str, Any]:
        return {
            "read": self.read,
            "reused": self.reused,
            "failed": self.failed,
            "seconds": round(self.seconds, 6),
            "cached": len(self._texts),
            "cached_chars": self._chars,
        }


def pdf_data(part: Any) -> str | None:
    """The base64 of a ``file`` part that is a PDF, else None."""
    file = part.get("file") if isinstance(part, dict) and part.get("type") == "file" else None
    data = file.get("file_data") if isinstance(file, dict) else None
    if not isinstance(data, str):
        return None
    if data.startswith(PDF_URL):
        return data[len(PDF_URL):]
    return data if data.startswith(PDF_START) else None


async def read_pdfs(body: dict[str, Any], reader: PdfReader, namespace: str = "") -> dict[str, Any]:
    """``body`` with its PDFs replaced by their text. It is not changed itself."""

    async def replaced(part: Any) -> list[Any]:
        data = pdf_data(part)
        if data is None:
            return [part]
        name = part["file"].get("filename")
        name = name if isinstance(name, str) and name else PDF_NAME
        try:
            text = await reader.text(data, namespace)
        except UnreadablePdf as exc:
            raise UnreadablePdf(f"{name}: {exc}") from None
        return document_parts([text_part(text)], None if name == PDF_NAME else name)

    messages = list(body["messages"])
    for i, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(pdf_data(p) is not None for p in content):
            parts = await asyncio.gather(*map(replaced, content))
            messages[i] = {**message, "content": [p for group in parts for p in group]}
    return {**body, "messages": messages}

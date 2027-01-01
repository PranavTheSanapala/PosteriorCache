"""Reading a PDF's text in a process of its own."""

import asyncio
import base64
import sys

import pytest
from pdf_files import LOCKED_PDF, make_pdf

from softmaxx.gateway.pdf_text import PdfReader, UnreadablePdf, read_pdfs

pytest.importorskip("pypdfium2")


def b64(data):
    return base64.b64encode(data).decode()


def read(data, **options):
    return asyncio.run(PdfReader(**options).text(b64(data)))


def script(code):
    return {"command": (sys.executable, "-c", code)}


def file_part(data, name="terms.pdf"):
    return {"type": "file", "file": {"filename": name, "file_data": f"data:application/pdf;base64,{b64(data)}"}}


def test_one_page_is_plain_text():
    assert read(make_pdf("Pay in 30 days.\nNo refunds.")) == "Pay in 30 days.\nNo refunds."


def test_pages_are_numbered_and_blank_ones_named():
    assert read(make_pdf("First", "", "Third")) == "[page 1]\nFirst\n\n[page 2: no text]\n\n[page 3]\nThird"


@pytest.mark.parametrize("data, options, message", [
    (b"%PDF-1.4 nonsense", {}, "damaged"),
    (LOCKED_PDF, {}, "password"),
    (make_pdf("", ""), {}, "scan"),
    (make_pdf("a" * 50), {"max_chars": 20}, "more text"),
    (make_pdf("x"), script("import os; os.abort()"), "damaged"),
    (make_pdf("x"), {"timeout_s": 0.2, **script("import time; time.sleep(60)")}, "longer than 0.2 s"),
], ids=["damaged", "locked", "scan", "too long", "crash", "endless"])
def test_unreadable_pdfs(data, options, message):
    with pytest.raises(UnreadablePdf, match=message):
        read(data, **options)


@pytest.mark.skipif(sys.platform != "linux", reason="the limit is only sure to hold on Linux")
def test_worker_has_a_memory_limit():
    """Without room for the interpreter's own needs the worker dies, and only the worker."""
    with pytest.raises(UnreadablePdf):
        read(make_pdf("x"), max_memory=1 << 20)


def test_worker_does_not_see_the_gateways_keys(monkeypatch):
    monkeypatch.setenv("SOFTMAXX_API_KEY", "sk-secret")
    code = "import json, os; print(json.dumps({'pages': [' '.join(os.environ)]}))"
    assert "API_KEY" not in read(b"", **script(code))


def test_a_pdf_is_read_once():
    async def main():
        reader, data = PdfReader(), b64(make_pdf("Hello"))
        first = await asyncio.gather(*(reader.text(data) for _ in range(5)))
        assert {*first, await reader.text(data)} == {"Hello"}
        assert (reader.read, reader.reused) == (1, 5)
        await reader.text(data, "other tenant")
        assert reader.read == 2

    asyncio.run(main())


def test_reading_goes_on_when_the_first_to_ask_leaves():
    async def main():
        reader, data = PdfReader(), b64(make_pdf("Hello"))
        first = asyncio.create_task(reader.text(data))
        await asyncio.sleep(0)  # it has asked
        second = asyncio.create_task(reader.text(data))
        await asyncio.sleep(0)
        first.cancel()
        assert await second == "Hello"
        assert reader.read == 1

    asyncio.run(main())


def test_oldest_texts_make_room():
    async def main():
        reader = PdfReader(cache_chars=12)
        for text in ("aaaaa", "bbbbb", "ccccc"):
            await reader.text(b64(make_pdf(text)))
        assert (reader.stats()["cached"], reader.stats()["cached_chars"]) == (2, 10)
        await reader.text(b64(make_pdf("ccccc")))
        assert reader.reused == 1

    asyncio.run(main())


def test_tiny_texts_make_room_too():
    async def main():
        reader = PdfReader(cache_texts=2)
        for text in ("a", "b", "c"):
            await reader.text(b64(make_pdf(text)))
        assert (reader.stats()["cached"], reader.stats()["cached_chars"]) == (2, 2)
        await reader.text(b64(make_pdf("a")))  # the oldest: gone, so read again
        assert (reader.read, reader.reused) == (4, 0)

    asyncio.run(main())


def test_read_pdfs_swaps_only_the_pdfs():
    question = {"type": "text", "text": "When?"}
    csv = {"type": "file", "file": {"filename": "a.csv", "file_data": "data:text/csv;base64,YSxi"}}
    stored = {"type": "file", "file": {"file_id": "file-1"}}
    body = {"model": "m", "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [file_part(make_pdf("Pay in 30 days.")), csv, stored, question]},
    ]}
    before = [*body["messages"][1]["content"]]
    out = asyncio.run(read_pdfs(body, PdfReader()))
    terms = {"type": "text", "text": "<document>\n<source>terms.pdf</source>\n<document_content>\n"
                                     "Pay in 30 days.\n</document_content>\n</document>"}
    assert out["messages"][1]["content"] == [terms, csv, stored, question]
    assert out["messages"][0] == body["messages"][0]
    assert body["messages"][1]["content"] == before


def test_errors_name_the_file():
    body = {"messages": [{"role": "user", "content": [file_part(b"%PDF-junk", "a.pdf")]}]}
    with pytest.raises(UnreadablePdf, match="^a.pdf: .*damaged"):
        asyncio.run(read_pdfs(body, PdfReader()))

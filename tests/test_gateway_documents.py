"""Documents on /v1/messages and files on /v1/responses."""

import base64
import zlib

import anthropic
import openai
import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.anthropic import BadMessagesRequest, messages_to_chat
from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.media import FILES_BELOW, PAGE_TOKENS, part_tokens
from posteriorcache.gateway.pdf import page_count
from posteriorcache.gateway.responses import BadResponsesRequest, items_to_messages


def b64(data):
    return base64.b64encode(data if isinstance(data, bytes) else data.encode()).decode()


def pdf(pages, compressed=False):
    """The parts of a PDF that matter here, laid out as real writers do."""
    objects = b"<< /Type /Pages /Count %d >>" % pages + b"<< /Type /Page /Parent 1 0 R >>\n" * pages
    if compressed:
        packed = zlib.compress(objects)
        objects = b"<< /Type /ObjStm /Length %d >>\nstream\r\n%s\nendstream" % (len(packed), packed)
    return b"%PDF-1.5\n1 0 obj\n" + objects + b"\nendobj\n%%EOF"


PDF = b64(pdf(3))
PDF_PART = {"type": "file", "file": {"filename": "terms.pdf",
                                     "file_data": f"data:application/pdf;base64,{PDF}"}}
TERMS = "<document>\n<source>terms.txt</source>\n<document_content>\nPay in 30 days.\n</document_content>\n</document>"


def text(value):
    return {"type": "text", "text": value}


def document(source, **extra):
    return {"type": "document", "source": source, **extra}


def plain(data):
    return {"type": "text", "media_type": "text/plain", "data": data}


PDF_SOURCE = {"type": "base64", "media_type": "application/pdf", "data": PDF}


def user_turn(*blocks):
    return messages_to_chat({
        "model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": list(blocks)}],
    })["messages"]


class Recorder(MockBackend):
    def __init__(self):
        super().__init__(time_scale=0)
        self.bodies = []

    async def complete(self, body):
        self.bodies.append(body)
        return await super().complete(body)


# /v1/messages

def test_text_document_becomes_tagged_text():
    [message] = user_turn(document(plain("Pay in 30 days."), title="terms.txt"), text("When?"))
    assert message["content"] == TERMS + "\nWhen?"


def test_document_of_blocks_keeps_its_images_in_place():
    image = {"type": "image", "source": {"type": "url", "url": "https://x/a.png"}}
    source = {"type": "content", "content": [text("before"), image, text("after")]}
    [message] = user_turn(document(source, context="from the wiki"))
    head, before, shown, after, tail = message["content"]
    assert head["text"] == "<document>\n<context>from the wiki</context>\n<document_content>"
    assert (before, after) == (text("before"), text("after"))
    assert shown["type"] == "image_url"
    assert tail["text"] == "</document_content>\n</document>"


def test_pdf_becomes_a_file_part():
    [message] = user_turn(document(PDF_SOURCE, title="terms", context="signed"), text("When?"))
    assert message["content"] == [text("[about terms.pdf] signed"), PDF_PART, text("When?")]


def test_search_result_becomes_tagged_text():
    result = {"type": "search_result", "source": "https://x", "title": "Terms",
              "content": [text("30 days"), text("net")]}
    [message] = user_turn(result)
    assert message["content"] == (
        "<search_result>\n<source>https://x</source>\n<title>Terms</title>\n"
        "<search_result_content>\n30 days\nnet\n</search_result_content>\n</search_result>")


def test_documents_from_tools():
    tool1, tool2, user = user_turn(
        {"type": "tool_result", "tool_use_id": "t1",
         "content": [document(plain("Pay in 30 days."), title="terms.txt")]},
        {"type": "tool_result", "tool_use_id": "t2", "content": [document(PDF_SOURCE, title="terms.pdf")]},
    )
    assert tool1["content"] == TERMS
    assert tool2["content"] == FILES_BELOW
    assert user["content"] == [text("[returned by tool call t2]"), PDF_PART]


@pytest.mark.parametrize("block, message", [
    (document({"type": "url", "url": "https://x/a.pdf"}), "send the PDF as base64"),
    (document({"type": "file", "file_id": "f"}), "send the PDF as base64"),
    (document({"type": "base64", "media_type": "application/msword", "data": "AA=="}), "application/pdf"),
    (document(plain("")), "non-empty"),
    (document(plain("x"), title=3), "title must be a string"),
    (document(None), "source must be"),
    (document({"type": "content", "content": [document(plain("x"))]}), "may only hold text, image"),
    ({"type": "search_result", "source": "x", "title": "y", "content": "z"}, "list of blocks"),
])
def test_bad_documents(block, message):
    with pytest.raises(BadMessagesRequest, match=message):
        user_turn(block)


def test_anthropic_sdk_sends_documents():
    backend = Recorder()
    with TestClient(create_app(backend)) as client:
        sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver", http_client=client)
        sdk.messages.create(model="m", max_tokens=8, messages=[{"role": "user", "content": [
            document(PDF_SOURCE, title="terms.pdf", citations={"enabled": True}), text("When?")]}])
    assert backend.bodies[0]["messages"] == [{"role": "user", "content": [PDF_PART, text("When?")]}]


# /v1/responses

def input_file(data, name=None):
    return {"type": "input_file", "file_data": data, **({"filename": name} if name else {})}


@pytest.mark.parametrize("data", [PDF, f"data:application/pdf;base64,{PDF}"])
def test_input_file_pdf(data):
    [message] = items_to_messages([{"role": "user", "content": [input_file(data, "terms.pdf")]}])
    assert message["content"] == [PDF_PART]


@pytest.mark.parametrize("data", [
    b64("Pay in 30 days."),
    "data:text/plain;base64," + b64("Pay in 30 days."),
    "data:text/plain;charset=utf-8;base64," + b64("\ufeffPay in 30 days."),
])
def test_input_file_text_reads_like_the_same_anthropic_document(data):
    [message] = items_to_messages([{"role": "user", "content": [
        input_file(data, "terms.txt"), {"type": "input_text", "text": "When?"}]}])
    assert [message] == user_turn(document(plain("Pay in 30 days."), title="terms.txt"), text("When?"))


def test_input_file_from_a_tool():
    tool, user = items_to_messages([
        {"type": "function_call_output", "call_id": "c1", "output": [input_file(PDF, "terms.pdf")]}])
    assert tool["content"] == FILES_BELOW
    assert user["content"] == [text("[returned by tool call c1]"), PDF_PART]


@pytest.mark.parametrize("part, message", [
    ({"type": "input_file", "file_url": "https://x/a.pdf"}, "file_url and file_id are not supported"),
    ({"type": "input_file", "file_id": "file-1"}, "file_url and file_id are not supported"),
    (input_file(b64(b"PK\x03\x04\0\0")), "must be a PDF or UTF-8 text"),
    (input_file(b64(b"\xff\xfe\x00")), "must be a PDF or UTF-8 text"),
    (input_file("data:text/plain,hello"), "must be base64"),
    (input_file("not base64!"), "must be base64"),
    ({**input_file(PDF), "filename": 3}, "filename must be a string"),
])
def test_bad_input_files(part, message):
    with pytest.raises(BadResponsesRequest, match=message):
        items_to_messages([{"role": "user", "content": [part]}])


def test_openai_sdk_and_anthropic_sdk_share_a_document_answer():
    backend = Recorder()
    with TestClient(create_app(backend)) as client:
        openai.OpenAI(api_key="x", base_url="http://testserver/v1", http_client=client).responses.create(
            model="m", max_output_tokens=8, temperature=0,
            input=[{"role": "user", "content": [
                input_file(b64("Pay in 30 days."), "terms.txt"), {"type": "input_text", "text": "When?"}]}])
        bodies = len(backend.bodies)
        chat = {"model": "m", "max_completion_tokens": 8, "temperature": 0,
                "messages": [{"role": "user", "content": TERMS + "\nWhen?"}]}
        assert client.post("/v1/chat/completions", json=chat).headers["X-PosteriorCache"] == "hit"
    assert bodies == len(backend.bodies) == 1


# Token estimates

@pytest.mark.parametrize("data, pages", [
    (pdf(3), 3),
    (pdf(250, compressed=True), 250),
    (pdf(2) + pdf(2, compressed=True), 4),
    (b"%PDF-1.5 << /Type /ObjStm >> stream\nbroken endstream" + pdf(1, compressed=True), 1),
    (b"%PDF-1.5 << /Type /ObjStm >> stream\ncut off", 0),
    (b"", 0),
])
def test_page_count(data, pages):
    assert page_count(data) == pages


def test_pdf_compression_bomb_is_cut_short(monkeypatch):
    monkeypatch.setattr("posteriorcache.gateway.pdf.MAX_INFLATED", 1_000)
    assert 0 < page_count(pdf(100_000, compressed=True)) < 100


@pytest.mark.parametrize("file, pages", [
    (PDF_PART["file"], 3),
    ({"file_data": PDF}, 3),
    ({"file_data": "data:application/pdf;base64,A"}, 1),
    ({"file_id": "file-1"}, 1),
    (None, 1),
])
def test_files_are_estimated_by_their_pages(file, pages):
    assert part_tokens({"type": "file", "file": file}) == pages * PAGE_TOKENS


def test_count_tokens_counts_a_document():
    body = {"model": "m", "max_tokens": 8, "messages": [
        {"role": "user", "content": [document(PDF_SOURCE), text("When?")]}]}
    with TestClient(create_app(MockBackend(time_scale=0))) as client:
        assert client.post("/v1/messages/count_tokens", json=body).json()["input_tokens"] > 3 * PAGE_TOKENS

"""--read-pdfs: PDFs reach the model server as text, whichever API they came by."""

import base64

import pytest
from fastapi.testclient import TestClient
from pdf_files import make_pdf

from posteriorcache.gateway import pdf_text
from posteriorcache.gateway.__main__ import build_app, parse_args
from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.pdf_text import PdfReader
from posteriorcache.gateway.tenants import TenantLimiter

pytest.importorskip("pypdfium2")

PDF = base64.b64encode(make_pdf("Pay in 30 days.")).decode()
BROKEN = base64.b64encode(b"%PDF-junk").decode()
TERMS = ("<document>\n<source>terms.pdf</source>\n<document_content>\nPay in 30 days."
         "\n</document_content>\n</document>")


class Recorder(MockBackend):
    def __init__(self):
        super().__init__(time_scale=0)
        self.bodies = []

    async def complete(self, body):
        self.bodies.append(body)
        return await super().complete(body)

    def stream(self, body):
        self.bodies.append(body)
        return super().stream(body)


def chat(data=PDF, **extra):
    return "/v1/chat/completions", {"model": "m", "max_tokens": 8, "temperature": 0, **extra, "messages": [
        {"role": "user", "content": [
            {"type": "file", "file": {"filename": "terms.pdf",
                                      "file_data": f"data:application/pdf;base64,{data}"}},
            {"type": "text", "text": "When?"}]}]}


def messages(data=PDF, **extra):
    return "/v1/messages", {"model": "m", "max_tokens": 8, "temperature": 0, **extra, "messages": [
        {"role": "user", "content": [
            {"type": "document", "title": "terms.pdf",
             "source": {"type": "base64", "media_type": "application/pdf", "data": data}},
            {"type": "text", "text": "When?"}]}]}


def responses(data=PDF, **extra):
    return "/v1/responses", {"model": "m", "max_output_tokens": 8, "temperature": 0, **extra, "input": [
        {"role": "user", "content": [
            {"type": "input_file", "filename": "terms.pdf",
             "file_data": f"data:application/pdf;base64,{data}"},
            {"type": "input_text", "text": "When?"}]}]}


APIS = pytest.mark.parametrize("make", [chat, messages, responses])


def gateway(backend=None, **options):
    return TestClient(create_app(backend or Recorder(), pdfs=PdfReader(), **options))


@APIS
@pytest.mark.parametrize("stream", [False, True])
def test_the_model_server_gets_text(make, stream):
    backend = Recorder()
    path, body = make(stream=stream)
    with gateway(backend) as client:
        assert client.post(path, json=body).status_code == 200
    [sent] = backend.bodies
    assert [p["text"] for p in sent["messages"][-1]["content"]] == [TERMS, "When?"]


def test_without_the_reader_the_file_is_sent_on():
    backend = Recorder()
    path, body = chat()
    with TestClient(create_app(backend)) as client:
        client.post(path, json=body)
        assert "pdfs" not in client.get("/stats").json()
    assert backend.bodies[0]["messages"] == body["messages"]


@APIS
@pytest.mark.parametrize("stream", [False, True])
def test_an_unreadable_pdf_is_a_400_and_never_goes_upstream(make, stream):
    backend = Recorder()
    path, body = make(BROKEN, stream=stream)
    with gateway(backend) as client:
        reply = client.post(path, json=body)
    assert reply.status_code == 400
    assert "terms.pdf: the PDF is damaged" in reply.json()["error"]["message"]
    assert backend.bodies == []


def test_a_question_about_a_known_pdf_reads_nothing_again():
    path, body = chat()
    with gateway() as client:
        client.post(path, json=body)
        body["messages"][0]["content"][1]["text"] = "Refunds?"
        assert client.post(path, json=body).headers["X-PosteriorCache"] == "miss"
        assert client.post(path, json=body).headers["X-PosteriorCache"] == "hit"
        stats = client.get("/stats").json()["pdfs"]
        assert (stats["read"], stats["reused"], stats["failed"]) == (1, 2, 0)
        assert 'posteriorcache_pdfs_total{result="reused"} 2' in client.get("/metrics").text


def test_counts_and_quotes_see_the_text_and_the_cached_answer():
    with gateway() as client:
        for make, preview in ((messages, "/count_tokens"), (chat, "/quote")):
            path, body = make()
            client.post(path, json=body)
            reply = client.post(path + preview, json=body)
            assert reply.headers["X-PosteriorCache-Preview"] == "hit"
            out = reply.json()
            assert out.get("input_tokens", out.get("prompt_tokens")) < 100  # not 3,818 for a page
            bad = client.post(path + preview, json=make(BROKEN)[1])
            assert bad.status_code == 400 and "damaged" in bad.json()["error"]["message"]


@pytest.mark.parametrize("scope, reads", [("shared", 1), ("tenant", 2)])
def test_tenants_share_texts_only_when_they_share_the_cache(scope, reads):
    path, body = chat()
    tenants = TenantLimiter(api_keys={"sk-a": "a", "sk-b": "b"})
    with gateway(tenants=tenants, cache_scope=scope) as client:
        for key in ("sk-a", "sk-b"):
            assert client.post(path, json=body, headers={"Authorization": f"Bearer {key}"}).status_code == 200
        assert client.app.state.pdfs.read == reads


def test_command_line(monkeypatch):
    assert build_app(parse_args([])).state.pdfs is None
    app = build_app(parse_args(["--read-pdfs", "--pdf-timeout", "3"]))
    assert app.state.pdfs.timeout_s == 3
    monkeypatch.setattr(pdf_text, "available", lambda: False)
    with pytest.raises(SystemExit, match="pip install pypdfium2"):
        build_app(parse_args(["--read-pdfs"]))

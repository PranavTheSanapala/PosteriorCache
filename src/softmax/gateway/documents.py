"""Documents in chat requests.

The Messages and Responses APIs take documents as blocks of their own. The chat
API has no such thing for text, so a text document becomes text in the prompt,
in the tags Anthropic recommends for long documents. That works on any model
server. A PDF stays a file, as the chat API's ``file`` part: only the model
server can read it, and one that cannot will say so.
"""

from __future__ import annotations

import base64
import binascii

PDF_NAME = "document.pdf"  # the chat API wants a name
PDF_URL = "data:application/pdf;base64,"
PDF_START = "JVBER"  # "%PDF" in base64


class BadDocument(ValueError):
    """The document cannot be passed on. The message is for the client."""


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def text_parts(kind: str, fields: dict[str, str | None], content: list[dict]) -> list[dict]:
    """``content`` (text and image parts) between ``<kind>`` tags, after those
    of ``fields`` that are set. One part if it is all text."""
    head = [f"<{kind}>", *(f"<{name}>{value}</{name}>" for name, value in fields.items() if value)]
    parts = [text_part("\n".join([*head, f"<{kind}_content>"])), *content,
             text_part(f"</{kind}_content>\n</{kind}>")]
    if all(p["type"] == "text" for p in parts):
        return [text_part("\n".join(p["text"] for p in parts))]
    return parts


def document_parts(content: list[dict], title: str | None = None,
                   context: str | None = None) -> list[dict]:
    """A document made of text, and maybe images, as chat content parts."""
    return text_parts("document", {"source": title, "context": context}, content)


def pdf_parts(data: str, title: str | None = None, context: str | None = None) -> list[dict]:
    """A PDF, given in base64, as chat content parts."""
    name = title or PDF_NAME
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    pdf = {"type": "file", "file": {"filename": name, "file_data": PDF_URL + data}}
    return [text_part(f"[about {name}] {context}"), pdf] if context else [pdf]


def file_parts(data: str, name: str | None = None) -> list[dict]:
    """A file, given in base64 or as a data URL, as chat content parts. Text
    of any kind (Markdown, CSV, source code) goes into the prompt."""
    kind = ""
    if data.startswith("data:"):
        head, _, data = data.partition(",")
        if not head.endswith(";base64"):
            raise BadDocument("must be base64 or a base64 data URL")
        kind = head.removeprefix("data:").partition(";")[0]
    if kind == "application/pdf" or data.startswith(PDF_START):
        return pdf_parts(data, name)
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise BadDocument("must be base64 or a base64 data URL") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise BadDocument("must be a PDF or UTF-8 text")
    return document_parts([text_part(text)], name)

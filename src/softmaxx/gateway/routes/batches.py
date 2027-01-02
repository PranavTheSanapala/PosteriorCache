"""OpenAI's Files and Batch APIs and Anthropic's Message Batches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.datastructures import Headers

from ..anthropic import error_body
from ..batch_common import BatchError
from ..batches import MAX_FILE_PAGE, BatchStore, StoredFile
from ..http_common import CATEGORY_HEADER, PRIORITY_HEADER, error_reply, json_object
from ..message_batches import MAX_BYTES as MAX_BATCH_BYTES
from ..message_batches import MESSAGES_ENDPOINT, message_batch, message_batch_page, unsupported
from ..tenants import TENANT_HEADER, TenantLimiter


def batch_line_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """What every line of a batch keeps of the request that created it."""
    kept = ("authorization", TENANT_HEADER, CATEGORY_HEADER)
    return {h: headers[h] for h in kept if h in headers} | {PRIORITY_HEADER: "batch"}


def line_sender(app: FastAPI):
    """What :class:`~..batches.BatchStore` sends a batch line with: a request
    to the gateway itself, so a line is served like any other request."""

    async def send_line(url: str, body: dict, headers: dict[str, str]):
        if url == MESSAGES_ENDPOINT and (reason := unsupported(body)):
            return 400, error_body(400, reason), {}
        if body.get("stream"):  # its events would not fit in a result line
            error = {
                "message": "stream is not supported in a batch",
                "type": "invalid_request_error", "param": "stream", "code": "invalid_request",
            }
            return 400, {"error": error}, {}
        if url == "/v1/responses":
            # A long batch would push live conversations out of the store,
            # so its answers are only kept there on request.
            body = {"store": False, **body}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client:
            r = await client.post(url, json=body, headers=headers)
        try:
            payload = r.json()
        except ValueError:
            payload = {"error": {"message": r.text, "type": "server_error"}}
        return r.status_code, payload, dict(r.headers)

    return send_line


def download(f: StoredFile, media_type: str) -> Response:
    """A stored file's content, sent in pieces when it is on disk."""
    if f.path is not None:
        return FileResponse(f.path, media_type=media_type)
    return Response(f.content, media_type=media_type)


def register_batch_routes(app: FastAPI, store: BatchStore, tenants: TenantLimiter | None) -> None:
    """OpenAI Files + Batch API routes. With tenants, every file and batch
    belongs to the API key that created it and is invisible to others."""

    def owner(request: Request) -> str | None:
        return tenants.identify(request.headers) if tenants is not None else None

    @app.exception_handler(BatchError)
    async def batch_error(request: Request, exc: BatchError) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": exc.code}
        return error_reply(request, exc.status, error)

    @app.post("/v1/files")
    async def upload_file(
        request: Request, file: Annotated[UploadFile, File()], purpose: Annotated[str, Form()],
        anchor: Annotated[str | None, Form(alias="expires_after[anchor]")] = None,
        seconds: Annotated[int | None, Form(alias="expires_after[seconds]")] = None,
    ) -> dict[str, Any]:
        content = await file.read()
        asked = anchor is not None or seconds is not None
        expires_after = {"anchor": anchor, "seconds": seconds} if asked else None
        name = file.filename or "upload.jsonl"
        return store.add_file(content, purpose, name, owner(request), expires_after)

    @app.get("/v1/files")
    async def list_files(
        request: Request, purpose: str | None = None, limit: int = MAX_FILE_PAGE,
        after: str | None = None, order: str = "desc",
    ) -> dict[str, Any]:
        return store.list_files(owner(request), purpose, limit, after, order)

    @app.get("/v1/files/{file_id}")
    async def retrieve_file(request: Request, file_id: str) -> dict[str, Any]:
        return store.get_file(file_id, owner(request)).as_dict()

    @app.get("/v1/files/{file_id}/content")
    async def file_content(request: Request, file_id: str) -> Response:
        return download(store.get_file(file_id, owner(request)), "application/jsonl")

    @app.delete("/v1/files/{file_id}")
    async def delete_file(request: Request, file_id: str) -> dict[str, Any]:
        return store.delete_file(file_id, owner(request))

    @app.post("/v1/batches")
    async def create_batch(request: Request) -> dict[str, Any]:
        spec = await json_object(request)
        return store.create_batch(spec, owner(request), batch_line_headers(request.headers))

    @app.get("/v1/batches")
    async def list_batches(
        request: Request, limit: int = 20, after: str | None = None
    ) -> dict[str, Any]:
        return store.list_batches(owner(request), limit, after)

    @app.get("/v1/batches/{batch_id}")
    async def retrieve_batch(request: Request, batch_id: str) -> dict[str, Any]:
        return store.public(store.get_batch(batch_id, owner(request)))

    @app.post("/v1/batches/{batch_id}/cancel")
    async def cancel_batch(request: Request, batch_id: str) -> dict[str, Any]:
        return store.cancel(batch_id, owner(request))


def register_message_batch_routes(
    app: FastAPI, store: BatchStore, tenants: TenantLimiter | None
) -> None:
    """Anthropic Message Batches routes, on the same store as the Batch API."""

    def with_bearer(request: Request) -> Mapping[str, str]:
        """The headers with ``x-api-key`` as the bearer token tenants use."""
        key = request.headers.get("x-api-key")
        if key and "authorization" not in request.headers:
            return Headers({**request.headers, "authorization": f"Bearer {key}"})
        return request.headers

    def owner(request: Request) -> str | None:
        return tenants.identify(with_bearer(request)) if tenants is not None else None

    @app.post(f"{MESSAGES_ENDPOINT}/batches")
    async def create_message_batch(request: Request) -> dict[str, Any]:
        caller = owner(request)
        if len(await request.body()) > MAX_BATCH_BYTES:
            raise BatchError(413, "a batch may be at most 256 MB")
        spec = await json_object(request)
        batch = store.create_message_batch(spec, caller, batch_line_headers(with_bearer(request)))
        return message_batch(batch, str(request.base_url))

    @app.get(f"{MESSAGES_ENDPOINT}/batches")
    async def list_message_batches(
        request: Request, limit: int = 20,
        before_id: str | None = None, after_id: str | None = None,
    ) -> dict[str, Any]:
        mine = store.batches_of(owner(request), messages=True)
        return message_batch_page(mine, str(request.base_url), limit, before_id, after_id)

    @app.get(f"{MESSAGES_ENDPOINT}/batches/{{batch_id}}")
    async def retrieve_message_batch(request: Request, batch_id: str) -> dict[str, Any]:
        batch = store.get_batch(batch_id, owner(request), messages=True)
        return message_batch(batch, str(request.base_url))

    @app.get(f"{MESSAGES_ENDPOINT}/batches/{{batch_id}}/results")
    async def message_batch_results(request: Request, batch_id: str) -> Response:
        return download(store.message_results(batch_id, owner(request)), "application/x-jsonl")

    @app.post(f"{MESSAGES_ENDPOINT}/batches/{{batch_id}}/cancel")
    async def cancel_message_batch(request: Request, batch_id: str) -> dict[str, Any]:
        batch = store.cancel(batch_id, owner(request), messages=True)
        return message_batch(batch, str(request.base_url))

    @app.delete(f"{MESSAGES_ENDPOINT}/batches/{{batch_id}}")
    async def delete_message_batch(request: Request, batch_id: str) -> dict[str, Any]:
        store.delete_message_batch(batch_id, owner(request))
        return {"id": batch_id, "message_batch_id": batch_id, "type": "message_batch_deleted"}

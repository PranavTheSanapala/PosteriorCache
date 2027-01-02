"""What a client gets when the gateway itself refuses its request."""

from __future__ import annotations

import math

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect

from ..core import Gateway
from ..embeddings import BadEmbeddingRequest
from ..errors import BadRequest
from ..http_common import BadPriority, error_reply
from ..ledger import SpendCapExceeded
from ..scheduler import Overloaded
from ..tenants import RateLimited, UnknownKey


def register_error_handlers(app: FastAPI, gw: Gateway) -> None:
    @app.exception_handler(ClientDisconnect)
    async def gone(request: Request, exc: ClientDisconnect) -> Response:
        """Left while still sending. Nobody reads this; it keeps a client's
        change of mind from being logged as a crash."""
        return Response(status_code=499)

    @app.exception_handler(Overloaded)
    async def shed(request: Request, exc: Overloaded) -> JSONResponse:
        gw.metrics.by_outcome["shed"] += 1
        error = {"message": f"gateway overloaded ({exc.reason})", "type": "overloaded", "code": exc.reason}
        return JSONResponse(
            {"error": error},
            status_code=429,
            headers={"X-Softmaxx": "shed", "Retry-After": "1"},
        )

    @app.exception_handler(RateLimited)
    async def throttled(request: Request, exc: RateLimited) -> JSONResponse:
        gw.metrics.by_outcome["throttled"] += 1
        error = {
            "message": f"rate limit exceeded for tenant {exc.tenant} ({exc.reason})",
            "type": "rate_limit_exceeded",
            "code": exc.reason,
        }
        return JSONResponse(
            {"error": error},
            status_code=429,
            headers={
                "X-Softmaxx": "throttled",
                "Retry-After": str(max(1, math.ceil(exc.retry_after))),
            },
        )

    @app.exception_handler(BadPriority)
    async def bad_priority(request: Request, exc: BadPriority) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": "invalid_priority"}
        return JSONResponse({"error": error}, status_code=400)

    @app.exception_handler(BadRequest)
    async def bad_request(request: Request, exc: BadRequest) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": exc.code}
        return error_reply(request, 400, error)

    @app.exception_handler(SpendCapExceeded)
    async def over_cap(request: Request, exc: SpendCapExceeded) -> JSONResponse:
        gw.metrics.by_outcome["throttled"] += 1
        error = {
            "message": f"spend cap reached for tenant {exc.tenant}: "
            f"${exc.spent:.4f} of ${exc.cap:.4f} this window",
            "type": "rate_limit_exceeded",
            "code": "spend_cap",
        }
        return JSONResponse(
            {"error": error},
            status_code=429,
            headers={
                "X-Softmaxx": "throttled",
                "Retry-After": str(max(1, math.ceil(exc.retry_after))),
            },
        )

    @app.exception_handler(UnknownKey)
    async def unauthorized(request: Request, exc: UnknownKey) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": "invalid_api_key"}
        return error_reply(request, 401, error)

    @app.exception_handler(BadEmbeddingRequest)
    async def bad_embedding(request: Request, exc: BadEmbeddingRequest) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": "invalid_input"}
        return JSONResponse({"error": error}, status_code=400)

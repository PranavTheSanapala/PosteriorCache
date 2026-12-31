"""``/v1/models``: what clients may ask for."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..backends import list_models
from ..core import Gateway
from ..errors import UPSTREAM_ERRORS


def register_model_routes(app: FastAPI, gw: Gateway, models: Sequence[str] | None = None) -> None:
    async def served_models() -> list[str]:
        if models is not None:
            return list(dict.fromkeys(models))
        return await list_models(gw.backend)

    def model_card(model_id: str) -> dict[str, Any]:
        return {"id": model_id, "object": "model", "created": 0, "owned_by": "softmaxx"}

    @app.get("/v1/models", response_model=None)
    async def list_served_models() -> dict[str, Any] | JSONResponse:
        """OpenAI ``models.list``: what clients may put in ``model``."""
        try:
            ids = await served_models()
        except UPSTREAM_ERRORS as exc:
            return gw.upstream_failed(exc)
        return {"object": "list", "data": [model_card(m) for m in ids]}

    @app.get("/v1/models/{model_id:path}", response_model=None)
    async def retrieve_model(model_id: str) -> dict[str, Any] | JSONResponse:
        try:
            ids = await served_models()
        except UPSTREAM_ERRORS as exc:
            return gw.upstream_failed(exc)
        if model_id not in ids:
            error = {
                "message": f"The model '{model_id}' does not exist",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
            return JSONResponse({"error": error}, status_code=404)
        return model_card(model_id)

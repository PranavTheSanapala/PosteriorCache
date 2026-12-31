"""``GET /v1/usage``: what a tenant has spent."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..ledger import SpendLedger
from ..tenants import TenantLimiter


def register_usage_route(
    app: FastAPI, ledger: SpendLedger, tenants: TenantLimiter | None, admins: Sequence[str] = ()
) -> None:
    """``GET /v1/usage``: the caller's spend from the ledger. Query
    parameters: ``start``/``end`` (unix seconds), ``group_by`` (comma list of
    tenant, model, bucket; default ``model``) and, for admins or a gateway
    without tenants, ``tenant`` (omit it to see every tenant)."""

    def bad(message: str, status: int = 400) -> JSONResponse:
        error = {"message": message, "type": "invalid_request_error", "code": "invalid_usage_query"}
        return JSONResponse({"error": error}, status_code=status)

    @app.get("/v1/usage", response_model=None)
    async def usage(request: Request) -> JSONResponse:
        q = request.query_params
        caller = tenants.identify(request.headers) if tenants is not None else None
        tenant = q.get("tenant")
        if caller is not None and caller not in admins:
            if tenant not in (None, caller):
                return bad("a tenant key may only read its own usage", 403)
            tenant = caller
        try:
            start = float(q["start"]) if "start" in q else None
            end = float(q["end"]) if "end" in q else None
            group = [g.strip() for g in q.get("group_by", "model").split(",") if g.strip()]
            report = ledger.query(tenant=tenant, start=start, end=end, group_by=group)
        except ValueError as exc:
            return bad(str(exc))
        out: dict[str, Any] = {"object": "list", "tenant": tenant, **report}
        if tenant is not None:
            out["budget"] = ledger.budget(tenant)
        return JSONResponse(out)

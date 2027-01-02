"""For whoever runs the gateway: health, ``/stats`` and ``/metrics``."""

from __future__ import annotations

import hmac
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from ... import __version__
from ..core import Gateway
from ..metrics import render_prometheus
from ..tenants import UnknownKey


def register_operator_routes(
    app: FastAPI, gw: Gateway, metrics_token: str | None = None, ledger_admins: Sequence[str] = ()
) -> None:
    # Of a ReplicaRouter, which a cascade keeps behind it as its large model.
    router_stats = getattr(gw.backend, "stats", None) or getattr(
        getattr(gw.backend, "large", None), "stats", None
    )

    def check_operator(request: Request) -> None:
        """``/stats`` and ``/metrics`` name tenants and count what they do. They
        are open on a gateway without keys; otherwise they take the metrics token
        or the key of a ledger admin."""
        token = request.headers.get("authorization", "")
        if metrics_token and hmac.compare_digest(token.encode(), f"Bearer {metrics_token}".encode()):
            return
        if gw.tenants is not None and gw.tenants.api_keys is not None:
            if gw.tenants.identify(request.headers) in ledger_admins:
                return
        elif not metrics_token:
            return
        raise UnknownKey("this page needs the metrics token or a ledger admin's key")

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus(request: Request) -> str:
        check_operator(request)
        return render_prometheus(
            gw.metrics,
            gw.cache,
            gw.scheduler,
            router=router_stats,
            tenants=gw.tenants,
            cascade=getattr(gw.backend, "cascade_stats", None),
            snapshot=gw.snapshot,
            batches=gw.batches,
            embeddings=gw.embeddings,
            rerank=gw.rerank,
            semantic=gw.semantic,
            ledger=gw.ledger,
            journal=gw.journal,
            drain=gw.drain,
            pdfs=gw.pdfs,
            shared=gw.shared,
        )

    @app.get("/stats")
    async def stats(request: Request) -> dict[str, Any]:
        check_operator(request)
        out: dict[str, Any] = {"version": __version__}
        out |= {"gateway": gw.metrics.as_dict(), "cache": gw.cache.stats(), "drain": gw.drain.stats()}
        if gw.shared is not None:
            out["shared_cache"] = gw.shared.stats()
        out["responses"] = {"stored": len(gw.responses), "max_entries": gw.responses.max_entries}
        if gw.scheduler is not None:
            out["scheduler"] = gw.scheduler.stats()
        if router_stats is not None:
            out["router"] = router_stats()
        if hasattr(gw.backend, "cascade_stats"):
            out["cascade"] = gw.backend.cascade_stats()
        if gw.tenants is not None:
            out["tenants"] = gw.tenants.stats()
        if gw.snapshot is not None:
            out["snapshot"] = gw.snapshot.stats()
        if gw.batches is not None:
            out["batches"] = gw.batches.stats()
        if gw.embeddings is not None:
            out["embeddings"] = gw.embeddings.stats()
        if gw.rerank is not None:
            out["rerank"] = {"mode": gw.rerank.mode, **gw.rerank.stats()}
        if gw.semantic is not None:
            out["semantic"] = gw.semantic.stats()
        if gw.pdfs is not None:
            out["pdfs"] = gw.pdfs.stats()
        if gw.ledger is not None:
            out["ledger"] = {
                t: {**gw.ledger.totals(t), "budget": gw.ledger.budget(t)}
                for t in gw.ledger.tenants()
            } | {"refused": gw.ledger.refused}
        if gw.journal is not None:
            out["ledger_journal"] = gw.journal.stats()
        return out

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process answers. Stays 200 while draining, so an
        orchestrator does not kill a gateway that is finishing its streams."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Readiness: 503 once draining, so load balancers stop sending."""
        if gw.drain.draining:
            return JSONResponse(
                {"status": "draining", "in_flight": gw.drain.in_flight}, status_code=503
            )
        return JSONResponse({"status": "ready"})

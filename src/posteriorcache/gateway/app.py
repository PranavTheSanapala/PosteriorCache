"""FastAPI app: an OpenAI-compatible ``/v1/chat/completions`` gateway.

Request path:

1. Non-deterministic requests (temperature > 0, streaming) bypass the cache.
2. Deterministic requests are looked up in the response cache (hit: no GPU).
3. On a miss, identical requests already in flight are coalesced: they all
   await one backend call instead of each paying for it.
4. The response is offered to the cache, whose posterior admission policy
   decides whether it is worth keeping.

Optionally, a semantic cache answers near-duplicate prompts after an exact
miss. Every response carries an ``X-PosteriorCache`` header: hit, semantic,
miss, coalesced or bypass.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .backends import Backend, ChatResponse
from .response_cache import ResponseCache, is_cacheable, request_key
from .semantic import SemanticCache

CATEGORY_HEADER = "x-posteriorcache-category"


class GatewayMetrics:
    def __init__(self) -> None:
        self.requests = 0
        self.by_outcome = {"hit": 0, "semantic": 0, "miss": 0, "coalesced": 0, "bypass": 0}
        self.backend_calls = 0
        self.backend_seconds = 0.0
        self.saved_tokens = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            **{f"requests_{k}": v for k, v in self.by_outcome.items()},
            "backend_calls": self.backend_calls,
            "backend_seconds": round(self.backend_seconds, 6),
            "saved_tokens": self.saved_tokens,
        }


def create_app(
    backend: Backend,
    cache: ResponseCache | None = None,
    semantic: SemanticCache | None = None,
) -> FastAPI:
    app = FastAPI(title="PosteriorCache gateway")
    cache = cache if cache is not None else ResponseCache()
    metrics = GatewayMetrics()
    inflight: dict[str, asyncio.Future[ChatResponse]] = {}
    app.state.cache, app.state.metrics, app.state.backend = cache, metrics, backend
    app.state.semantic = semantic

    async def call_backend(body: dict) -> ChatResponse:
        start = time.perf_counter()
        try:
            return await backend.complete(body)
        finally:
            metrics.backend_calls += 1
            metrics.backend_seconds += time.perf_counter() - start

    def reply(response: ChatResponse, outcome: str) -> JSONResponse:
        metrics.by_outcome[outcome] += 1
        if outcome in ("hit", "semantic", "coalesced"):
            metrics.saved_tokens += response.get("usage", {}).get("total_tokens", 0)
        return JSONResponse(response, headers={"X-PosteriorCache": outcome})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        metrics.requests += 1
        if not is_cacheable(body):
            return reply(await call_backend(body), "bypass")

        category = request.headers.get(CATEGORY_HEADER, "default")
        key = request_key(body)
        cached = cache.get(key, category)
        if cached is not None:
            return reply(cached, "hit")
        if semantic is not None:
            near = semantic.get(body)
            if near is not None:
                return reply(near[0], "semantic")

        pending = inflight.get(key)
        if pending is not None:
            return reply(await asyncio.shield(pending), "coalesced")

        future: asyncio.Future[ChatResponse] = asyncio.get_running_loop().create_future()
        inflight[key] = future
        try:
            response = await call_backend(body)
        except Exception as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved so waiters own the error
            raise
        finally:
            inflight.pop(key, None)
        future.set_result(response)
        cache.put(key, response, category)
        if semantic is not None:
            semantic.put(body, response)
        return reply(response, "miss")

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus() -> str:
        return render_prometheus(metrics, cache)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return {"gateway": metrics.as_dict(), "cache": cache.stats()}

    return app


def render_prometheus(metrics: GatewayMetrics, cache: ResponseCache) -> str:
    """Metrics in the Prometheus text exposition format."""
    lines = [
        "# HELP posteriorcache_requests_total Chat completion requests by cache outcome.",
        "# TYPE posteriorcache_requests_total counter",
    ]
    for outcome, n in metrics.by_outcome.items():
        lines.append(f'posteriorcache_requests_total{{outcome="{outcome}"}} {n}')
    c = cache.stats()
    lines += [
        "# HELP posteriorcache_backend_calls_total Requests forwarded to the backend.",
        "# TYPE posteriorcache_backend_calls_total counter",
        f"posteriorcache_backend_calls_total {metrics.backend_calls}",
        "# HELP posteriorcache_backend_seconds_total Time spent waiting on the backend.",
        "# TYPE posteriorcache_backend_seconds_total counter",
        f"posteriorcache_backend_seconds_total {metrics.backend_seconds:.6f}",
        "# HELP posteriorcache_saved_tokens_total Tokens served without a backend call.",
        "# TYPE posteriorcache_saved_tokens_total counter",
        f"posteriorcache_saved_tokens_total {metrics.saved_tokens}",
        "# HELP posteriorcache_cache_entries Responses currently cached.",
        "# TYPE posteriorcache_cache_entries gauge",
        f"posteriorcache_cache_entries {c['entries']}",
        "# HELP posteriorcache_admission_rejected_total Responses the admission policy skipped.",
        "# TYPE posteriorcache_admission_rejected_total counter",
        f"posteriorcache_admission_rejected_total {c['rejected']}",
    ]
    return "\n".join(lines) + "\n"

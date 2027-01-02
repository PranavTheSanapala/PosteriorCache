"""The state one gateway's routes share, and the steps every request goes
through whichever API it came in on: whose it is, what it may spend, its place in
the queue, the call to the model server, and what the client hears if that fails.

:mod:`.chat` serves chat requests with it; :mod:`.app` builds it."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from .audio import cache_lifetime
from .backends import Backend, ChatResponse, prompt_tokens
from .batches import BatchStore
from .cache_control import CacheDirectives, parse_cache_control
from .completions import is_completion
from .drain import DrainState
from .embeddings import EmbeddingService
from .errors import BadRequest, describe_failure, log_failure
from .http_common import DEADLINE_HEADER, PRIORITY_HEADER, BadPriority
from .ledger import SpendLedger
from .ledger_journal import LedgerJournal
from .metrics import GatewayMetrics
from .pdf_text import PdfReader, UnreadablePdf, read_pdfs
from .rerank import RerankService
from .response_cache import ResponseCache, request_key
from .responses import ResponseStore
from .scheduler import PRIORITIES, Claim, DeadlineScheduler, Ticket
from .semantic import SemanticCache
from .shared_cache import SharedAnswer, SharedCache
from .snapshot import CacheSnapshotter
from .tenants import TenantLimiter


@dataclass
class Gateway:
    """See :func:`.app.create_app` for what each part does; the ones that may
    be ``None`` are switched off then."""

    backend: Backend
    cache: ResponseCache
    metrics: GatewayMetrics
    drain: DrainState
    responses: ResponseStore
    semantic: SemanticCache | None = None
    scheduler: DeadlineScheduler | None = None
    default_slo_s: float | None = None
    tenants: TenantLimiter | None = None
    cache_scope: str = "shared"
    ledger: SpendLedger | None = None
    journal: LedgerJournal | None = None
    snapshot: CacheSnapshotter | None = None
    shared: SharedCache | None = None
    pdfs: PdfReader | None = None
    embeddings: EmbeddingService | None = None
    rerank: RerankService | None = None
    batches: BatchStore | None = None

    def begin(self, request: Request) -> None:
        """Note when a request arrived and which priority class it asked for."""
        request.state.arrival = self.scheduler.clock() if self.scheduler is not None else 0.0
        priority = request.headers.get(PRIORITY_HEADER, "interactive").strip().lower()
        if priority not in PRIORITIES:
            raise BadPriority(f"{PRIORITY_HEADER} must be one of {', '.join(PRIORITIES)}")
        request.state.priority = priority

    def owner_of(self, request: Request) -> str:
        return getattr(request.state, "tenant", "default")

    def cache_key(self, body: dict, request: Request) -> tuple[str, str]:
        """(key, semantic namespace) for this request under the cache scope."""
        key = request_key(body)
        if self.cache_scope == "tenant":
            owner = self.owner_of(request)
            return f"{owner}:{key}", owner
        return key, ""

    async def with_pdf_text(self, body: dict, request: Request) -> dict:
        """``body`` as the backend will get it, or :class:`BadRequest` if a
        PDF in it cannot be read."""
        if self.pdfs is None:
            return body
        try:
            return await read_pdfs(body, self.pdfs, self.owner_of(request) if self.cache_scope == "tenant" else "")
        except UnreadablePdf as exc:
            raise BadRequest(str(exc), "unreadable_pdf") from None

    def directives(self, request: Request) -> CacheDirectives:
        cc = parse_cache_control(request.headers)
        self.metrics.observe_directives(cc)
        return cc

    async def lookup(
        self, key: str, category: str, owner: str, cc: CacheDirectives
    ) -> tuple[ChatResponse, float] | None:
        """(answer, age) from this process's memory, else from the shared cache."""
        if not cc.lookup:
            self.cache.model.observe(key, category, self.cache.clock())  # still evidence of reuse
            return None
        found = self.cache.lookup(key, category, max_age=cc.max_age)
        if found is not None or self.shared is None:
            return found
        far = await self._shared_answer(key, cc)
        if far is not None:
            # A tenant's own hits count as its entries, whoever paid first elsewhere.
            self.cache.put(key, far.response, category, owner=owner, ttl=far.ttl, age=far.age)
            return far.response, far.age
        # Redis took a moment: a call for the same question may have ended meanwhile.
        return self.cache.glance(key, max_age=cc.max_age)

    async def _shared_answer(self, key: str, cc: CacheDirectives) -> SharedAnswer | None:
        far = await self.shared.get(key)
        limit = self.cache.ttl_s if cc.max_age is None else min(cc.max_age, self.cache.ttl_s)
        return None if far is None or far.age > limit else far

    async def cached_age(self, key: str, cc: CacheDirectives) -> float | None:
        """Age of the answer :meth:`lookup` would give, for previews."""
        age = self.cache.peek(key, max_age=cc.max_age)
        if age is not None or self.shared is None:
            return age
        far = await self._shared_answer(key, cc)
        return None if far is None else far.age

    def store(self, key, body, response, category, owner, namespace, cc: CacheDirectives) -> None:
        if cc.no_store:
            return
        ttls = [t for t in (cc.ttl, cache_lifetime(response)) if t is not None]
        ttl = min(ttls, default=None)
        self.cache.put(key, response, category, owner=owner, ttl=ttl)
        if self.shared is not None:  # also what admission kept out of memory: Redis evicts by itself
            self.shared.put(key, response, self.cache.ttl_s if ttl is None else min(ttl, self.cache.ttl_s))
        # semantic entries never expire
        if self.semantic is not None and ttl is None and not is_completion(body):
            self.semantic.put(body, response, namespace)

    def charge(self, request: Request | None, outcome: str, usage: dict | None, model: str | None = None) -> None:
        if request is None:
            return
        if self.tenants is not None:
            self.tenants.record(request.state.tenant, outcome, (usage or {}).get("total_tokens", 0))
        if self.ledger is not None:
            self.ledger.record(self.owner_of(request), model, outcome, usage)

    def bill_aborted(self, request: Request, outcome: str, usage: dict, model: str | None) -> None:
        self.metrics.aborted_streams_billed += 1
        self.metrics.aborted_billed_tokens += usage.get("total_tokens", 0)
        self.charge(request, outcome, usage, model)

    def bill_cancelled(self, request: Request, call: asyncio.Task[ChatResponse]) -> None:
        """Charge a call that outlived the request that started it."""
        if not call.cancelled() and call.exception() is None:
            response = call.result()
            self.charge(request, "miss", response.get("usage"), response.get("model"))

    def check_budget(self, request: Request) -> None:
        """Backend-bound requests need budget left; cache answers never do."""
        if self.tenants is not None:
            self.tenants.check_budget(request.state.tenant)
        if self.ledger is not None:
            self.ledger.check_cap(self.owner_of(request))

    def priority_of(self, request: Request) -> str:
        return getattr(request.state, "priority", "interactive")

    def budget_for(self, request: Request) -> float | None:
        """Deadline budget in seconds: the header, else the default SLO for
        interactive requests (batch work has no deadline unless it asks)."""
        raw = request.headers.get(DEADLINE_HEADER)
        if raw is not None:
            try:
                budget_ms = float(raw)
            except ValueError:
                budget_ms = math.nan
            if not math.isfinite(budget_ms):
                raise BadRequest(f"{DEADLINE_HEADER} must be a number of milliseconds")
            return budget_ms / 1000
        return None if self.priority_of(request) == "batch" else self.default_slo_s

    def deadline_for(self, request: Request) -> float | None:
        if self.scheduler is None:
            return None
        budget = self.budget_for(request)
        return None if budget is None else request.state.arrival + budget

    def batch_tokens(self, body: dict, request: Request) -> int:
        """Roughly how long the prompt of a batch request is; 0 for others,
        which the scheduler does not weigh."""
        return prompt_tokens(body) if self.priority_of(request) == "batch" else 0

    def enqueue(self, request: Request, body: dict | None = None) -> Claim | None:
        """Queue a backend call others may join (None without a scheduler).
        ``body`` is the chat request, if it is one."""
        if self.scheduler is None:
            return None
        tokens = 0 if body is None else self.batch_tokens(body, request)
        return self.scheduler.enqueue(self.deadline_for(request), self.priority_of(request), tokens)

    def joinable(self, ticket: Ticket | None) -> bool:
        """False in the instant between a call being shed and its removal."""
        return ticket is None or ticket.state != "shed"

    def join(self, ticket: Ticket | None, request: Request) -> Claim | None:
        """Join a shared call with this request's own deadline and priority,
        so it neither waits at, nor is shed by, the first caller's."""
        if ticket is None:
            return None
        return ticket.join(self.deadline_for(request), self.priority_of(request))

    async def run_shared(self, call, ticket: Ticket | None):
        """Run ``call()`` once ``ticket`` has its slot, then free the slot."""
        if ticket is None:
            return await call()
        await ticket.granted()
        try:
            return await call()
        finally:
            self.scheduler.release(ticket.priority, ticket.tokens)

    async def call_backend(self, body: dict, request: Request) -> ChatResponse:
        if self.scheduler is None:
            return await self.timed(self.backend.complete, body)
        tokens = self.batch_tokens(body, request)
        async with self.scheduler.slot(self.deadline_for(request), self.priority_of(request), tokens):
            return await self.timed(self.backend.complete, body)

    async def timed(self, call, body: dict) -> dict:
        """``call(body)``, counted as a call to the model server."""
        start = time.perf_counter()
        try:
            return await call(body)
        finally:
            self.metrics.backend_calls += 1
            self.metrics.backend_seconds += time.perf_counter() - start

    async def open_slot(self, body: dict, request: Request):
        """Take a scheduler slot now (raising Overloaded before any bytes are
        sent); returns the callback that frees it."""
        if self.scheduler is None:
            return lambda: None
        priority = self.priority_of(request)
        tokens = self.batch_tokens(body, request)
        await self.scheduler.acquire(self.deadline_for(request), priority, tokens)
        return lambda: self.scheduler.release(priority, tokens)

    def upstream_failed(self, exc: Exception) -> JSONResponse:
        """Every replica we tried failed: answer like an OpenAI server would
        (see :mod:`.errors`), and keep the details for the log."""
        self.metrics.by_outcome["upstream_error"] += 1
        log_failure("upstream failed", exc)
        failure = describe_failure(exc)
        return JSONResponse(
            {"error": failure.error},
            status_code=failure.status,
            headers={"X-Softmaxx": "upstream_error"} | failure.headers,
        )

    def upstream_broke(self, exc: Exception) -> dict[str, Any]:
        """The error to report inside a stream that has already begun."""
        log_failure("upstream failed mid-stream", exc)
        return describe_failure(exc).error

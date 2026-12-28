"""FastAPI app: an OpenAI-compatible ``/v1/chat/completions`` gateway.

Request path:

1. Non-deterministic requests (temperature > 0, n > 1) bypass the cache.
2. Deterministic requests are looked up in the response cache (hit: no GPU).
3. On a miss, identical requests already in flight are coalesced: they all
   await one backend call instead of each paying for it.
4. The response is offered to the cache, whose posterior admission policy
   decides whether it is worth keeping.

Optionally, a semantic cache answers near-duplicate prompts after an exact
miss. Every response carries an ``X-Softmaxx`` header: hit, semantic,
miss, coalesced, bypass or shed.

With ``scheduler`` set, backend calls (never cache hits) pass through a
deadline-ordered admission queue. A request's deadline is its arrival time
plus the ``X-Softmaxx-Deadline-Ms`` header, or the gateway's default
SLO; requests that cannot make it are shed with a 429. Requests sent with
``X-Softmaxx-Priority: batch`` are offline work: they get no default
deadline, wait behind every interactive request and never use the scheduler's
reserved slots (``batch_reserve``), so they only fill idle backend capacity.

``stream: true`` requests get server-sent events. Cache hits are replayed as a
chunk stream; misses are relayed from the backend chunk by chunk while being
reassembled, and the complete response is offered to the cache afterwards, so
streamed and non-streamed clients share entries. Concurrent identical misses
are coalesced across both modes: one upstream stream is fanned out to every
streaming waiter (late joiners replay from the first chunk), non-streaming
waiters get the reassembled response, and a streaming client that arrives
while a plain call is in flight gets its result replayed. A scheduler slot is taken
before the first byte (so overload is still a clean 429) and held until the
stream ends. Time to first token is recorded per outcome.

With ``tenants`` set, each request is first attributed to a tenant (API key or
``X-Softmaxx-Tenant``) and drawn from its request bucket; requests bound
for the backend also need token budget left. Over-limit requests get a 429
(``X-Softmaxx: throttled``) with Retry-After, unknown keys a 401. Only
backend tokens are charged, so cached answers do not consume a tenant's budget.

Clients can steer the cache per request with ``Cache-Control`` (``no-cache``,
``no-store``, ``max-age=N``) and ``X-Softmaxx-TTL``; see
:mod:`.cache_control`. Cache hits carry an ``Age`` header in seconds.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Any

import anyio
import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.datastructures import Headers

from .. import __version__
from .anthropic import (
    ANTHROPIC_VERSION,
    BadMessagesRequest,
    MessageStream,
    chat_error_to_message,
    chat_to_message,
    error_body,
    event,
    messages_to_chat,
    thinking_display,
)
from .audio import cache_lifetime
from .backends import Backend, ChatResponse, answer_count, count_prompt, list_models, prompt_tokens
from .batch_common import BatchError
from .batches import MAX_FILE_PAGE, RETENTION_S, BatchStore, StoredFile
from .body_limit import BodyLimitMiddleware
from .cache_control import CacheDirectives, parse_cache_control
from .cascade import CascadeBackend, current_category
from .completions import (
    PROMPT_FIELD,
    CompletionStream,
    is_completion,
    join_replies,
    reply_from_chat,
    split_prompts,
    to_chat,
)
from .costroute import current_deadline
from .drain import DrainMiddleware, DrainState
from .embeddings import BadEmbeddingRequest, EmbeddingService
from .errors import (
    UPSTREAM_ERRORS,
    BadRequest,
    UpstreamStreamingResponse,
    describe_failure,
    log_failure,
)
from .ledger import SpendCapExceeded, SpendLedger
from .ledger_journal import LedgerJournal
from .lint import lint_request
from .message_batches import MAX_BYTES as MAX_BATCH_BYTES
from .message_batches import MESSAGES_ENDPOINT, message_batch, message_batch_page, unsupported
from .pdf_text import PdfReader, UnreadablePdf, read_pdfs
from .reasoning import DIALECTS
from .rerank import RerankService
from .response_cache import ResponseCache, is_cacheable, request_key
from .responses import (
    BadResponsesRequest,
    ResponseStore,
    ResponseStream,
    chat_to_response,
    new_id,
    responses_to_chat,
)
from .responses import error_body as responses_error
from .scheduler import PRIORITIES, Claim, DeadlineScheduler, Overloaded, Ticket
from .semantic import SemanticCache
from .snapshot import CacheSnapshotter
from .streaming import (
    DONE,
    StreamAccumulator,
    StreamFanout,
    parse_sse_line,
    response_to_chunks,
    sse,
)
from .tenants import TENANT_HEADER, RateLimited, TenantLimiter, UnknownKey
from .usage import (
    BILLED_HEADER,
    SAVED_HEADER,
    partial_usage,
    served_response,
    served_usage,
    usage_headers,
    wants_usage,
)

CATEGORY_HEADER = "x-softmaxx-category"
DEADLINE_HEADER = "x-softmaxx-deadline-ms"
PRIORITY_HEADER = "x-softmaxx-priority"


PROMPTS_AT_ONCE = 64  # of one /v1/completions request, upstream together


class BadPriority(ValueError):
    """The priority header named an unknown class."""


LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


class LatencyHistogram:
    """Cumulative-bucket latency histogram, Prometheus style."""

    def __init__(self, buckets: tuple[float, ...] = LATENCY_BUCKETS):
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.total = 0
        self.sum = 0.0

    def observe(self, seconds: float) -> None:
        self.total += 1
        self.sum += seconds
        for i, bound in enumerate(self.buckets):
            if seconds <= bound:
                self.counts[i] += 1


class GatewayMetrics:
    def __init__(self, dollars_per_mtok: float = 0.0) -> None:
        self.dollars_per_mtok = dollars_per_mtok
        self.latency: dict[str, LatencyHistogram] = {}
        self.ttft: dict[str, LatencyHistogram] = {}
        self.streams = 0
        self.streams_aborted = 0
        self.aborted_streams_billed = 0
        self.aborted_billed_tokens = 0
        # Shared streamed misses every client left: cancelled or run on to cache.
        self.orphans = {"cancelled": 0, "finished": 0}
        self.requests = 0
        self.by_outcome = dict.fromkeys(
            ("hit", "semantic", "miss", "coalesced", "bypass", "shed", "upstream_error", "throttled"), 0
        )
        self.backend_calls = 0
        self.backend_seconds = 0.0
        self.saved_tokens = 0
        self.lint_findings = 0
        # Requests that carried each cache directive.
        self.cache_control = dict.fromkeys(("no_cache", "no_store", "max_age", "ttl"), 0)
        self.by_priority = {"interactive": 0, "batch": 0}
        # Requests by client wire format (Messages calls also count as chat).
        self.by_api = {"openai": 0, "anthropic": 0, "responses": 0, "completions": 0}
        # Token-count calls and their cache previews (hit = would cost nothing).
        self.count_preview = {"hit": 0, "miss": 0, "bypass": 0}
        self.quote_preview = {"hit": 0, "coalesced": 0, "miss": 0, "bypass": 0}

    def observe_directives(self, d: CacheDirectives) -> None:
        if not d.any:
            return
        for name, on in (
            ("no_cache", d.no_cache), ("no_store", d.no_store),
            ("max_age", d.max_age is not None), ("ttl", d.ttl is not None),
        ):
            self.cache_control[name] += on

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            **{f"requests_{k}": v for k, v in self.by_outcome.items()},
            "backend_calls": self.backend_calls,
            "backend_seconds": round(self.backend_seconds, 6),
            "saved_tokens": self.saved_tokens,
            "saved_dollars": round(self.saved_dollars, 6),
            "lint_findings": self.lint_findings,
            "cache_control": dict(self.cache_control),
            "requests_by_priority": dict(self.by_priority),
            "requests_by_api": dict(self.by_api),
            "count_tokens_previews": dict(self.count_preview),
            "quote_previews": dict(self.quote_preview),
            "streams": self.streams,
            "streams_aborted": self.streams_aborted,
            "aborted_streams_billed": self.aborted_streams_billed,
            "aborted_billed_tokens": self.aborted_billed_tokens,
            "orphaned_streams": dict(self.orphans),
            "mean_ttft_s": {k: round(h.sum / h.total, 6) for k, h in self.ttft.items() if h.total},
            "mean_latency_s": {
                k: round(h.sum / h.total, 6) for k, h in self.latency.items() if h.total
            },
        }

    @property
    def saved_dollars(self) -> float:
        return self.saved_tokens * self.dollars_per_mtok / 1e6


def error_reply(request: Request, status: int, error: dict[str, Any]) -> JSONResponse:
    """An error in the shape the called API uses. The other translated APIs
    re-shape the chat route's errors themselves."""
    body: dict[str, Any] = {"error": error}
    if request.url.path.startswith(f"{MESSAGES_ENDPOINT}/batches"):
        body = chat_error_to_message(status, body)
    return JSONResponse(body, status_code=status)


async def json_object(request: Request) -> dict[str, Any]:
    """The request body, or :class:`BadRequest` if it is not a JSON object."""
    try:
        body = await request.json()
    except ValueError as exc:  # bad JSON or bad UTF-8
        raise BadRequest(f"the request body is not valid JSON: {exc}", "invalid_json") from exc
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    return body


async def chat_request(request: Request) -> dict[str, Any]:
    """A chat request whose ``messages`` the gateway can read. Everything else
    is left for the upstream to judge."""
    body = await json_object(request)
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("'messages' must be a list of message objects")
    if PROMPT_FIELD in body and not getattr(request.state, "raw_prompt", False):
        raise BadRequest(f"unknown field '{PROMPT_FIELD}'")  # set by /v1/completions only
    return body


async def _aiter(items):
    for item in items:
        yield item


async def _replay(pending):
    """Chunks of a response that is still being computed."""
    for chunk in response_to_chunks(await pending):
        yield chunk


def create_app(
    backend: Backend,
    cache: ResponseCache | None = None,
    semantic: SemanticCache | None = None,
    dollars_per_mtok: float = 0.0,
    scheduler: DeadlineScheduler | None = None,
    default_slo_s: float | None = None,
    coalesce_streams: bool = True,
    tenants: TenantLimiter | None = None,
    cache_scope: str = "shared",
    snapshot: CacheSnapshotter | None = None,
    models: Sequence[str] | None = None,
    batch_api: bool = True,
    batch_concurrency: int = 16,
    batch_state_dir: str | None = None,
    batch_retention_s: float | None = RETENTION_S,
    embeddings: EmbeddingService | None = None,
    rerank: RerankService | None = None,
    honest_usage: bool = True,
    ledger: SpendLedger | None = None,
    ledger_admins: Sequence[str] = (),
    ledger_interval_s: float | None = 5.0,
    orphan_policy: str = "finish",
    orphan_min_reuse: float = 0.5,
    responses: ResponseStore | None = None,
    reasoning_control: str = "off",
    pdfs: PdfReader | None = None,
    metrics_token: str | None = None,
    max_body_bytes: int | None = None,
) -> FastAPI:
    """Build the gateway. ``dollars_per_mtok`` prices backend tokens so the
    gateway can report the dollars its caches saved. ``scheduler`` bounds
    upstream concurrency; ``default_slo_s`` is the deadline budget for requests
    without a deadline header. ``coalesce_streams=False`` sends every streamed
    miss upstream on its own (for comparison benchmarks). ``tenants`` turns on
    per-tenant rate limits, token budgets and usage accounting.

    ``cache_scope="tenant"`` partitions the response cache, the semantic cache
    and request coalescing by tenant, so one tenant can never be served (or
    time) another tenant's answers; ``"shared"`` lets every tenant reuse every
    answer. Either way each cached entry is owned by the tenant that paid for
    it, which the cache's fair-share eviction uses.

    ``snapshot`` persists ``cache``: it is restored when the app starts, saved
    periodically, and saved again on shutdown (warm restarts). The embedding
    cache, semantic cache, stored responses and what a model cascade learned
    are persisted with it unless the snapshotter already names them.

    ``models`` pins the ids ``GET /v1/models`` lists; by default the gateway
    asks the backend (replicas' and cascade models merged).

    ``batch_api`` serves OpenAI's Files + Batch API (``/v1/files``,
    ``/v1/batches``): each batch line is replayed through this gateway as a
    ``batch``-priority request, at most ``batch_concurrency`` at a time.
    ``batch_state_dir`` makes files and batches durable: unfinished batches are
    resumed when the app starts, re-sending only lines without a result.
    Uploads and results are deleted after ``batch_retention_s`` (None = never).

    ``/v1/embeddings`` is served when the backend has ``embed()``: each input
    is cached on its own (:mod:`.embeddings`), so only inputs nobody has
    embedded yet go upstream. Pass ``embeddings`` to size the cache.
    ``/v1/rerank`` works the same way when the backend has ``rerank()``, with
    a score per query and document (:mod:`.rerank`), and ``/v1/score`` reads
    the same scores when it has ``score()``.

    ``honest_usage`` rewrites the ``usage`` of answers served without a backend
    call (hit, semantic, coalesced): the prompt is reported as cached tokens and
    a ``softmaxx`` extension gives billed vs saved tokens (:mod:`.usage`),
    with ``X-Softmaxx-Billed-Tokens``/``-Saved-Tokens`` headers on JSON
    replies. ``False`` replays the original usage untouched.

    ``ledger`` books every answer's billed and saved dollars per tenant, model
    and hour (:mod:`.ledger`), serves them at ``GET /v1/usage`` and enforces
    the ledger's per-tenant dollar caps on backend-bound requests (429
    ``spend_cap``). A tenant's key sees only its own spend; tenants named in
    ``ledger_admins`` may read everyone's. A ledger with a path is loaded at
    startup and saved on shutdown; in between, changed rows are journaled every
    ``ledger_interval_s`` seconds (``None``: never) so a crash does not reset
    anyone's cap (:mod:`.ledger_journal`).

    ``orphan_policy`` decides what happens to a streamed cacheable miss when
    every client listening to it disconnects: ``"finish"`` lets the upstream
    call run on so its answer is cached, ``"cancel"`` stops it at once, and
    ``"posterior"`` runs it on only if the cache's posterior probability that
    the request repeats is at least ``orphan_min_reuse`` (and the client did
    not say ``no-store``). A cancelled call bills the client that started it
    for the tokens generated so far.

    ``responses`` keeps finished ``/v1/responses`` answers so a later request
    can continue one with ``previous_response_id`` (:mod:`.responses`); pass a
    :class:`~.responses.ResponseStore` to size it.

    ``reasoning_control`` names the words the model servers understand for how
    much to reason (:data:`.reasoning.DIALECTS`), so ``/v1/messages`` clients'
    ``thinking`` and effort reach them; ``"off"`` drops those settings.

    ``pdfs`` reads the PDFs in requests, on every chat API, and sends their
    text upstream instead (:mod:`.pdf_text`), for model servers that cannot
    read PDFs; without it they are sent on as they are."""
    if reasoning_control not in DIALECTS:
        raise ValueError(f"reasoning_control must be one of {', '.join(DIALECTS)}")
    if orphan_policy not in ("finish", "cancel", "posterior"):
        raise ValueError("orphan_policy must be 'finish', 'cancel' or 'posterior'")
    if cache_scope not in ("shared", "tenant"):
        raise ValueError(f"cache_scope must be 'shared' or 'tenant', not {cache_scope!r}")
    cache = cache if cache is not None else ResponseCache()
    if snapshot is not None and snapshot.cache is not cache:
        raise ValueError("snapshot must wrap the gateway's response cache")

    journal = (
        LedgerJournal(ledger, ledger_interval_s) if ledger is not None and ledger.path else None
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if journal is not None:  # first: resumed batches spend against it
            await journal.start()
        if snapshot is not None:
            await snapshot.start()
        if batches is not None:
            await batches.start()
        try:
            yield
        finally:
            if batches is not None:
                await batches.aclose()
            if snapshot is not None:
                await snapshot.stop()
            if journal is not None:
                await journal.stop()

    app = FastAPI(title="Softmaxx gateway", version=__version__, lifespan=lifespan)
    drain = DrainState()
    app.state.drain = drain
    metrics = GatewayMetrics(dollars_per_mtok)
    rate = dollars_per_mtok
    # key -> the shared upstream call and its place in the scheduler queue
    inflight: dict[str, tuple[asyncio.Task[ChatResponse], Ticket | None]] = {}
    stream_inflight: dict[str, tuple[StreamFanout, Ticket | None]] = {}
    app.state.cache, app.state.metrics, app.state.backend = cache, metrics, backend
    app.state.semantic, app.state.scheduler = semantic, scheduler
    app.state.tenants, app.state.ledger = tenants, ledger
    batches: BatchStore | None = None
    if batch_api:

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

        batches = BatchStore(
            send_line, concurrency=batch_concurrency, state_dir=batch_state_dir,
            retention_s=batch_retention_s,
        )
    app.state.batches = batches
    if embeddings is None and hasattr(backend, "embed"):
        embeddings = EmbeddingService(backend.embed)
    app.state.embeddings = embeddings
    if rerank is None and hasattr(backend, "rerank"):
        rerank = RerankService(backend.rerank)
    app.state.rerank = rerank
    responses = responses if responses is not None else ResponseStore()
    app.state.responses = responses
    app.state.pdfs = pdfs
    if snapshot is not None and embeddings is not None and snapshot.embeddings is None:
        snapshot.attach_embeddings(embeddings.cache)
    if snapshot is not None and rerank is not None and rerank.mode != "off" and snapshot.rerank is None:
        snapshot.attach_rerank(rerank.cache)
    if snapshot is not None and semantic is not None and snapshot.semantic is None:
        snapshot.attach_semantic(semantic)
    if snapshot is not None and responses.max_entries > 0 and snapshot.responses is None:
        snapshot.attach_responses(responses)
    if snapshot is not None and isinstance(backend, CascadeBackend) and snapshot.cascade is None:
        snapshot.attach_cascade(backend)

    def owner_of(request: Request) -> str:
        return getattr(request.state, "tenant", "default")

    def cache_key(body: dict, request: Request) -> tuple[str, str]:
        """(key, semantic namespace) for this request under the cache scope."""
        key = request_key(body)
        if cache_scope == "tenant":
            owner = owner_of(request)
            return f"{owner}:{key}", owner
        return key, ""

    async def with_pdf_text(body: dict, request: Request) -> dict:
        """``body`` as the backend will get it, or :class:`BadRequest` if a
        PDF in it cannot be read."""
        if pdfs is None:
            return body
        try:
            return await read_pdfs(body, pdfs, owner_of(request) if cache_scope == "tenant" else "")
        except UnreadablePdf as exc:
            raise BadRequest(str(exc), "unreadable_pdf") from None

    def directives(request: Request) -> CacheDirectives:
        cc = parse_cache_control(request.headers)
        metrics.observe_directives(cc)
        return cc

    def lookup(key: str, category: str, cc: CacheDirectives) -> tuple[ChatResponse, float] | None:
        if not cc.lookup:
            cache.model.observe(key, category, cache.clock())  # still evidence of reuse
            return None
        return cache.lookup(key, category, max_age=cc.max_age)

    def store(key, body, response, category, owner, namespace, cc: CacheDirectives) -> None:
        if cc.no_store:
            return
        ttls = [t for t in (cc.ttl, cache_lifetime(response)) if t is not None]
        ttl = min(ttls, default=None)
        cache.put(key, response, category, owner=owner, ttl=ttl)
        # semantic entries never expire
        if semantic is not None and ttl is None and not is_completion(body):
            semantic.put(body, response, namespace)

    def reply_headers(outcome: str, age: float | None) -> dict[str, str]:
        headers = {"X-Softmaxx": outcome}
        if age is not None:
            headers["Age"] = str(int(age))
        return headers

    def charge(request: Request | None, outcome: str, usage: dict | None, model: str | None = None) -> None:
        if request is None:
            return
        if tenants is not None:
            tenants.record(request.state.tenant, outcome, (usage or {}).get("total_tokens", 0))
        if ledger is not None:
            ledger.record(owner_of(request), model, outcome, usage)

    def bill_aborted(request: Request, outcome: str, usage: dict, model: str | None) -> None:
        metrics.aborted_streams_billed += 1
        metrics.aborted_billed_tokens += usage.get("total_tokens", 0)
        charge(request, outcome, usage, model)

    def bill_cancelled(request: Request, call: asyncio.Task[ChatResponse]) -> None:
        """Charge a call that outlived the request that started it."""
        if not call.cancelled() and call.exception() is None:
            response = call.result()
            charge(request, "miss", response.get("usage"), response.get("model"))

    def check_budget(request: Request) -> None:
        """Backend-bound requests need budget left; cache answers never do."""
        if tenants is not None:
            tenants.check_budget(request.state.tenant)
        if ledger is not None:
            ledger.check_cap(owner_of(request))

    def priority_of(request: Request) -> str:
        return getattr(request.state, "priority", "interactive")

    def budget_for(request: Request) -> float | None:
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
        return None if priority_of(request) == "batch" else default_slo_s

    def deadline_for(request: Request) -> float | None:
        if scheduler is None:
            return None
        budget = budget_for(request)
        return None if budget is None else request.state.arrival + budget

    async def call_backend(body: dict, request: Request) -> ChatResponse:
        if scheduler is None:
            return await _timed_backend(body)
        async with scheduler.slot(deadline_for(request), priority_of(request)):
            return await _timed_backend(body)

    def enqueue(request: Request) -> Claim | None:
        """Queue a backend call others may join (None without a scheduler)."""
        if scheduler is None:
            return None
        return scheduler.enqueue(deadline_for(request), priority_of(request))

    def joinable(ticket: Ticket | None) -> bool:
        """False in the instant between a call being shed and its removal."""
        return ticket is None or ticket.state != "shed"

    def join(ticket: Ticket | None, request: Request) -> Claim | None:
        """Join a shared call with this request's own deadline and priority,
        so it neither waits at, nor is shed by, the first caller's."""
        if ticket is None:
            return None
        return ticket.join(deadline_for(request), priority_of(request))

    async def run_shared(call, ticket: Ticket | None):
        """Run ``call()`` once ``ticket`` has its slot, then free the slot."""
        if ticket is None:
            return await call()
        await ticket.granted()
        try:
            return await call()
        finally:
            scheduler.release(ticket.priority)

    async def _timed_backend(body: dict) -> ChatResponse:
        start = time.perf_counter()
        try:
            return await backend.complete(body)
        finally:
            metrics.backend_calls += 1
            metrics.backend_seconds += time.perf_counter() - start

    async def open_slot(request: Request):
        """Take a scheduler slot now (raising Overloaded before any bytes are
        sent); returns the callback that frees it."""
        if scheduler is None:
            return lambda: None
        priority = priority_of(request)
        await scheduler.acquire(deadline_for(request), priority)
        return lambda: scheduler.release(priority)

    def streamed_usage(body: dict, acc: StreamAccumulator) -> dict[str, Any]:
        """What a streamed call used: the server's own count, else an estimate."""
        return acc.usage or partial_usage(
            prompt_tokens(body), acc.generated_text(), acc.logprob_count or None, acc.spoken_tokens()
        )

    def stream_reply(chunks, outcome: str, body: dict, from_backend: bool = False,
                     on_complete=None, release=lambda: None, request: Request | None = None,
                     age: float | None = None, on_abort=None) -> StreamingResponse:
        """SSE response to ``body`` over an async or plain iterator of chunks.

        ``on_abort(accumulator)`` runs when the client disconnects before the
        end (not when the upstream fails), so backend work is still billed.
        An upstream that fails before its first chunk gets a plain error reply
        and counts as ``upstream_error``, like a request that is not streamed.
        """
        metrics.streams += 1
        start = time.perf_counter()
        source = chunks if hasattr(chunks, "__aiter__") else _aiter(chunks)
        show_usage = wants_usage(body)

        async def events():
            acc = StreamAccumulator()
            model = None
            broke = False
            try:
                while True:
                    try:
                        chunk = await anext(source)
                    except StopAsyncIteration:
                        break
                    except Exception:
                        broke = True
                        raise
                    model = chunk.get("model") or model
                    if not acc.chunks:
                        metrics.by_outcome[outcome] += 1
                        metrics.ttft.setdefault(outcome, LatencyHistogram()).observe(
                            time.perf_counter() - start
                        )
                    acc.add(chunk)
                    if not show_usage and chunk.get("usage") and not chunk.get("choices"):
                        continue  # clients that did not ask read choices[0] of every chunk
                    if honest_usage and chunk.get("usage") is not None:
                        chunk = {**chunk, "usage": served_usage(chunk["usage"], outcome, rate)}
                    yield sse(chunk)
                yield DONE
            except BaseException:  # client went away or upstream failed
                metrics.streams_aborted += 1
                if on_abort is not None and not broke:
                    # the client left: settle what the backend did for it
                    on_abort(acc)
                raise
            finally:
                if not acc.chunks and not broke:  # left, or empty stream
                    metrics.by_outcome[outcome] += 1
                aclose = getattr(source, "aclose", None)
                if aclose is not None:  # stop the upstream (or leave the fanout) now, not at GC
                    with anyio.CancelScope(shield=True):
                        await aclose()
                if from_backend:
                    metrics.backend_calls += 1
                    metrics.backend_seconds += time.perf_counter() - start
                release()
            if on_complete is not None and acc.complete:
                on_complete(acc.response())
            if outcome in ("hit", "semantic", "coalesced"):
                metrics.saved_tokens += (acc.usage or {}).get("total_tokens", 0)
            usage = streamed_usage(body, acc) if acc.complete else acc.usage
            charge(request, outcome, usage, model)

        return UpstreamStreamingResponse(
            events(),
            refused=upstream_failed,
            broken=lambda exc: sse({"error": upstream_broke(exc)}),
            media_type="text/event-stream",
            headers=reply_headers(outcome, age) | {"Cache-Control": "no-cache"},
        )

    async def streaming(body: dict, request: Request) -> StreamingResponse:
        if not is_cacheable(body):
            check_budget(request)
            release = await open_slot(request)

            def bill_partial(acc: StreamAccumulator) -> None:
                # the upstream stops with the client: bill what it generated
                usage = streamed_usage(body, acc)
                bill_aborted(request, "bypass", usage, acc.meta.get("model") or body.get("model"))

            return stream_reply(
                backend.stream(body), "bypass", body, from_backend=True, release=release,
                request=request, on_abort=bill_partial,
            )
        category = request.headers.get(CATEGORY_HEADER, "default")
        key, namespace = cache_key(body, request)
        owner = owner_of(request)
        cc = directives(request)
        found = lookup(key, category, cc)
        if found is not None:
            return stream_reply(
                response_to_chunks(found[0]), "hit", body, request=request, age=found[1]
            )
        if semantic is not None and cc.semantic_lookup and not is_completion(body):
            near = await semantic.lookup(body, namespace, category)
            if near is not None:
                return stream_reply(response_to_chunks(near[0]), "semantic", body, request=request)

        async def fanout_reply(
            fanout: StreamFanout, claim: Claim | None, first: bool
        ) -> StreamingResponse:
            """Relay a stream other requests may share, once it has a slot."""

            def bill_on_finish(_acc: StreamAccumulator | None = None) -> None:
                # the shared upstream call runs on (and is cached) without this
                # client, so it owes the full usage once the call finishes, or
                # what was generated if the call was cancelled as an orphan
                def settle(done: StreamFanout) -> None:
                    if done.error is None or done.orphaned:
                        usage = streamed_usage(body, done.accumulator)
                        bill_aborted(request, "miss", usage, done.accumulator.meta.get("model"))

                fanout.add_done_callback(settle)

            try:
                if claim is not None:  # shed with a 429 before any bytes are sent
                    await claim.wait()
            except asyncio.CancelledError:
                if claim.pays:
                    bill_on_finish()
                raise
            pays = first if claim is None else claim.pays
            return stream_reply(
                fanout.subscribe(), "miss" if pays else "coalesced", body, request=request,
                on_abort=bill_on_finish if pays else None,
            )

        if coalesce_streams:
            shared = stream_inflight.get(key)
            if shared is not None and joinable(shared[1]):
                return await fanout_reply(shared[0], join(shared[1], request), False)
            pending = inflight.get(key)
            if pending is not None and joinable(pending[1]):
                call, claim = pending[0], join(pending[1], request)
                if claim is not None:  # shed with a 429 before any bytes are sent
                    await claim.wait()
                pays = claim is not None and claim.pays
                return stream_reply(
                    _replay(asyncio.shield(call)), "miss" if pays else "coalesced", body,
                    request=request,
                    on_abort=lambda _acc: pays and call.add_done_callback(
                        lambda done: bill_cancelled(request, done)
                    ),
                )

        check_budget(request)
        claim = enqueue(request)
        ticket = None if claim is None else claim.ticket
        start = time.perf_counter()

        async def upstream():
            nonlocal start
            if ticket is not None:
                await ticket.granted()
            start = time.perf_counter()
            async for chunk in backend.stream(body):
                yield chunk

        def finish(done: StreamFanout) -> None:
            if key in stream_inflight and stream_inflight[key][0] is done:
                del stream_inflight[key]
            if ticket is not None and ticket.state != "started":
                return  # every client was shed while the call was queued
            metrics.backend_calls += 1
            metrics.backend_seconds += time.perf_counter() - start
            if ticket is not None:
                scheduler.release(ticket.priority)
            if done.error is None and done.accumulator.complete:
                store(key, body, done.accumulator.response(), category, owner, namespace, cc)

        def keep_orphan(_fanout: StreamFanout) -> bool:
            if orphan_policy == "finish":
                run_on = True
            elif orphan_policy == "cancel" or cc.no_store:
                run_on = False
            else:
                run_on = cache.model.probability(key, category).mean >= orphan_min_reuse
            metrics.orphans["finished" if run_on else "cancelled"] += 1
            return not run_on

        # registered while still queued, so identical requests join it there
        fanout = StreamFanout(upstream(), on_done=finish, on_orphan=keep_orphan)
        if coalesce_streams:
            stream_inflight[key] = (fanout, ticket)

        return await fanout_reply(fanout, claim, True)

    @app.exception_handler(Overloaded)
    async def shed(request: Request, exc: Overloaded) -> JSONResponse:
        metrics.by_outcome["shed"] += 1
        error = {"message": f"gateway overloaded ({exc.reason})", "type": "overloaded", "code": exc.reason}
        return JSONResponse(
            {"error": error},
            status_code=429,
            headers={"X-Softmaxx": "shed", "Retry-After": "1"},
        )

    @app.exception_handler(RateLimited)
    async def throttled(request: Request, exc: RateLimited) -> JSONResponse:
        metrics.by_outcome["throttled"] += 1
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
        metrics.by_outcome["throttled"] += 1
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

    def upstream_failed(exc: Exception) -> JSONResponse:
        """Every replica we tried failed: answer like an OpenAI server would
        (see :mod:`.errors`), and keep the details for the log."""
        metrics.by_outcome["upstream_error"] += 1
        log_failure("upstream failed", exc)
        failure = describe_failure(exc)
        return JSONResponse(
            {"error": failure.error},
            status_code=failure.status,
            headers={"X-Softmaxx": "upstream_error"} | failure.headers,
        )

    def upstream_broke(exc: Exception) -> dict[str, Any]:
        """The error to report inside a stream that has already begun."""
        log_failure("upstream failed mid-stream", exc)
        return describe_failure(exc).error

    def reply(
        response: ChatResponse, outcome: str, request: Request | None = None, age: float | None = None
    ) -> JSONResponse:
        metrics.by_outcome[outcome] += 1
        charge(request, outcome, response.get("usage"), response.get("model"))
        if outcome in ("hit", "semantic", "coalesced"):
            metrics.saved_tokens += response.get("usage", {}).get("total_tokens", 0)
        headers = reply_headers(outcome, age)
        if honest_usage and response.get("usage") is not None:
            headers |= usage_headers(response["usage"], outcome)
            response = served_response(response, outcome, rate)
        return JSONResponse(response, headers=headers)

    @app.middleware("http")
    async def time_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        outcome = response.headers.get("X-Softmaxx")
        if outcome is not None:
            metrics.latency.setdefault(outcome, LatencyHistogram()).observe(
                time.perf_counter() - start
            )
        return response

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        if request.url.path == "/v1/chat/completions":
            metrics.by_api["openai"] += 1
        try:
            return await _chat_completions(request)
        except UPSTREAM_ERRORS as exc:  # a stream's errors surface later, in its response
            return upstream_failed(exc)

    async def shared_reply(
        call: asyncio.Task[ChatResponse], claim: Claim | None, first: bool, request: Request
    ) -> JSONResponse:
        """Answer from a call other requests may share. The request that
        started it pays, unless it was shed: then the next one in line does."""

        def pays() -> bool:
            return first if claim is None else claim.pays

        try:
            if claim is not None:
                await claim.wait()
            response = await asyncio.shield(call)
        except asyncio.CancelledError:
            call.add_done_callback(lambda done: pays() and bill_cancelled(request, done))
            raise
        return reply(response, "miss" if pays() else "coalesced", request)

    async def _chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        request.state.arrival = scheduler.clock() if scheduler is not None else 0.0
        priority = request.headers.get(PRIORITY_HEADER, "interactive").strip().lower()
        if priority not in PRIORITIES:
            raise BadPriority(f"{PRIORITY_HEADER} must be one of {', '.join(PRIORITIES)}")
        request.state.priority = priority
        metrics.by_priority[priority] += 1
        if tenants is not None:
            request.state.tenant = tenants.identify(request.headers)
            if not getattr(request.state, "admitted", False):
                tenants.admit(request.state.tenant)
        body = await chat_request(request)
        current_category.set(request.headers.get(CATEGORY_HEADER, "default"))
        budget = budget_for(request)
        # On time.monotonic, the replica router's default clock (cost_slo routing).
        current_deadline.set(None if budget is None else time.monotonic() + budget)
        body = await with_pdf_text(body, request)  # its time counts towards the deadline
        metrics.requests += 1
        lint_count = len(lint_request(body))
        metrics.lint_findings += lint_count
        if body.get("stream"):
            return await streaming(body, request)
        if not is_cacheable(body):
            check_budget(request)
            return reply(await call_backend(body, request), "bypass", request)

        category = request.headers.get(CATEGORY_HEADER, "default")
        key, namespace = cache_key(body, request)
        owner = owner_of(request)
        cc = directives(request)
        found = lookup(key, category, cc)
        if found is not None:
            return reply(found[0], "hit", request, age=found[1])
        if semantic is not None and cc.semantic_lookup and not is_completion(body):
            near = await semantic.lookup(body, namespace, category)
            if near is not None:
                return reply(near[0], "semantic", request)

        pending = inflight.get(key)
        if pending is not None and joinable(pending[1]):
            return await shared_reply(pending[0], join(pending[1], request), False, request)
        shared = stream_inflight.get(key)
        if shared is not None and joinable(shared[1]):
            fanout, claim = shared[0], join(shared[1], request)
            if claim is not None:
                await claim.wait()
            pays = claim is not None and claim.pays
            return reply(await fanout.result(), "miss" if pays else "coalesced", request)

        check_budget(request)
        claim = enqueue(request)
        ticket = None if claim is None else claim.ticket

        def finish(done: asyncio.Task[ChatResponse]) -> None:
            if key in inflight and inflight[key][0] is done:
                del inflight[key]
            if not done.cancelled() and done.exception() is None:
                store(key, body, done.result(), category, owner, namespace, cc)

        # A task of its own: if this request is cancelled (a timeout around
        # it, say), the requests that joined the call still get the answer.
        call = asyncio.create_task(run_shared(lambda: _timed_backend(body), ticket))
        inflight[key] = (call, ticket)
        call.add_done_callback(finish)
        return await shared_reply(call, claim, True, request)

    def as_chat_request(request: Request, chat_body: dict, always_usage: bool = True) -> Request:
        """The same HTTP request re-addressed to the chat route with a chat
        body. Anthropic's ``x-api-key`` becomes a bearer token so tenant keys
        work unchanged; every gateway header passes through."""
        if always_usage and chat_body.get("stream"):  # these APIs report usage at the end
            chat_body = {**chat_body, "stream_options": {"include_usage": True}}
        raw = json.dumps(chat_body).encode()
        drop = {b"content-length", b"x-api-key"}
        headers = [(k, v) for k, v in request.scope["headers"] if k not in drop]
        key = request.headers.get("x-api-key")
        if key and "authorization" not in request.headers:
            headers.append((b"authorization", f"Bearer {key}".encode()))
        headers.append((b"content-length", str(len(raw)).encode()))
        sent = False

        async def receive():
            nonlocal sent
            if sent:
                return await request.receive()
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}

        return Request({**request.scope, "headers": headers}, receive)

    async def handled(inner: Request) -> Response:
        """Run the chat route, turning its exceptions into the responses the
        registered handlers would have sent (429 shed, 401, ...)."""
        try:
            return await chat_completions(inner)
        except Exception as exc:
            for cls in type(exc).__mro__:
                handler = app.exception_handlers.get(cls)
                if handler is not None and cls is not Exception:
                    return await handler(inner, exc)
            raise

    def passthrough_headers(response: Response) -> dict[str, str]:
        skip = {"content-length", "content-type"}
        return {k: v for k, v in response.headers.items() if k not in skip}

    async def sse_chunks(body_iterator) -> AsyncIterator[dict]:
        """The chat chunks inside a streamed chat reply."""
        buffer = ""
        async for piece in body_iterator:
            buffer += piece.decode() if isinstance(piece, bytes) else piece
            *lines, buffer = buffer.split("\n")
            for line in lines:
                chunk = parse_sse_line(line)
                if chunk is not None:
                    yield chunk

    async def completion_events(body_iterator) -> AsyncIterator[bytes]:
        stream = CompletionStream()
        async for chunk in sse_chunks(body_iterator):
            out = stream.feed(chunk)
            if out is not None:
                yield sse(out)
        yield DONE

    @app.post("/v1/completions", response_model=None)
    async def create_completion(request: Request) -> Response:
        """OpenAI's older Completions API: raw prompts, sent to the model
        server's own ``/completions``, served through the same exact cache,
        scheduler, router and billing as chat. The prompts of a list are
        served one by one, so those seen before are cache hits."""
        metrics.by_api["completions"] += 1
        body = await json_object(request)
        prompts = split_prompts(body)
        request.state.raw_prompt = True
        if body.get("stream"):
            if len(prompts) > 1:
                raise BadRequest("a streamed request takes one prompt; send one request per prompt")
            inner = as_chat_request(request, to_chat(body, prompts[0]), always_usage=False)
            response = await handled(inner)
            if not isinstance(response, StreamingResponse):
                return response
            return UpstreamStreamingResponse(
                completion_events(response.body_iterator),
                refused=upstream_failed,
                broken=lambda exc: sse({"error": upstream_broke(exc)}),
                media_type="text/event-stream", headers=passthrough_headers(response),
            )
        if tenants is not None and len(prompts) > 1:  # one request, however many prompts
            request.state.tenant = tenants.identify(request.headers)
            tenants.admit(request.state.tenant)
            request.state.admitted = True
        # A long list must not fill the scheduler's queue and shed itself.
        lanes = PROMPTS_AT_ONCE
        if scheduler is not None:
            lanes = max(1, min(lanes, scheduler.max_concurrency))
        lane = asyncio.Semaphore(lanes)

        async def answer(chat_body: dict) -> Response:
            async with lane:
                return await handled(as_chat_request(request, chat_body))

        responses = await asyncio.gather(*[answer(b) for b in [to_chat(body, p) for p in prompts]])
        failed = next((r for r in responses if r.status_code >= 400), None)
        if failed is not None:
            return failed
        replies = [reply_from_chat(json.loads(r.body)) for r in responses]
        out = replies[0] if len(replies) == 1 else join_replies(replies, answer_count(body))
        return JSONResponse(out, headers=joined_headers(responses))

    def joined_headers(responses: list[Response]) -> dict[str, str]:
        """Headers for a reply made of several: ``partial`` if they were not
        all served the same way, the age of the oldest, token counts summed."""
        headers = passthrough_headers(responses[0])
        if len(responses) == 1:
            return headers
        if len({r.headers["X-Softmaxx"] for r in responses}) > 1:
            headers["x-softmaxx"] = "partial"
        for name, combine in (("age", max), (BILLED_HEADER, sum), (SAVED_HEADER, sum)):
            values = [int(r.headers[name]) for r in responses if name in r.headers]
            if values:
                headers[name.lower()] = str(combine(values))
        return headers

    async def message_events(body_iterator, model: str, thinking: str) -> AsyncIterator[bytes]:
        stream = MessageStream(model, thinking)
        async for chunk in sse_chunks(body_iterator):
            for item in stream.feed(chunk):
                yield item
        for item in stream.finish():
            yield item

    def message_refused(exc: Exception) -> JSONResponse:
        failed = upstream_failed(exc)
        return JSONResponse(
            chat_error_to_message(failed.status_code, json.loads(failed.body)),
            status_code=failed.status_code, headers=passthrough_headers(failed),
        )

    @app.post("/v1/messages", response_model=None)
    async def create_message(request: Request) -> Response:
        """Anthropic Messages API: translated to a chat completion, served
        through the same caches, scheduler and router, translated back."""
        metrics.by_api["anthropic"] += 1
        try:
            body = await request.json()
            chat_body = messages_to_chat(body, reasoning_control)
            thinking = thinking_display(body)
        except (ValueError, BadMessagesRequest) as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        model = body["model"]
        response = await handled(as_chat_request(request, chat_body))
        headers = passthrough_headers(response) | {"anthropic-version": ANTHROPIC_VERSION}
        if isinstance(response, StreamingResponse):
            return UpstreamStreamingResponse(
                message_events(response.body_iterator, model, thinking),
                refused=message_refused,
                broken=lambda exc: event("error", chat_error_to_message(
                    describe_failure(exc).status, {"error": upstream_broke(exc)}
                )),
                media_type="text/event-stream", headers=headers,
            )
        data = json.loads(response.body)
        if response.status_code >= 400:
            out = chat_error_to_message(response.status_code, data)
        else:
            out = chat_to_message(data, model, thinking)
        return JSONResponse(out, status_code=response.status_code, headers=headers)

    async def response_events(body_iterator, stream: ResponseStream, keep) -> AsyncIterator[bytes]:
        started = False
        try:
            async for chunk in sse_chunks(body_iterator):
                for item in stream.feed(chunk):
                    started = True
                    yield item
        except UPSTREAM_ERRORS as exc:
            if not started:  # nothing sent yet: still time for an error status
                raise
            for item in stream.fail(upstream_broke(exc)["message"]):
                yield item
            return
        last = stream.finish()
        if stream.complete:  # before the client learns the id is final
            keep(stream.response)
        for item in last:
            yield item

    def response_owner(request: Request) -> str:
        return tenants.identify(request.headers) if tenants is not None else "default"

    @app.post("/v1/responses", response_model=None)
    async def create_response(request: Request) -> Response:
        """OpenAI Responses API: translated to a chat completion, served
        through the same caches, scheduler and router, translated back.
        ``previous_response_id`` continues a stored conversation."""
        metrics.by_api["responses"] += 1
        owner = response_owner(request)
        try:
            body = await request.json()
            history = None
            previous = body.get("previous_response_id") if isinstance(body, dict) else None
            if previous:
                found = responses.get(previous, owner)
                if found is None:
                    raise BadResponsesRequest(
                        f"Previous response with id '{previous}' not found.",
                        "previous_response_id", "previous_response_not_found",
                    )
                history = found.conversation
            chat_body, conversation = responses_to_chat(body, history, reasoning_control)
        except BadResponsesRequest as exc:
            return JSONResponse(responses_error(str(exc), exc.param, exc.code), status_code=400)
        except ValueError as exc:
            return JSONResponse(responses_error(f"invalid JSON: {exc}"), status_code=400)

        def keep(response: dict) -> None:
            if body.get("store") is not False:
                responses.put(response, conversation, owner)

        response_id, created = new_id("resp"), time.time()
        reply = await handled(as_chat_request(request, chat_body))
        headers = passthrough_headers(reply)
        if isinstance(reply, StreamingResponse):
            return UpstreamStreamingResponse(
                response_events(reply.body_iterator, ResponseStream(body, response_id, created), keep),
                refused=upstream_failed,
                broken=lambda exc: sse({"error": upstream_broke(exc)}),
                media_type="text/event-stream", headers=headers,
            )
        data = json.loads(reply.body)
        if reply.status_code < 400:
            data = chat_to_response(data, body, response_id, created)
            keep(data)
        return JSONResponse(data, status_code=reply.status_code, headers=headers)

    def no_response(response_id: str) -> JSONResponse:
        return JSONResponse(
            responses_error(f"Response with id '{response_id}' not found."), status_code=404
        )

    @app.get("/v1/responses/{response_id}")
    async def get_response(response_id: str, request: Request) -> JSONResponse:
        found = responses.get(response_id, response_owner(request))
        return no_response(response_id) if found is None else JSONResponse(found.response)

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(response_id: str, request: Request) -> JSONResponse:
        if not responses.delete(response_id, response_owner(request)):
            return no_response(response_id)
        return JSONResponse({"id": response_id, "object": "response", "deleted": True})

    @app.post("/v1/messages/count_tokens")
    async def count_message_tokens(request: Request) -> JSONResponse:
        """Anthropic ``messages.count_tokens``: ``{"input_tokens": n}`` for a
        Messages request, tools included, without running the model.
        ``X-Softmaxx-Token-Count: exact|estimate`` says whether the model server
        counted them.

        ``X-Softmaxx-Preview: hit|miss|bypass`` says whether the same
        request sent to ``/v1/messages`` now would be served from the exact
        cache (``Age`` on a hit), i.e. cost no backend tokens. The preview is
        read-only, so it never counts as reuse evidence."""
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise BadMessagesRequest("body must be a JSON object")
            # max_tokens is optional here; it still shapes the cache key.
            chat_body = messages_to_chat({"max_tokens": 1, **body}, reasoning_control)
        except (ValueError, BadMessagesRequest) as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        inner = as_chat_request(request, chat_body)
        if tenants is not None:
            try:
                inner.state.tenant = tenants.identify(inner.headers)
            except UnknownKey as exc:
                status = 401
                return JSONResponse(error_body(status, str(exc)), status_code=status)
        try:
            chat_body = await with_pdf_text(chat_body, inner)
        except BadRequest as exc:
            return JSONResponse(error_body(400, str(exc)), status_code=400)
        cc = parse_cache_control(request.headers)
        age = None
        if not (cc.lookup and is_cacheable(chat_body)):
            preview = "bypass"
        else:
            age = cache.peek(cache_key(chat_body, inner)[0], max_age=cc.max_age)
            preview = "miss" if age is None else "hit"
        metrics.count_preview[preview] += 1
        headers = {"X-Softmaxx-Preview": preview}
        if age is not None:
            headers["Age"] = str(int(age))
        n_prompt, exact = await count_prompt(backend, chat_body)
        headers["X-Softmaxx-Token-Count"] = "exact" if exact else "estimate"
        return JSONResponse({"input_tokens": n_prompt}, headers=headers)

    def bad_quote(message: str) -> JSONResponse:
        error = {"message": message, "type": "invalid_request_error", "code": "invalid_request"}
        return JSONResponse({"error": error}, status_code=400)

    @app.post("/v1/chat/completions/quote")
    async def quote_chat(request: Request) -> JSONResponse:
        """Price a chat request before sending it: prompt tokens, whether the
        same request sent now would be answered without the backend (exact
        cache ``hit`` with ``Age``, or ``coalesced`` onto an identical call in
        flight), and, with a spend ledger, the dollars it would bill (input
        exact, output at its ``max_tokens`` bound) against the tenant's daily
        cap. Read-only: nothing is booked, admitted or counted as reuse."""
        if tenants is not None:
            request.state.tenant = tenants.identify(request.headers)
        try:
            body = await request.json()
        except ValueError as exc:
            return bad_quote(f"invalid JSON: {exc}")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return bad_quote("body must be a chat request with messages")
        body = await with_pdf_text(body, request)
        cc = parse_cache_control(request.headers)
        age = None
        if not (cc.lookup and is_cacheable(body)):
            preview = "bypass"
        else:
            key = cache_key(body, request)[0]
            age = cache.peek(key, max_age=cc.max_age)
            if age is not None:
                preview = "hit"
            elif (key in inflight or key in stream_inflight) and (coalesce_streams or not body.get("stream")):
                preview = "coalesced"
            else:
                preview = "miss"
        metrics.quote_preview[preview] += 1
        n_prompt, exact = await count_prompt(backend, body)
        bound = body.get("max_completion_tokens", body.get("max_tokens"))
        bound = int(bound) if isinstance(bound, (int, float)) else None
        answers = answer_count(body)  # the bound is per answer
        out = {
            "object": "chat.completion.quote",
            "model": body.get("model"),
            "cache": preview,
            "prompt_tokens": n_prompt,
            "prompt_tokens_exact": exact,
            "max_completion_tokens": bound,
            "n": answers,
            "cost": None,
        }
        if age is not None:
            out["age"] = int(age)
        if ledger is not None:
            out["cost"] = ledger.quote(
                owner_of(request), body.get("model"), n_prompt,
                None if bound is None else bound * answers,
                cached=preview in ("hit", "coalesced"),
            )
        headers = {"X-Softmaxx-Preview": preview}
        if age is not None:
            headers["Age"] = str(int(age))
        return JSONResponse(out, headers=headers)

    @app.exception_handler(BadEmbeddingRequest)
    async def bad_embedding(request: Request, exc: BadEmbeddingRequest) -> JSONResponse:
        error = {"message": str(exc), "type": "invalid_request_error", "code": "invalid_input"}
        return JSONResponse({"error": error}, status_code=400)

    async def per_item_reply(request: Request, serve, call) -> JSONResponse:
        """Answer a request whose items are cached one by one. ``serve(body,
        namespace, use_cache, upstream=, admit=, join=)`` is the service and
        ``call`` the backend method that computes missing items. The reply says
        ``X-Softmaxx: hit|coalesced|partial|miss|bypass`` and
        ``X-Softmaxx-Inputs-Cached: <served without upstream>/<inputs>``."""
        request.state.arrival = scheduler.clock() if scheduler is not None else 0.0
        priority = request.headers.get(PRIORITY_HEADER, "interactive").strip().lower()
        if priority not in PRIORITIES:
            raise BadPriority(f"{PRIORITY_HEADER} must be one of {', '.join(PRIORITIES)}")
        request.state.priority = priority
        if tenants is not None:
            request.state.tenant = tenants.identify(request.headers)
            tenants.admit(request.state.tenant)
        body = await json_object(request)
        budget_for(request)  # a bad deadline header is refused before anything is queued
        cc = directives(request)
        use_cache = cc.lookup and not cc.no_store

        def admit() -> Claim | None:
            check_budget(request)
            return enqueue(request)

        async def upstream(up_body: dict, ticket: Ticket | None) -> dict:
            return await run_shared(lambda: _timed_call(call, up_body), ticket)

        namespace = owner_of(request) if cache_scope == "tenant" else ""
        try:
            resp, out = await serve(
                body, namespace, use_cache,
                upstream=upstream, admit=admit, join=lambda ticket: join(ticket, request),
            )
        except UPSTREAM_ERRORS as exc:
            return upstream_failed(exc)
        label = out.label if use_cache else "bypass"
        if tenants is not None:
            tenants.record(request.state.tenant, label, out.upstream_tokens)
        if ledger is not None:
            usage = {"prompt_tokens": out.upstream_tokens, "total_tokens": out.upstream_tokens}
            ledger.record(owner_of(request), body.get("model"), label, usage)
        headers = reply_headers(label, None)
        headers["X-Softmaxx-Inputs-Cached"] = f"{out.inputs - out.upstream}/{out.inputs}"
        return JSONResponse(resp, headers=headers)

    async def _timed_call(call, body: dict) -> dict:
        start = time.perf_counter()
        try:
            return await call(body)
        finally:
            metrics.backend_calls += 1
            metrics.backend_seconds += time.perf_counter() - start

    def not_served(what: str) -> JSONResponse:
        error = {"message": f"the backend does not serve {what}", "type": "invalid_request_error"}
        return JSONResponse({"error": error}, status_code=404)

    @app.post("/v1/embeddings", response_model=None)
    async def create_embeddings(request: Request) -> JSONResponse:
        """OpenAI ``embeddings.create`` with a per-input cache."""
        if embeddings is None:
            return not_served("embeddings")
        return await per_item_reply(request, embeddings.embed, backend.embed)  # type: ignore[attr-defined]

    @app.post("/rerank", response_model=None)
    @app.post("/v1/rerank", response_model=None)
    @app.post("/v2/rerank", response_model=None)
    async def create_rerank(request: Request) -> JSONResponse:
        """Rerank as vLLM, Jina and Cohere serve it, with a cache of scores
        per query and document. ``/v2`` is Cohere's, whose replies leave the
        documents out unless asked."""
        if rerank is None:
            return not_served("reranking")
        serve = partial(rerank.rerank, show_documents=not request.url.path.endswith("/v2/rerank"))
        return await per_item_reply(request, serve, backend.rerank)  # type: ignore[attr-defined]

    @app.post("/score", response_model=None)
    @app.post("/v1/score", response_model=None)
    async def create_score(request: Request) -> JSONResponse:
        """vLLM's score API: a score per pair of texts, from the cache that
        reranking fills."""
        if rerank is None or not hasattr(backend, "score"):
            return not_served("scoring")
        return await per_item_reply(request, rerank.score, backend.score)

    @app.post("/v1/lint")
    async def lint(request: Request) -> dict[str, Any]:
        """Check a chat request's layout for prefix-cache busters."""
        findings = lint_request(await chat_request(request))
        return {"findings": [f.as_dict() for f in findings], "cache_friendly": not findings}

    def check_operator(request: Request) -> None:
        """``/stats`` and ``/metrics`` name tenants and count what they do. They
        are open on a gateway without keys; otherwise they take the metrics token
        or the key of a ledger admin."""
        token = request.headers.get("authorization", "")
        if metrics_token and hmac.compare_digest(token.encode(), f"Bearer {metrics_token}".encode()):
            return
        if tenants is not None and tenants.api_keys is not None:
            if tenants.identify(request.headers) in ledger_admins:
                return
        elif not metrics_token:
            return
        raise UnknownKey("this page needs the metrics token or a ledger admin's key")

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus(request: Request) -> str:
        check_operator(request)
        return render_prometheus(
            metrics,
            cache,
            scheduler,
            router=getattr(backend, "stats", None),
            tenants=tenants,
            cascade=getattr(backend, "cascade_stats", None),
            snapshot=snapshot,
            batches=batches,
            embeddings=embeddings,
            rerank=rerank,
            semantic=semantic,
            ledger=ledger,
            journal=journal,
            drain=drain,
            pdfs=pdfs,
        )

    if ledger is not None:
        register_usage_route(app, ledger, tenants, ledger_admins)

    async def served_models() -> list[str]:
        if models is not None:
            return list(dict.fromkeys(models))
        return await list_models(backend)

    def model_card(model_id: str) -> dict[str, Any]:
        return {"id": model_id, "object": "model", "created": 0, "owned_by": "softmaxx"}

    @app.get("/v1/models", response_model=None)
    async def list_served_models() -> dict[str, Any] | JSONResponse:
        """OpenAI ``models.list``: what clients may put in ``model``."""
        try:
            ids = await served_models()
        except UPSTREAM_ERRORS as exc:
            return upstream_failed(exc)
        return {"object": "list", "data": [model_card(m) for m in ids]}

    @app.get("/v1/models/{model_id:path}", response_model=None)
    async def retrieve_model(model_id: str) -> dict[str, Any] | JSONResponse:
        try:
            ids = await served_models()
        except UPSTREAM_ERRORS as exc:
            return upstream_failed(exc)
        if model_id not in ids:
            error = {
                "message": f"The model '{model_id}' does not exist",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
            return JSONResponse({"error": error}, status_code=404)
        return model_card(model_id)

    if batches is not None:
        register_batch_routes(app, batches, tenants)
        register_message_batch_routes(app, batches, tenants)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process answers. Stays 200 while draining, so an
        orchestrator does not kill a gateway that is finishing its streams."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Readiness: 503 once draining, so load balancers stop sending."""
        if drain.draining:
            return JSONResponse(
                {"status": "draining", "in_flight": drain.in_flight}, status_code=503
            )
        return JSONResponse({"status": "ready"})

    @app.get("/stats")
    async def stats(request: Request) -> dict[str, Any]:
        check_operator(request)
        out: dict[str, Any] = {"version": __version__}
        out |= {"gateway": metrics.as_dict(), "cache": cache.stats(), "drain": drain.stats()}
        out["responses"] = {"stored": len(responses), "max_entries": responses.max_entries}
        if scheduler is not None:
            out["scheduler"] = scheduler.stats()
        if hasattr(backend, "stats"):  # e.g. a ReplicaRouter
            out["router"] = backend.stats()
        if hasattr(backend, "cascade_stats"):
            out["cascade"] = backend.cascade_stats()
        if tenants is not None:
            out["tenants"] = tenants.stats()
        if snapshot is not None:
            out["snapshot"] = snapshot.stats()
        if batches is not None:
            out["batches"] = batches.stats()
        if embeddings is not None:
            out["embeddings"] = embeddings.stats()
        if rerank is not None:
            out["rerank"] = {"mode": rerank.mode, **rerank.stats()}
        if semantic is not None:
            out["semantic"] = semantic.stats()
        if pdfs is not None:
            out["pdfs"] = pdfs.stats()
        if ledger is not None:
            out["ledger"] = {
                t: {**ledger.totals(t), "budget": ledger.budget(t)}
                for t in ledger.tenants()
            } | {"refused": ledger.refused}
        if journal is not None:
            out["ledger_journal"] = journal.stats()
        return out

    if max_body_bytes is not None:
        app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes)
    app.add_middleware(DrainMiddleware, state=drain)  # added last, so outermost
    return app


def render_prometheus(
    metrics: GatewayMetrics,
    cache: ResponseCache,
    scheduler: DeadlineScheduler | None = None,
    router: Any = None,
    tenants: TenantLimiter | None = None,
    snapshot: CacheSnapshotter | None = None,
    cascade: Any = None,
    batches: BatchStore | None = None,
    embeddings: EmbeddingService | None = None,
    rerank: RerankService | None = None,
    semantic: SemanticCache | None = None,
    ledger: SpendLedger | None = None,
    journal: LedgerJournal | None = None,
    drain: DrainState | None = None,
    pdfs: PdfReader | None = None,
) -> str:
    """Metrics in the Prometheus text exposition format."""
    lines = [
        "# HELP softmaxx_build_info Always 1, labelled with the running version.",
        "# TYPE softmaxx_build_info gauge",
        f'softmaxx_build_info{{version="{__version__}"}} 1',
        "# HELP softmaxx_requests_total Chat completion requests by cache outcome.",
        "# TYPE softmaxx_requests_total counter",
    ]
    for outcome, n in metrics.by_outcome.items():
        lines.append(f'softmaxx_requests_total{{outcome="{outcome}"}} {n}')
    lines += [
        "# HELP softmaxx_priority_requests_total Chat completion requests by priority class.",
        "# TYPE softmaxx_priority_requests_total counter",
    ]
    for priority, n in metrics.by_priority.items():
        lines.append(f'softmaxx_priority_requests_total{{priority="{priority}"}} {n}')
    lines += [
        "# HELP softmaxx_api_requests_total Requests by client API (openai chat, anthropic messages, openai responses).",
        "# TYPE softmaxx_api_requests_total counter",
        *(f'softmaxx_api_requests_total{{api="{api}"}} {n}' for api, n in metrics.by_api.items()),
        "# HELP softmaxx_count_tokens_total Token-count calls by cache preview.",
        "# TYPE softmaxx_count_tokens_total counter",
        *(f'softmaxx_count_tokens_total{{preview="{k}"}} {n}' for k, n in metrics.count_preview.items()),
        "# HELP softmaxx_quotes_total Chat cost quotes by cache preview.",
        "# TYPE softmaxx_quotes_total counter",
        *(f'softmaxx_quotes_total{{preview="{k}"}} {n}' for k, n in metrics.quote_preview.items()),
    ]
    c = cache.stats()
    lines += [
        "# HELP softmaxx_backend_calls_total Requests forwarded to the backend.",
        "# TYPE softmaxx_backend_calls_total counter",
        f"softmaxx_backend_calls_total {metrics.backend_calls}",
        "# HELP softmaxx_backend_seconds_total Time spent waiting on the backend.",
        "# TYPE softmaxx_backend_seconds_total counter",
        f"softmaxx_backend_seconds_total {metrics.backend_seconds:.6f}",
        "# HELP softmaxx_saved_tokens_total Tokens served without a backend call.",
        "# TYPE softmaxx_saved_tokens_total counter",
        f"softmaxx_saved_tokens_total {metrics.saved_tokens}",
        "# HELP softmaxx_cache_entries Responses currently cached.",
        "# TYPE softmaxx_cache_entries gauge",
        f"softmaxx_cache_entries {c['entries']}",
        "# HELP softmaxx_admission_rejected_total Responses the admission policy skipped.",
        "# TYPE softmaxx_admission_rejected_total counter",
        f"softmaxx_admission_rejected_total {c['rejected']}",
        "# HELP softmaxx_cache_evicted_total Cached responses evicted for space.",
        "# TYPE softmaxx_cache_evicted_total counter",
        f"softmaxx_cache_evicted_total {c['evicted']}",
        "# HELP softmaxx_cache_owner_entries Cached responses per owning tenant.",
        "# TYPE softmaxx_cache_owner_entries gauge",
        *(f'softmaxx_cache_owner_entries{{owner="{o}"}} {n}' for o, n in c["owners"].items()),
        "# HELP softmaxx_lint_findings_total Cache-busting prompt layouts seen.",
        "# TYPE softmaxx_lint_findings_total counter",
        f"softmaxx_lint_findings_total {metrics.lint_findings}",
        "# HELP softmaxx_cache_control_total Requests carrying each cache directive.",
        "# TYPE softmaxx_cache_control_total counter",
        *(
            f'softmaxx_cache_control_total{{directive="{d}"}} {n}'
            for d, n in metrics.cache_control.items()
        ),
        "# HELP softmaxx_cache_stale_total Cached answers refused as older than max-age.",
        "# TYPE softmaxx_cache_stale_total counter",
        f"softmaxx_cache_stale_total {c['stale']}",
        "# HELP softmaxx_saved_dollars_total Estimated backend spend avoided.",
        "# TYPE softmaxx_saved_dollars_total counter",
        f"softmaxx_saved_dollars_total {metrics.saved_dollars:.6f}",
    ]
    if scheduler is not None:
        st = scheduler.stats()
        lines += [
            "# HELP softmaxx_upstream_active Backend calls in flight.",
            "# TYPE softmaxx_upstream_active gauge",
            f"softmaxx_upstream_active {st['active']}",
            "# HELP softmaxx_queue_depth Requests waiting for a backend slot.",
            "# TYPE softmaxx_queue_depth gauge",
            f"softmaxx_queue_depth {st['queue_depth']}",
            "# HELP softmaxx_shed_total Requests refused by the scheduler.",
            "# TYPE softmaxx_shed_total counter",
            f'softmaxx_shed_total{{reason="queue_full"}} {st["shed_queue_full"]}',
            f'softmaxx_shed_total{{reason="deadline"}} {st["shed_deadline"]}',
            "# HELP softmaxx_queue_wait_seconds_total Time requests spent queued.",
            "# TYPE softmaxx_queue_wait_seconds_total counter",
            f"softmaxx_queue_wait_seconds_total {st['queue_wait_seconds']:.6f}",
            "# HELP softmaxx_batch_active Batch-priority backend calls in flight.",
            "# TYPE softmaxx_batch_active gauge",
            f"softmaxx_batch_active {st['active_batch']}",
            "# HELP softmaxx_batch_queue_depth Batch requests waiting for spare capacity.",
            "# TYPE softmaxx_batch_queue_depth gauge",
            f"softmaxx_batch_queue_depth {st['batch_queue_depth']}",
            "# HELP softmaxx_batch_promoted_total Queued batch calls an interactive request joined.",
            "# TYPE softmaxx_batch_promoted_total counter",
            f"softmaxx_batch_promoted_total {st['promoted']}",
        ]
    if router is not None:  # a ReplicaRouter's stats() method
        rs = router()
        lines += [
            "# HELP softmaxx_routed_total Backend calls per replica and route kind.",
            "# TYPE softmaxx_routed_total counter",
            f'softmaxx_routed_total{{route="affinity"}} {rs["affinity_routes"]}',
            f'softmaxx_routed_total{{route="balanced"}} {rs["balanced_routes"]}',
            f'softmaxx_routed_total{{route="in_slo"}} {rs.get("slo_routes", 0)}',
            f'softmaxx_routed_total{{route="slo_fallback"}} {rs.get("fallback_routes", 0)}',
            f'softmaxx_routed_total{{route="protected"}} {rs.get("protected_routes", 0)}',
            f'softmaxx_routed_total{{route="explore"}} {rs.get("explore_routes", 0)}',
            "# HELP softmaxx_router_cost_total Price x completion tokens of answered calls.",
            "# TYPE softmaxx_router_cost_total counter",
            f"softmaxx_router_cost_total {rs.get('cost', 0.0)}",
            "# HELP softmaxx_router_delay_inflicted_seconds_total Predicted delay "
            "routed calls added to calls already in flight.",
            "# TYPE softmaxx_router_delay_inflicted_seconds_total counter",
            "softmaxx_router_delay_inflicted_seconds_total "
            f"{rs.get('delay_inflicted_s', 0.0)}",
            "# HELP softmaxx_replica_requests_total Backend calls sent to each replica.",
            "# TYPE softmaxx_replica_requests_total counter",
        ] + [
            f'softmaxx_replica_requests_total{{replica="{i}"}} {r["requests"]}'
            for i, r in enumerate(rs["replicas"])
        ]
        lines += [
            "# HELP softmaxx_replica_healthy 1 if the replica takes traffic, 0 if ejected.",
            "# TYPE softmaxx_replica_healthy gauge",
        ] + [
            f'softmaxx_replica_healthy{{replica="{i}"}} {int(r["healthy"])}'
            for i, r in enumerate(rs["replicas"])
        ]
        lines += [
            "# HELP softmaxx_replica_failures_total Failed backend calls per replica.",
            "# TYPE softmaxx_replica_failures_total counter",
        ] + [
            f'softmaxx_replica_failures_total{{replica="{i}"}} {r["failures"]}'
            for i, r in enumerate(rs["replicas"])
        ]
        lines += [
            "# HELP softmaxx_replica_prompt_tokens_total Prompt tokens each replica was sent.",
            "# TYPE softmaxx_replica_prompt_tokens_total counter",
        ] + [
            f'softmaxx_replica_prompt_tokens_total{{replica="{i}"}} {r["prompt_tokens"]}'
            for i, r in enumerate(rs["replicas"])
        ]
        lines += [
            "# HELP softmaxx_replica_cached_tokens_total Prompt tokens each replica reports "
            "it had cached (absent for servers that do not say).",
            "# TYPE softmaxx_replica_cached_tokens_total counter",
        ] + [
            f'softmaxx_replica_cached_tokens_total{{replica="{i}"}} {r["cached_tokens"]}'
            for i, r in enumerate(rs["replicas"])
            if r["cached_tokens"] is not None
        ]
        lines += [
            "# HELP softmaxx_router_retries_total Calls retried on another replica.",
            "# TYPE softmaxx_router_retries_total counter",
            f"softmaxx_router_retries_total {rs['retries']}",
            "# HELP softmaxx_router_failed_total Requests that failed on every try.",
            "# TYPE softmaxx_router_failed_total counter",
            f"softmaxx_router_failed_total {rs['failed_requests']}",
        ]
        if rs.get("hedging"):
            hs = rs["hedging"]
            lines += [
                "# HELP softmaxx_hedges_total Hedged copies of slow calls, by outcome.",
                "# TYPE softmaxx_hedges_total counter",
                f'softmaxx_hedges_total{{outcome="won"}} {hs["hedge_wins"]}',
                f'softmaxx_hedges_total{{outcome="lost"}} {hs["hedges"] - hs["hedge_wins"]}',
                f'softmaxx_hedges_total{{outcome="over_budget"}} {hs["denied"]}',
            ]
    if tenants is not None:
        rows = tenants.stats()
        lines += [
            "# HELP softmaxx_tenant_requests_total Requests admitted per tenant.",
            "# TYPE softmaxx_tenant_requests_total counter",
        ] + [f'softmaxx_tenant_requests_total{{tenant="{t}"}} {r["requests"]}' for t, r in rows.items()]
        lines += [
            "# HELP softmaxx_tenant_throttled_total Requests refused by tenant limits.",
            "# TYPE softmaxx_tenant_throttled_total counter",
        ] + [f'softmaxx_tenant_throttled_total{{tenant="{t}"}} {r["throttled"]}' for t, r in rows.items()]
        lines += [
            "# HELP softmaxx_tenant_tokens_total Tokens per tenant, by who paid for them.",
            "# TYPE softmaxx_tenant_tokens_total counter",
        ]
        for t, r in rows.items():
            lines += [
                f'softmaxx_tenant_tokens_total{{tenant="{t}",source="backend"}} {r["backend_tokens"]}',
                f'softmaxx_tenant_tokens_total{{tenant="{t}",source="cache"}} {r["saved_tokens"]}',
            ]
    if ledger is not None:
        lines += [
            "# HELP softmaxx_tenant_dollars_total Dollars per tenant: billed by the backend or saved by caches.",
            "# TYPE softmaxx_tenant_dollars_total counter",
        ]
        for t in ledger.tenants():
            tot = ledger.totals(t)
            lines += [
                f'softmaxx_tenant_dollars_total{{tenant="{t}",kind="billed"}} {tot["billed_dollars"]}',
                f'softmaxx_tenant_dollars_total{{tenant="{t}",kind="saved"}} {tot["saved_dollars"]}',
            ]
        lines += [
            "# HELP softmaxx_spend_cap_refused_total Backend-bound requests refused by a dollar cap.",
            "# TYPE softmaxx_spend_cap_refused_total counter",
            f"softmaxx_spend_cap_refused_total {ledger.refused}",
        ]
    if journal is not None:
        lines += [
            "# HELP softmaxx_ledger_journal_flushes_total Appends of changed spend rows to the ledger journal.",
            "# TYPE softmaxx_ledger_journal_flushes_total counter",
            f"softmaxx_ledger_journal_flushes_total {journal.flushes}",
            "# HELP softmaxx_ledger_journal_failures_total Ledger or journal writes that failed (retried).",
            "# TYPE softmaxx_ledger_journal_failures_total counter",
            f"softmaxx_ledger_journal_failures_total {journal.failures}",
            "# HELP softmaxx_ledger_rows Spend rows held (per hour, or per day once folded).",
            "# TYPE softmaxx_ledger_rows gauge",
            f"softmaxx_ledger_rows {len(journal.ledger.rows)}",
        ]
    lines += [
        "# HELP softmaxx_streams_total Streaming (SSE) responses, and those cut short.",
        "# TYPE softmaxx_streams_total counter",
        f'softmaxx_streams_total{{state="started"}} {metrics.streams}',
        f'softmaxx_streams_total{{state="aborted"}} {metrics.streams_aborted}',
        "# HELP softmaxx_aborted_stream_billed_tokens_total Backend tokens billed for streams the client left early.",
        "# TYPE softmaxx_aborted_stream_billed_tokens_total counter",
        f"softmaxx_aborted_stream_billed_tokens_total {metrics.aborted_billed_tokens}",
        "# HELP softmaxx_orphaned_streams_total Shared streamed misses every client left, by fate.",
        "# TYPE softmaxx_orphaned_streams_total counter",
        *(f'softmaxx_orphaned_streams_total{{action="{k}"}} {v}' for k, v in metrics.orphans.items()),
    ]
    if snapshot is not None:
        lines += [
            "# HELP softmaxx_snapshot_restored_entries Cache entries restored at startup.",
            "# TYPE softmaxx_snapshot_restored_entries gauge",
            f"softmaxx_snapshot_restored_entries {snapshot.restored}",
            "# HELP softmaxx_snapshot_saves_total Cache snapshots written, and failures.",
            "# TYPE softmaxx_snapshot_saves_total counter",
            f'softmaxx_snapshot_saves_total{{result="ok"}} {snapshot.saves}',
            f'softmaxx_snapshot_saves_total{{result="failed"}} {snapshot.failures}',
            "# HELP softmaxx_snapshot_restored_embeddings Embedding vectors restored at startup.",
            "# TYPE softmaxx_snapshot_restored_embeddings gauge",
            f"softmaxx_snapshot_restored_embeddings {snapshot.embeddings_restored}",
            "# HELP softmaxx_snapshot_restored_rerank Rerank scores restored at startup.",
            "# TYPE softmaxx_snapshot_restored_rerank gauge",
            f"softmaxx_snapshot_restored_rerank {snapshot.rerank_restored}",
            "# HELP softmaxx_snapshot_restored_semantic Semantic cache entries and verifier bins restored at startup.",
            "# TYPE softmaxx_snapshot_restored_semantic gauge",
            f'softmaxx_snapshot_restored_semantic{{kind="entries"}} {snapshot.semantic_restored}',
            "softmaxx_snapshot_restored_semantic{kind=\"verifier_bins\"} "
            f"{snapshot.semantic.verifier_bins_restored if snapshot.semantic is not None else 0}",
            "# HELP softmaxx_snapshot_restored_responses Stored /v1/responses conversations restored at startup.",
            "# TYPE softmaxx_snapshot_restored_responses gauge",
            f"softmaxx_snapshot_restored_responses {snapshot.responses_restored}",
            "# HELP softmaxx_snapshot_restored_cascade Categories whose small-model record was restored at startup.",
            "# TYPE softmaxx_snapshot_restored_cascade gauge",
            f"softmaxx_snapshot_restored_cascade {snapshot.cascade_restored}",
        ]
    if batches is not None:
        bs = batches.stats()
        lines += [
            "# HELP softmaxx_batches Batch API batches by status.",
            "# TYPE softmaxx_batches gauge",
        ]
        lines += [f'softmaxx_batches{{status="{k}"}} {v}' for k, v in sorted(bs["batches"].items())]
        lines += [
            "# HELP softmaxx_batch_files Files the Batch API keeps: uploads, requests and results.",
            "# TYPE softmaxx_batch_files gauge",
            f"softmaxx_batch_files {bs['files']}",
            "# HELP softmaxx_batch_file_bytes Size of those files.",
            "# TYPE softmaxx_batch_file_bytes gauge",
            f"softmaxx_batch_file_bytes {bs['file_bytes']}",
            "# HELP softmaxx_batch_files_expired_total Files deleted at the end of their time.",
            "# TYPE softmaxx_batch_files_expired_total counter",
            f"softmaxx_batch_files_expired_total {bs['expired_files']}",
        ]
        lines += [
            "# HELP softmaxx_batch_lines_total Batch lines sent, by upstream status.",
            "# TYPE softmaxx_batch_lines_total counter",
        ]
        lines += [f'softmaxx_batch_lines_total{{status="{k}"}} {v}' for k, v in sorted(bs["lines"].items())]
        lines += [
            "# HELP softmaxx_batch_resumed_lines_total Batch lines after a restart: resent or kept from the journal.",
            "# TYPE softmaxx_batch_resumed_lines_total counter",
            f'softmaxx_batch_resumed_lines_total{{action="resent"}} {bs["resumed_lines"]}',
            f'softmaxx_batch_resumed_lines_total{{action="kept"}} {bs["skipped_lines"]}',
        ]
    if embeddings is not None:
        es = embeddings.stats()
        lines += [
            "# HELP softmaxx_embedding_inputs_total Embedding inputs by how they were served.",
            "# TYPE softmaxx_embedding_inputs_total counter",
        ]
        for k in ("hits", "coalesced", "duplicates", "upstream_inputs"):
            lines.append(f'softmaxx_embedding_inputs_total{{outcome="{k.removesuffix("_inputs")}"}} {es[k]}')
        lines += [
            "# HELP softmaxx_embedding_upstream_calls_total Upstream embedding calls.",
            "# TYPE softmaxx_embedding_upstream_calls_total counter",
            f"softmaxx_embedding_upstream_calls_total {es['upstream_calls']}",
            "# HELP softmaxx_embedding_cache_entries Cached embedding vectors.",
            "# TYPE softmaxx_embedding_cache_entries gauge",
            f"softmaxx_embedding_cache_entries {es['entries']}",
        ]
    if rerank is not None:
        rs = rerank.stats()
        lines += [
            "# HELP softmaxx_rerank_requests_total Requests for scores by API.",
            "# TYPE softmaxx_rerank_requests_total counter",
            f'softmaxx_rerank_requests_total{{api="rerank"}} {rs["requests"] - rs["score_requests"]}',
            f'softmaxx_rerank_requests_total{{api="score"}} {rs["score_requests"]}',
            "# HELP softmaxx_rerank_documents_total Documents to rank or score by how it was done.",
            "# TYPE softmaxx_rerank_documents_total counter",
        ]
        for k in ("hits", "coalesced", "duplicates", "upstream_inputs"):
            lines.append(f'softmaxx_rerank_documents_total{{outcome="{k.removesuffix("_inputs")}"}} {rs[k]}')
        lines += [
            "# HELP softmaxx_rerank_upstream_calls_total Upstream rerank calls.",
            "# TYPE softmaxx_rerank_upstream_calls_total counter",
            f"softmaxx_rerank_upstream_calls_total {rs['upstream_calls']}",
            "# HELP softmaxx_rerank_cache_entries Cached rerank scores.",
            "# TYPE softmaxx_rerank_cache_entries gauge",
            f"softmaxx_rerank_cache_entries {rs['entries']}",
        ]
    if semantic is not None and semantic.meaning is not None:
        es = semantic.meaning.stats()
        lines += [
            "# HELP softmaxx_semantic_embedding_requests_total Questions embedded to compare them by meaning.",
            "# TYPE softmaxx_semantic_embedding_requests_total counter",
            f'softmaxx_semantic_embedding_requests_total{{result="ok"}} {es["calls"] - es["errors"]}',
            f'softmaxx_semantic_embedding_requests_total{{result="error"}} {es["errors"]}',
            f'softmaxx_semantic_embedding_requests_total{{result="skipped"}} {es["skipped"]}',
            "# HELP softmaxx_semantic_embedding_seconds_total Time spent waiting for those embeddings.",
            "# TYPE softmaxx_semantic_embedding_seconds_total counter",
            f"softmaxx_semantic_embedding_seconds_total {es['seconds']}",
        ]
    if semantic is not None and semantic.verifier is not None:
        vs = semantic.verifier.stats()
        lines += [
            "# HELP softmaxx_semantic_decisions_total Verified semantic candidates by decision.",
            "# TYPE softmaxx_semantic_decisions_total counter",
        ]
        lines += [
            f'softmaxx_semantic_decisions_total{{decision="{d}"}} {n}'
            for d, n in vs["decisions"].items()
        ]
        lines += [
            "# HELP softmaxx_semantic_labels_total Candidates labelled by a backend answer.",
            "# TYPE softmaxx_semantic_labels_total counter",
        ]
        lines += [f'softmaxx_semantic_labels_total{{label="{k}"}} {n}' for k, n in vs["labels"].items()]
        lines += [
            "# HELP softmaxx_semantic_judge_info Judge that labels verified semantic candidates.",
            "# TYPE softmaxx_semantic_judge_info gauge",
            f'softmaxx_semantic_judge_info{{judge="{vs["judge"]}"}} 1',
        ]
        lines += [
            "# HELP softmaxx_semantic_threshold Lowest similarity served per category.",
            "# TYPE softmaxx_semantic_threshold gauge",
        ]
        lines += [
            f'softmaxx_semantic_threshold{{category="{c}"}} {t}'
            for c, t in vs["thresholds"].items() if t is not None
        ]
    if cascade is not None:  # a CascadeBackend's cascade_stats() method
        cs = cascade()
        lines += [
            "# HELP softmaxx_cascade_total Cascaded requests by how they were answered.",
            "# TYPE softmaxx_cascade_total counter",
            f'softmaxx_cascade_total{{route="small_accepted"}} {cs["small_accepted"]}',
            f'softmaxx_cascade_total{{route="escalated"}} {cs["escalated"]}',
            f'softmaxx_cascade_total{{route="direct_large"}} {cs["direct_large"]}',
            "# HELP softmaxx_cascade_format_rejected_total Small replies escalated only for "
            "breaking the request's JSON format or tool schemas.",
            "# TYPE softmaxx_cascade_format_rejected_total counter",
            f'softmaxx_cascade_format_rejected_total {cs["format_rejected"]}',
            "# HELP softmaxx_cascade_small_errors_total Small calls the large model took "
            "over: request refused by the small server, the server failed, or it was silent until "
            "the large model had answered.",
            "# TYPE softmaxx_cascade_small_errors_total counter",
            f'softmaxx_cascade_small_errors_total{{kind="refused"}} {cs["small_refused"]}',
            f'softmaxx_cascade_small_errors_total{{kind="failed"}} {cs["small_failed"]}',
            f'softmaxx_cascade_small_errors_total{{kind="overtaken"}} {cs["small_overtaken"]}',
            "# HELP softmaxx_cascade_large_early_total Large calls started while the small "
            "model was still silent.",
            "# TYPE softmaxx_cascade_large_early_total counter",
            f'softmaxx_cascade_large_early_total {cs["large_early"]}',
            "# HELP softmaxx_cascade_large_timed_total Large calls made only to learn how long "
            "the large model takes.",
            "# TYPE softmaxx_cascade_large_timed_total counter",
            f'softmaxx_cascade_large_timed_total {cs["large_timed"]}',
            "# HELP softmaxx_cascade_small_late_total Overtaken small calls left running that "
            "did answer: the small model is slow, not silent.",
            "# TYPE softmaxx_cascade_small_late_total counter",
            f'softmaxx_cascade_small_late_total {cs["small_late"]}',
            "# HELP softmaxx_cascade_small_too_slow_total Small replies that were used although "
            "they took longer than --cascade-max-slowdown allows.",
            "# TYPE softmaxx_cascade_small_too_slow_total counter",
            f'softmaxx_cascade_small_too_slow_total {cs["small_too_slow"]}',
            "# HELP softmaxx_cascade_small_paused_total Requests sent straight to the large "
            "model because the small one's server was failing.",
            "# TYPE softmaxx_cascade_small_paused_total counter",
            f'softmaxx_cascade_small_paused_total {cs["small_paused"]}',
            "# HELP softmaxx_cascade_small_healthy 0 while the small model is paused.",
            "# TYPE softmaxx_cascade_small_healthy gauge",
            f'softmaxx_cascade_small_healthy {int(cs["small_healthy"])}',
            "# HELP softmaxx_cascade_stream_total Early-commit small streams by outcome.",
            "# TYPE softmaxx_cascade_stream_total counter",
            f'softmaxx_cascade_stream_total{{outcome="committed"}} {cs["stream_committed"]}',
            f'softmaxx_cascade_stream_total{{outcome="aborted"}} {cs["stream_aborted"]}',
            "# HELP softmaxx_cascade_tokens_total Backend tokens spent per model tier.",
            "# TYPE softmaxx_cascade_tokens_total counter",
            f'softmaxx_cascade_tokens_total{{tier="small"}} {cs["small_tokens"]}',
            f'softmaxx_cascade_tokens_total{{tier="large"}} {cs["large_tokens"]}',
            "# HELP softmaxx_cascade_acceptance Posterior mean small-model acceptance.",
            "# TYPE softmaxx_cascade_acceptance gauge",
        ]
        lines += [
            f'softmaxx_cascade_acceptance{{category="{c}"}} {p}'
            for c, p in cs["acceptance"].items()
        ]
    lines += _histogram(
        "softmaxx_request_seconds",
        "Gateway latency by cache outcome (headers sent, for streams).",
        metrics.latency,
    )
    if drain is not None:
        lines += [
            "# HELP softmaxx_draining 1 once the gateway is shutting down and wants no new traffic.",
            "# TYPE softmaxx_draining gauge",
            f"softmaxx_draining {int(drain.draining)}",
            "# HELP softmaxx_http_in_flight API requests being answered, open streams included.",
            "# TYPE softmaxx_http_in_flight gauge",
            f"softmaxx_http_in_flight {drain.in_flight}",
        ]
    if pdfs is not None:
        lines += [
            "# HELP softmaxx_pdfs_total PDFs in requests: read, reused from an earlier request, or unreadable.",
            "# TYPE softmaxx_pdfs_total counter",
            f'softmaxx_pdfs_total{{result="read"}} {pdfs.read}',
            f'softmaxx_pdfs_total{{result="reused"}} {pdfs.reused}',
            f'softmaxx_pdfs_total{{result="failed"}} {pdfs.failed}',
            "# HELP softmaxx_pdf_read_seconds_total Time spent reading PDFs.",
            "# TYPE softmaxx_pdf_read_seconds_total counter",
            f"softmaxx_pdf_read_seconds_total {pdfs.seconds:.6f}",
        ]
    lines += _histogram(
        "softmaxx_ttft_seconds",
        "Time to first streamed chunk by cache outcome.",
        metrics.ttft,
    )
    return "\n".join(lines) + "\n"


def _histogram(name: str, help_text: str, by_outcome: dict[str, LatencyHistogram]) -> list[str]:
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
    for outcome, h in sorted(by_outcome.items()):
        for bound, count in zip(h.buckets, h.counts, strict=True):
            lines.append(f'{name}_bucket{{outcome="{outcome}",le="{bound}"}} {count}')
        lines += [
            f'{name}_bucket{{outcome="{outcome}",le="+Inf"}} {h.total}',
            f'{name}_sum{{outcome="{outcome}"}} {h.sum:.6f}',
            f'{name}_count{{outcome="{outcome}"}} {h.total}',
        ]
    return lines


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


def batch_line_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """What every line of a batch keeps of the request that created it."""
    kept = ("authorization", TENANT_HEADER, CATEGORY_HEADER)
    return {h: headers[h] for h in kept if h in headers} | {PRIORITY_HEADER: "batch"}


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

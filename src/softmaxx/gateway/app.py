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

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .. import __version__
from .backends import Backend
from .batches import RETENTION_S, BatchStore
from .body_limit import BodyLimitMiddleware
from .cascade import CascadeBackend
from .chat import ChatService
from .core import Gateway
from .dashboard import register_dashboard
from .drain import DrainMiddleware, DrainState
from .embeddings import EmbeddingService
from .ledger import SpendLedger
from .ledger_journal import LedgerJournal
from .metrics import GatewayMetrics, LatencyMiddleware
from .pdf_text import PdfReader
from .reasoning import DIALECTS
from .rerank import RerankService
from .response_cache import ResponseCache
from .responses import ResponseStore
from .routes.batches import line_sender, register_batch_routes, register_message_batch_routes
from .routes.chat import register_chat_routes
from .routes.completions import register_completion_routes
from .routes.errors import register_error_handlers
from .routes.messages import register_message_routes
from .routes.models import register_model_routes
from .routes.operator import register_operator_routes
from .routes.per_item import register_per_item_routes
from .routes.responses import register_response_routes
from .routes.usage import register_usage_route
from .scheduler import DeadlineScheduler
from .semantic import SemanticCache
from .shared_cache import SharedCache
from .snapshot import CacheSnapshotter
from .tenants import TenantLimiter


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
    batch_max_open: int | None = None,
    batch_max_stored_bytes: int | None = None,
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
    shared: SharedCache | None = None,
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
    ``batch_max_open`` and ``batch_max_stored_bytes`` limit the unfinished
    batches and the files of each tenant.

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
    read PDFs; without it they are sent on as they are.

    ``shared`` holds answers that several gateways share (:mod:`.shared_cache`);
    it is closed with the app."""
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
            if shared is not None:
                await shared.aclose()

    app = FastAPI(title="Softmaxx gateway", version=__version__, lifespan=lifespan)
    if embeddings is None and hasattr(backend, "embed"):
        embeddings = EmbeddingService(backend.embed)
    if rerank is None and hasattr(backend, "rerank"):
        rerank = RerankService(backend.rerank)
    responses = responses if responses is not None else ResponseStore()
    batches = None
    if batch_api:
        batches = BatchStore(
            line_sender(app), concurrency=batch_concurrency, state_dir=batch_state_dir,
            retention_s=batch_retention_s, max_open=batch_max_open,
            max_stored_bytes=batch_max_stored_bytes,
        )
    if snapshot is not None:
        fill_snapshot(snapshot, embeddings, rerank, semantic, responses, backend)
    gw = Gateway(
        backend=backend, cache=cache, metrics=GatewayMetrics(dollars_per_mtok), drain=DrainState(),
        responses=responses, semantic=semantic, scheduler=scheduler, default_slo_s=default_slo_s,
        tenants=tenants, cache_scope=cache_scope, ledger=ledger, journal=journal, snapshot=snapshot,
        shared=shared,
        pdfs=pdfs, embeddings=embeddings, rerank=rerank, batches=batches,
    )
    chat = ChatService(gw, coalesce_streams, honest_usage, orphan_policy, orphan_min_reuse)
    # For tests, and for programs that embed the gateway.
    for part in ("backend", "cache", "metrics", "semantic", "scheduler", "tenants", "ledger",
                 "drain", "batches", "embeddings", "rerank", "responses", "pdfs", "shared"):
        setattr(app.state, part, getattr(gw, part))

    register_error_handlers(app, gw)
    register_chat_routes(app, gw, chat)
    register_completion_routes(app, gw, chat)
    register_message_routes(app, gw, chat, reasoning_control)
    register_response_routes(app, gw, chat, reasoning_control)
    register_per_item_routes(app, gw)
    register_model_routes(app, gw, models)
    if batches is not None:
        register_batch_routes(app, batches, tenants)
        register_message_batch_routes(app, batches, tenants)
    if ledger is not None:
        register_usage_route(app, ledger, tenants, ledger_admins)
    register_operator_routes(app, gw, metrics_token, ledger_admins)
    register_dashboard(app)

    app.add_middleware(LatencyMiddleware, metrics=gw.metrics)
    if max_body_bytes is not None:
        app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes)
    app.add_middleware(DrainMiddleware, state=gw.drain)  # added last, so outermost
    return app


def fill_snapshot(
    snapshot: CacheSnapshotter,
    embeddings: EmbeddingService | None,
    rerank: RerankService | None,
    semantic: SemanticCache | None,
    responses: ResponseStore,
    backend: Backend,
) -> None:
    """Have ``snapshot`` keep everything worth restoring that it does not
    already name."""
    if embeddings is not None and snapshot.embeddings is None:
        snapshot.attach_embeddings(embeddings.cache)
    if rerank is not None and rerank.mode != "off" and snapshot.rerank is None:
        snapshot.attach_rerank(rerank.cache)
    if semantic is not None and snapshot.semantic is None:
        snapshot.attach_semantic(semantic)
    if responses.max_entries > 0 and snapshot.responses is None:
        snapshot.attach_responses(responses)
    if isinstance(backend, CascadeBackend) and snapshot.cascade is None:
        snapshot.attach_cascade(backend)

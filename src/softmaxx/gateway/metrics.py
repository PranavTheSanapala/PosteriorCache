"""What the gateway counts, and the page Prometheus reads it from."""

from __future__ import annotations

import time
from typing import Any

from .. import __version__
from .batches import BatchStore
from .cache_control import CacheDirectives
from .drain import DrainState
from .embeddings import EmbeddingService
from .ledger import SpendLedger
from .ledger_journal import LedgerJournal
from .pdf_text import PdfReader
from .rerank import RerankService
from .response_cache import ResponseCache
from .scheduler import DeadlineScheduler
from .semantic import SemanticCache
from .shared_cache import SharedCache
from .snapshot import CacheSnapshotter
from .tenants import TenantLimiter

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

    def within(self, share: float) -> float | None:
        """The bucket bound that ``share`` of the observations stayed within: an
        upper limit, not an estimate. None past the last bucket."""
        need = share * self.total
        return next((b for b, n in zip(self.buckets, self.counts, strict=True) if n >= need), None)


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
            "latency_within_s": {
                k: {"p50": h.within(0.5), "p95": h.within(0.95)}
                for k, h in self.latency.items() if h.total
            },
        }

    @property
    def saved_dollars(self) -> float:
        return self.saved_tokens * self.dollars_per_mtok / 1e6


class LatencyMiddleware:
    """Times each request until its reply starts, by cache outcome. It passes
    the reply's messages straight on: Starlette's ``BaseHTTPMiddleware`` sends
    every one through a queue, and answers for a client that left with an error."""

    def __init__(self, app, metrics: GatewayMetrics) -> None:
        self.app, self.metrics = app, metrics

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()

        async def timed_send(message) -> None:
            if message["type"] == "http.response.start":
                outcome = dict(message["headers"]).get(b"x-softmaxx")
                if outcome is not None:
                    self.metrics.latency.setdefault(outcome.decode(), LatencyHistogram()).observe(
                        time.perf_counter() - start
                    )
            await send(message)

        await self.app(scope, receive, timed_send)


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
    shared: SharedCache | None = None,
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
        *(f'softmaxx_cache_owner_entries{{owner="{_label(o)}"}} {n}' for o, n in c["owners"].items()),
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
    if shared is not None:
        sh = shared.stats()
        lines += [
            "# HELP softmaxx_shared_cache_up Whether the shared cache answered last time.",
            "# TYPE softmaxx_shared_cache_up gauge",
            f"softmaxx_shared_cache_up {int(sh['available'])}",
            "# HELP softmaxx_shared_cache_total What the shared cache was asked and how it went.",
            "# TYPE softmaxx_shared_cache_total counter",
            *(
                f'softmaxx_shared_cache_total{{event="{k}"}} {sh[k]}'
                for k in ("hits", "misses", "stored", "errors", "skipped")
            ),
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
            "# HELP softmaxx_batch_oldest_wait_seconds How long the batch request next in line has waited.",
            "# TYPE softmaxx_batch_oldest_wait_seconds gauge",
            f"softmaxx_batch_oldest_wait_seconds {st['batch_oldest_wait_seconds']}",
            "# HELP softmaxx_batch_overdue_total Batch calls started without spare capacity, having waited too long.",
            "# TYPE softmaxx_batch_overdue_total counter",
            f"softmaxx_batch_overdue_total {st['overdue_batch']}",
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
        ] + [f'softmaxx_tenant_requests_total{{tenant="{_label(t)}"}} {r["requests"]}' for t, r in rows.items()]
        lines += [
            "# HELP softmaxx_tenant_throttled_total Requests refused by tenant limits.",
            "# TYPE softmaxx_tenant_throttled_total counter",
        ] + [f'softmaxx_tenant_throttled_total{{tenant="{_label(t)}"}} {r["throttled"]}' for t, r in rows.items()]
        lines += [
            "# HELP softmaxx_tenant_tokens_total Tokens per tenant, by who paid for them.",
            "# TYPE softmaxx_tenant_tokens_total counter",
        ]
        for t, r in rows.items():
            lines += [
                f'softmaxx_tenant_tokens_total{{tenant="{_label(t)}",source="backend"}} {r["backend_tokens"]}',
                f'softmaxx_tenant_tokens_total{{tenant="{_label(t)}",source="cache"}} {r["saved_tokens"]}',
            ]
    if ledger is not None:
        lines += [
            "# HELP softmaxx_tenant_dollars_total Dollars per tenant: billed by the backend or saved by caches.",
            "# TYPE softmaxx_tenant_dollars_total counter",
        ]
        for t in ledger.tenants():
            tot = ledger.totals(t)
            lines += [
                f'softmaxx_tenant_dollars_total{{tenant="{_label(t)}",kind="billed"}} {tot["billed_dollars"]}',
                f'softmaxx_tenant_dollars_total{{tenant="{_label(t)}",kind="saved"}} {tot["saved_dollars"]}',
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
            "# HELP softmaxx_snapshot_restored_semantic Semantic cache entries restored at startup.",
            "# TYPE softmaxx_snapshot_restored_semantic gauge",
            f'softmaxx_snapshot_restored_semantic{{kind="entries"}} {snapshot.semantic_restored}',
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
    if cascade is not None:  # a CascadeBackend's cascade_stats() method
        cs = cascade()
        lines += [
            "# HELP softmaxx_cascade_total Cascaded requests by how they were answered.",
            "# TYPE softmaxx_cascade_total counter",
            f'softmaxx_cascade_total{{route="small_accepted"}} {cs["small_accepted"]}',
            f'softmaxx_cascade_total{{route="escalated"}} {cs["escalated"]}',
            f'softmaxx_cascade_total{{route="direct_large"}} {cs["direct_large"]}',
            "# HELP softmaxx_cascade_unchecked_total Requests sent straight to the large model "
            "because nothing could check a small reply (free text without a logprob bar).",
            "# TYPE softmaxx_cascade_unchecked_total counter",
            f'softmaxx_cascade_unchecked_total {cs["unchecked"]}',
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
            f'softmaxx_cascade_acceptance{{category="{_label(c)}"}} {p}'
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


def _label(value: str) -> str:
    """A label's value. Tenants and categories are named by request headers, and one
    quote in a name would make Prometheus refuse the whole page."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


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

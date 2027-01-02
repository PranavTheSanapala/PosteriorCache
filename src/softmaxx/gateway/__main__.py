"""Run the gateway: ``softmaxx-gateway --upstream http://localhost:8000/v1``."""

from __future__ import annotations

import argparse
import os
import sys

from ..costmodel import CostModel
from ..entrypoints import add_version_flag
from . import pdf_text
from .app import create_app
from .backends import MockBackend, OpenAICompatibleBackend
from .cascade import CASCADE_POLICIES, CascadeBackend
from .drain import serve
from .embeddings import EmbeddingCache, EmbeddingService
from .hedging import HedgePolicy
from .ledger import SpendLedger, parse_prices
from .reasoning import DIALECTS
from .rerank import RERANK_MODES, RerankCache, RerankService
from .response_cache import ResponseCache
from .responses import ResponseStore
from .router import POLICIES, ReplicaRouter
from .scheduler import (
    BATCH_CHAT_TOKENS,
    BATCH_PATIENCE_S,
    CHAT_QUIET_S,
    DeadlineScheduler,
    default_batch_beside_chat,
    default_batch_min_slots,
)
from .semantic import SemanticCache
from .shared_cache import SharedCache, connect
from .short_help import CommonHelp
from .snapshot import CacheSnapshotter
from .tenants import TenantLimiter, with_key_names


def positive_seconds(raw: str) -> float:
    value = float(raw)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return value


SMALL_TIMEOUT = 120.0  # seconds a cascade waits for its small model unless told otherwise

# Settings that change together for one kind of work. Each value has a measurement behind
# it (docs/results/profiles-real.md); a kind of work that needs none has no profile.
PROFILES: dict[str, dict[str, object]] = {
    "batch": {"batch_concurrency": 128, "upstream_timeout": 3600.0},
}


def load_config(path: str) -> dict:
    """Read gateway settings from a TOML file; keys match the CLI flags
    with dashes as underscores (``admission_threshold = 0.3``)."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        import tomli as tomllib
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return data.get("gateway", data)


def _model_ids(value: str | list[str] | None) -> list[str] | None:
    """``--served-models a,b`` or a TOML list ``served_models = ["a", "b"]``."""
    if value is None:
        return None
    items = value.split(",") if isinstance(value, str) else value
    return [m.strip() for m in items if m.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OpenAI-compatible caching gateway", add_help=False)
    p.add_argument("-h", "--help", action=CommonHelp, help="show the flags most people need")
    p.add_argument("--help-all", action="help", help="show every flag")
    add_version_flag(p)
    p.add_argument("--config", help="TOML file with gateway settings; flags override it")
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        help="other defaults for one kind of work; flags and --config override them. "
        + "; ".join(
            f"{name}: " + ", ".join(f"--{k.replace('_', '-')} {v:g}" for k, v in settings.items())
            for name, settings in sorted(PROFILES.items())
        ),
    )
    p.add_argument(
        "--upstream",
        default=os.environ.get("SOFTMAXX_UPSTREAM"),
        help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1), or 'mock' for a "
        "stand-in with made-up answers (also read from SOFTMAXX_UPSTREAM); "
        "a comma-separated list puts the replica router in front of several servers",
    )
    p.add_argument(
        "--upstream-timeout",
        type=positive_seconds,
        default=600.0,
        metavar="SECONDS",
        help="give up on an upstream that is silent this long: the whole wait for a plain "
        "reply, the gap between chunks for a streamed one (default: 600, as long as OpenAI's "
        "own client waits)",
    )
    p.add_argument(
        "--reasoning-control",
        choices=DIALECTS,
        default="off",
        help="how the upstream is told how much to reason, so that `thinking` and "
        "`output_config.effort` on /v1/messages take effect: openai (reasoning_effort), vllm "
        "or llamacpp (also a thinking token budget) or deepseek; off sends neither, for servers that "
        "refuse fields they do not know (default)",
    )
    p.add_argument(
        "--read-pdfs",
        action="store_true",
        help="send the text of PDFs to the upstream instead of the files, for model servers that "
        "cannot read PDFs; pictures and scans in them are lost (needs pypdfium2)",
    )
    p.add_argument(
        "--pdf-timeout",
        type=positive_seconds,
        default=20.0,
        metavar="SECONDS",
        help="with --read-pdfs, refuse a PDF that takes longer than this to read (default: 20)",
    )
    p.add_argument(
        "--route",
        choices=POLICIES,
        default="cache_aware",
        help="how misses are spread over several upstreams",
    )
    p.add_argument(
        "--fail-threshold",
        type=int,
        default=3,
        help="consecutive failures that take a server out of use: a replica among several "
        "upstreams, or the small model of a cascade",
    )
    p.add_argument(
        "--eject-seconds",
        type=float,
        default=10.0,
        help="how long such a server gets no traffic before it is tried again",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=2,
        help="with several upstreams: tries per request, retries going to another replica",
    )
    p.add_argument(
        "--hedge-quantile",
        type=float,
        default=0.0,
        help="with several upstreams: hedge a call still running after this latency "
        "quantile (e.g. 0.95) on a second replica; 0 turns hedging off",
    )
    p.add_argument(
        "--hedge-budget",
        type=float,
        default=0.05,
        help="with hedging: most extra backend calls, as a fraction of requests",
    )
    p.add_argument(
        "--replica-prices",
        help="with several upstreams: comma-separated price per output token of each "
        "replica (e.g. 3,1,1); --route cost_slo sends each request to the cheapest "
        "replica predicted to meet its deadline (header or --slo-ms)",
    )
    p.add_argument(
        "--delay-price",
        type=float,
        default=0.0,
        help="with --route cost_slo: price charged per second of slowdown a call would "
        "add to the calls already in a replica's batch (0 = ignore that externality)",
    )
    p.add_argument(
        "--protect-inflight",
        action="store_true",
        help="with --route cost_slo: skip a replica when the new call would push one of "
        "its on-time in-flight calls past its deadline",
    )
    p.add_argument(
        "--latency-feature",
        choices=("lifetime", "send"),
        default="lifetime",
        help="with --route cost_slo: fit each replica's latency on the mean concurrency a "
        "call ran under (lifetime, default) or on the count when it was sent (send)",
    )
    p.add_argument(
        "--explore-s",
        type=float,
        default=None,
        help="with --route cost_slo: send one probe to a replica predicted too slow whose "
        "latency model has not been updated for this many seconds",
    )
    p.add_argument(
        "--mock-replica-scales",
        help="with --mock-replicas: comma-separated slowdown factor per mock replica "
        "(e.g. 1,3,3), to model a mixed fleet",
    )
    p.add_argument(
        "--mock-replicas",
        type=int,
        default=1,
        help="with --upstream mock: number of mock replicas, each with its own KV prefix cache",
    )
    p.add_argument(
        "--cascade-small",
        help="cheap model's OpenAI-compatible base URL (or 'mock'): requests for "
        "--cascade-alias that ask for JSON or offer tools try it first, and go on to --upstream "
        "if the reply does not match the schema. Free text goes to --upstream, unless "
        "--cascade-min-logprob is set",
    )
    p.add_argument("--cascade-small-model", help="model name sent to the small upstream")
    p.add_argument("--cascade-large-model", help="model name sent to the large upstream")
    p.add_argument(
        "--cascade-alias", default="auto", help="model name clients use to ask for the cascade"
    )
    p.add_argument(
        "--cascade-cost-ratio",
        type=float,
        default=0.1,
        help="small model's price per token over the large model's",
    )
    p.add_argument("--cascade-policy", choices=CASCADE_POLICIES, default="posterior")
    p.add_argument(
        "--cascade-min-logprob",
        type=float,
        metavar="LOGPROB",
        help="also try the small model on free text, and escalate a reply whose mean token "
        "logprob is below this. A weak sign of a wrong answer: grade your own small model first. "
        "What is usual differs by model, see small_logprob in /stats (default: off)",
    )
    p.add_argument(
        "--cascade-stream-commit",
        type=int,
        default=0,
        help="for streamed requests, relay the small model live once this many confident "
        "tokens are seen (0 = wait for and judge the whole small reply); needs "
        "--cascade-min-logprob",
    )
    p.add_argument(
        "--cascade-trust-formats",
        action="store_true",
        help="do not check the small model's JSON and tool calls against the request's "
        "schemas before accepting them; for a small upstream that enforces schemas itself",
    )
    p.add_argument(
        "--cascade-small-timeout",
        type=positive_seconds,
        metavar="SECONDS",
        help="like --upstream-timeout, for the small upstream: how long a request waits for "
        "it before the large model takes over (default: --upstream-timeout, but at most "
        f"{SMALL_TIMEOUT:g}, so that the large model still has time to answer)",
    )
    p.add_argument(
        "--cascade-patience",
        type=float,
        default=2.0,
        metavar="TIMES",
        help="start the large model beside a small one that has been silent for this many "
        "times its usual wait (95th percentile per category, at least 0.25 s), and keep the "
        "first good answer (0 = wait for --cascade-small-timeout)",
    )
    p.add_argument(
        "--cascade-max-slowdown",
        type=float,
        default=3.0,
        metavar="TIMES",
        help="however slow the small model usually is, start the large one once it has been "
        "silent for this many times the large model's own usual time (95th percentile per "
        "category); a small model that keeps needing longer is paused (0 = no such limit)",
    )
    p.add_argument(
        "--cascade-time-large",
        type=float,
        default=0.02,
        metavar="SHARE",
        help="where the small model answers everything, send up to this share of the requests "
        "to the large one as well, only to learn its usual time for --cascade-max-slowdown; "
        "the first 20 calls per category (0 = never, also not to refresh it)",
    )
    p.add_argument(
        "--cascade-refresh-large",
        type=float,
        default=3600.0,
        metavar="SECONDS",
        help="go by the large model's times of the last SECONDS, so that the limit follows a "
        "large model that gets faster: 20 more timing calls per category in that time, on at "
        "most a tenth of --cascade-time-large (0 = go by all times, and time it only once)",
    )
    p.add_argument(
        "--cascade-restore-weight",
        type=float,
        default=1.0,
        metavar="W",
        help="with --cache-snapshot: weight of what was learned about the small model before a "
        "restart (1 keeps it all, <1 discounts it, e.g. after an upgrade under the same name; "
        "0 relearns). Another --cascade-small-model always starts afresh",
    )
    p.add_argument(
        "--mock-small-quality",
        type=float,
        default=0.7,
        help="with --cascade-small mock: share of prompts the mock small model answers well",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--drain-delay",
        type=float,
        default=0.0,
        help="on SIGTERM, seconds to keep accepting requests while /readyz answers 503, so "
        "load balancers move traffic away first (set it above their probe interval)",
    )
    p.add_argument(
        "--drain-timeout",
        type=int,
        default=20,
        help="seconds open requests get to finish at shutdown before they are cut off and "
        "the cache snapshot is saved (0: wait forever)",
    )
    p.add_argument("--max-entries", type=int, default=10_000)
    p.add_argument("--ttl", type=float, default=3600.0, help="cache entry lifetime, seconds")
    p.add_argument(
        "--admission-threshold",
        type=float,
        default=None,
        help="enable posterior admission: min reuse probability to cache a response",
    )
    p.add_argument("--reuse-horizon", type=float, default=300.0)
    p.add_argument(
        "--cache-scope",
        choices=("shared", "tenant"),
        default="shared",
        help="shared: tenants reuse each other's cached answers; tenant: isolate caches per tenant",
    )
    p.add_argument(
        "--batch-concurrency",
        type=int,
        default=16,
        help="OpenAI Batch API (/v1/files, /v1/batches): lines of one batch in flight; "
        "0 turns the Batch API off",
    )
    p.add_argument(
        "--embedding-cache-size",
        type=int,
        default=100_000,
        help="/v1/embeddings: vectors kept in the per-input LRU cache (default 100000)",
    )
    p.add_argument(
        "--rerank-cache",
        choices=RERANK_MODES,
        default="documents",
        help="/v1/rerank and /v1/score: keep a score per query and document (default), or per query and "
        "whole candidate list (lists; for rerankers that read the candidates together, "
        "such as jina-reranker-v3), or nothing (off)",
    )
    p.add_argument(
        "--rerank-cache-size",
        type=int,
        default=200_000,
        help="/v1/rerank and /v1/score: scores (with lists: lists of scores) kept (default 200000)",
    )
    p.add_argument(
        "--batch-state-dir",
        help="directory that makes Batch API files and batches durable; unfinished "
        "batches resume after a restart (default: in memory)",
    )
    p.add_argument(
        "--batch-file-days",
        type=float,
        default=30,
        metavar="DAYS",
        help="delete uploaded batch files and batch results after this many days "
        "(default 30; 0 = keep them until a client deletes them)",
    )
    p.add_argument(
        "--batch-max-open",
        type=int,
        default=100,
        metavar="N",
        help="batches one tenant may have unfinished at a time; one more gets a 429 (default 100; 0 = no limit)",
    )
    p.add_argument(
        "--batch-storage-mb",
        type=float,
        default=10_240,
        metavar="MB",
        help="batch files, results included, one tenant may have stored; past it uploads and new batches get a "
        "413 (default 10240; 0 = no limit). Without --batch-state-dir they are in memory: set it lower",
    )
    p.add_argument(
        "--served-models",
        help="comma-separated model ids for GET /v1/models (default: ask the upstream)",
    )
    p.add_argument(
        "--cache-fair-share",
        action="store_true",
        default=False,
        help="when full, evict from the tenant holding the most cache entries",
    )
    p.add_argument(
        "--shared-cache",
        default=os.environ.get("SOFTMAXX_SHARED_CACHE"),
        metavar="URL",
        help="Redis or Valkey, e.g. redis://cache:6379/0, where several gateways share their cached "
        "answers; only for gateways with the same model servers and settings (also read from "
        "SOFTMAXX_SHARED_CACHE, which keeps a password out of the process list)",
    )
    p.add_argument(
        "--cache-snapshot",
        default=None,
        metavar="PATH",
        help="persist the caches, stored /v1/responses conversations and what the model "
        "cascade learned here: restored at startup, saved periodically and on shutdown",
    )
    p.add_argument(
        "--snapshot-interval",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="seconds between cache snapshots (0: only on shutdown)",
    )
    p.add_argument(
        "--semantic-threshold",
        type=float,
        default=None,
        help="enable the semantic cache: min cosine similarity for a near-duplicate hit "
        "(0.95 if only --semantic-embeddings is given). Without that flag it compares spelling, "
        "not meaning. Some hits answer another question (measured in docs/results/semantic-real.md)",
    )
    p.add_argument(
        "--semantic-embeddings",
        default=None,
        metavar="URL",
        help="semantic cache: compare questions by meaning, with vectors from this server's "
        "/embeddings, e.g. http://localhost:8001/v1 (API key: SOFTMAXX_EMBEDDINGS_API_KEY). "
        "Users' questions are sent there. Needs the [semantic] extra",
    )
    p.add_argument(
        "--semantic-embedding-model",
        default=None,
        metavar="NAME",
        help="the embedding model's name on that server",
    )
    p.add_argument(
        "--price-per-mtok",
        type=float,
        default=0.0,
        help="backend price in $ per 1M tokens, to report dollars saved",
    )
    p.add_argument(
        "--response-store-size",
        type=int,
        default=10_000,
        help="/v1/responses answers kept for previous_response_id (0: keep none); "
        "with --cache-snapshot they survive restarts",
    )
    p.add_argument(
        "--response-store-days",
        type=float,
        default=30.0,
        help="days a stored response can still be continued or fetched",
    )
    p.add_argument(
        "--raw-usage",
        action="store_true",
        help="replay cached answers' original usage instead of reporting the prompt "
        "as cached tokens and billed/saved tokens per request",
    )
    p.add_argument(
        "--orphan-policy",
        choices=("finish", "cancel", "posterior"),
        default="finish",
        help="when every client of a streamed cacheable miss disconnects: finish the "
        "upstream call to cache it, cancel it, or finish only if the request is "
        "likely to repeat (posterior)",
    )
    p.add_argument(
        "--orphan-min-reuse",
        type=float,
        default=0.5,
        help="posterior reuse probability needed to finish an orphaned stream",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="enable the deadline scheduler: max backend calls in flight",
    )
    p.add_argument(
        "--max-queue", type=int, default=None, help="shed arrivals beyond this many waiting"
    )
    p.add_argument(
        "--batch-reserve",
        type=int,
        default=0,
        help="with --max-concurrency: backend slots that X-Softmaxx-Priority: batch "
        "requests may not use, kept free for interactive traffic",
    )
    p.add_argument(
        "--batch-min-slots",
        type=int,
        default=None,
        help="with --max-concurrency: backend slots that batch requests may hold even while "
        f"interactive ones wait, once the oldest has waited {BATCH_PATIENCE_S:.0f} s, so that an "
        "overloaded gateway still finishes batches (default: 1 from 8 slots up, else 0)",
    )
    p.add_argument(
        "--batch-beside-chat",
        type=int,
        default=None,
        help="with --max-concurrency: most backend slots batch requests may take while "
        f"interactive ones run or ran in the last {CHAT_QUIET_S:.0f} s, because every batch request "
        "slows down the chat beside it (default: a quarter of them; the value of "
        "--max-concurrency lifts the limit)",
    )
    p.add_argument(
        "--batch-chat-tokens",
        type=int,
        default=BATCH_CHAT_TOKENS,
        help="with --max-concurrency: while interactive requests run, start another batch "
        "request only if the prompts of all running ones have at most this many tokens "
        "together, because chat waits while the model server reads them; one may always run "
        "(default: %(default)s; raise it on a large GPU, which reads more in one step)",
    )
    p.add_argument(
        "--max-batch-queue",
        type=int,
        default=None,
        help="shed batch-priority arrivals beyond this many waiting (default: unbounded)",
    )
    p.add_argument(
        "--slo-ms",
        type=float,
        default=None,
        help="default deadline budget when no X-Softmaxx-Deadline-Ms header is sent",
    )
    p.add_argument("--mock-time-scale", type=float, default=1.0)
    p.add_argument(
        "--tenant-rps",
        type=float,
        default=None,
        help="per-tenant request rate limit (requests/s, cache hits included)",
    )
    p.add_argument("--tenant-burst", type=float, default=None, help="per-tenant burst size")
    p.add_argument(
        "--tenant-tpm",
        type=float,
        default=None,
        help="per-tenant backend token budget per minute (cache answers are free)",
    )
    p.add_argument(
        "--api-keys",
        type=_api_keys,
        default=None,
        help="comma list of key=tenant; when set, requests need a known bearer key "
        "(config file: an [gateway.api_keys] table)",
    )
    p.add_argument(
        "--metrics-token",
        default=None,
        help="bearer token that opens /stats and /metrics, for Prometheus. With --api-keys "
        "they are closed to everyone but this token and --ledger-admins",
    )
    p.add_argument(
        "--max-body-mb",
        type=float,
        default=100.0,
        help="refuse larger requests with a 413, batch file uploads included; 0 = no limit",
    )
    p.add_argument(
        "--usage-ledger",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="keep a per-tenant spend ledger served at GET /v1/usage; with PATH it is "
        "loaded at startup and saved on shutdown (also on with --model-prices or "
        "--tenant-daily-dollars)",
    )
    p.add_argument(
        "--ledger-interval",
        type=float,
        default=5.0,
        metavar="SECONDS",
        help="journal changed spend rows to PATH.journal this often, so a crash loses at "
        "most this much of a tenant's daily cap (0 = save on shutdown only)",
    )
    p.add_argument(
        "--ledger-hourly-days",
        type=int,
        default=31,
        metavar="DAYS",
        help="keep spend per hour for this many days, then per UTC day, so the ledger "
        "stays small and fast to load (0 = per hour forever)",
    )
    p.add_argument(
        "--model-prices",
        type=parse_prices,
        default=None,
        help="per-model $ per 1M tokens as model=input/output, comma list, matched by "
        "longest prefix (e.g. gpt-4o=2.5/10,gpt-4o-mini=0.15/0.6); other models use "
        "--price-per-mtok (config file: a [gateway.model_prices] table)",
    )
    p.add_argument(
        "--tenant-daily-dollars",
        type=float,
        default=None,
        help="per-tenant cap on backend spend per UTC day; over it, backend-bound "
        "requests get 429 spend_cap until midnight (cache answers stay free)",
    )
    p.add_argument(
        "--ledger-admins",
        default="",
        help="comma list of tenants whose keys may read every tenant's /v1/usage",
    )
    p.add_argument(
        "--tenant-caps",
        type=dict,
        default=None,
        help=argparse.SUPPRESS,  # config file only: {tenant = daily dollars}
    )
    p.add_argument(
        "--tenant-limits",
        type=dict,
        default=None,
        help=argparse.SUPPRESS,  # config file only: {tenant = {rps=..., burst=..., tokens_per_minute=...}}
    )
    return p


def _api_keys(value: str | dict) -> dict:
    if isinstance(value, dict):
        return value
    pairs = (item.split("=", 1) for item in value.split(",") if item.strip())
    return {key.strip(): tenant.strip() for key, tenant in pairs}


def _floats(value, n: int, flag: str) -> list[float] | None:
    """Parse a comma-separated list of ``n`` floats (None when unset)."""
    if value is None:
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    out = [float(x) for x in items if str(x).strip()]
    if len(out) != n:
        raise SystemExit(f"{flag} needs {n} values, got {len(out)}")
    return out


def _meaning(args: argparse.Namespace):
    """The client of the embedding server that ``--semantic-embeddings`` names."""
    if not args.semantic_embedding_model:
        raise SystemExit("--semantic-embeddings needs --semantic-embedding-model NAME")
    try:
        from .meaning import ServerEmbedder
    except ImportError:
        raise SystemExit("--semantic-embeddings needs numpy. Install it with: pip install numpy") from None
    server = OpenAICompatibleBackend(
        args.semantic_embeddings, os.environ.get("SOFTMAXX_EMBEDDINGS_API_KEY")
    )
    return ServerEmbedder(server.embed, args.semantic_embedding_model)


def _shared_cache(url: str) -> SharedCache:
    try:
        return SharedCache(connect(url))
    except ImportError:
        raise SystemExit("--shared-cache needs redis. Install it with: pip install 'redis>=5.2.1'") from None
    except ValueError:  # its text would repeat the address, which may hold a password
        raise SystemExit("--shared-cache: write the whole address, such as redis://localhost:6379/0") from None


def build_app(args: argparse.Namespace):
    if args.read_pdfs and not pdf_text.available():
        raise SystemExit("--read-pdfs needs pypdfium2. Install it with: pip install pypdfium2")
    if args.upstream in (None, "mock"):
        n = max(1, args.mock_replicas)
        scales = _floats(args.mock_replica_scales, n, "--mock-replica-scales") or [1.0] * n
        backends = [
            MockBackend(
                time_scale=args.mock_time_scale * scale,
                prefix_cache_blocks=10_000 if args.mock_replicas > 1 else 0,
            )
            for scale in scales
        ]
    else:
        key = os.environ.get("SOFTMAXX_API_KEY")
        urls = [u.strip() for u in args.upstream.split(",") if u.strip()]
        backends = [OpenAICompatibleBackend(u, key, args.upstream_timeout) for u in urls]
    backend = (
        backends[0]
        if len(backends) == 1
        else ReplicaRouter(
            backends,
            policy=args.route,
            fail_threshold=args.fail_threshold,
            eject_s=args.eject_seconds,
            max_attempts=args.max_attempts,
            hedge=(
                HedgePolicy(quantile=args.hedge_quantile, budget=args.hedge_budget)
                if args.hedge_quantile > 0
                else None
            ),
            prices=_floats(args.replica_prices, len(backends), "--replica-prices"),
            slo_s=args.slo_ms / 1000 if args.slo_ms is not None else None,
            delay_price=args.delay_price,
            protect_inflight=args.protect_inflight,
            latency_feature=args.latency_feature,
            explore_s=args.explore_s,
        )
    )
    if args.cascade_small:
        if args.cascade_min_logprob is None and args.cascade_policy != "small":
            if args.cascade_stream_commit:
                raise SystemExit("--cascade-stream-commit needs --cascade-min-logprob, the bar "
                                 "that the first tokens have to clear")
        if args.cascade_small == "mock":
            quality = args.mock_small_quality
            small = MockBackend(
                cost=CostModel(prefill_s_per_token=0.00002, decode_base_s=0.002),
                time_scale=args.mock_time_scale,
                quality=lambda _prompt: quality,
            )
        else:
            small = OpenAICompatibleBackend(
                args.cascade_small,
                os.environ.get("SOFTMAXX_SMALL_API_KEY"),
                args.cascade_small_timeout or min(args.upstream_timeout, SMALL_TIMEOUT),
            )
        backend = CascadeBackend(
            small,
            backend,
            small_model=args.cascade_small_model,
            large_model=args.cascade_large_model,
            alias=args.cascade_alias,
            cost_ratio=args.cascade_cost_ratio,
            policy=args.cascade_policy,
            min_logprob=args.cascade_min_logprob,
            stream_commit_tokens=args.cascade_stream_commit,
            check_formats=not args.cascade_trust_formats,
            fail_threshold=args.fail_threshold,
            pause_s=args.eject_seconds,
            patience=args.cascade_patience,
            max_slowdown=args.cascade_max_slowdown,
            time_large=args.cascade_time_large,
            refresh_large_s=args.cascade_refresh_large,
            seed=None,
        )
    cache = ResponseCache(
        max_entries=args.max_entries,
        ttl_s=args.ttl,
        admission_threshold=args.admission_threshold,
        horizon=args.reuse_horizon,
        fair_share=args.cache_fair_share,
    )
    meaning = _meaning(args) if args.semantic_embeddings else None
    if args.semantic_threshold is not None or meaning is not None:
        threshold = 0.95 if args.semantic_threshold is None else args.semantic_threshold
        semantic = SemanticCache(threshold=threshold, meaning=meaning)
    else:
        semantic = None
    min_slots = args.batch_min_slots
    if min_slots is None and args.max_concurrency is not None:
        min_slots = default_batch_min_slots(args.max_concurrency)
    scheduler = (
        DeadlineScheduler(
            args.max_concurrency,
            max_queue=args.max_queue,
            batch_reserve=args.batch_reserve,
            max_batch_queue=args.max_batch_queue,
            batch_min_slots=min_slots,
            batch_beside_chat=default_batch_beside_chat(args.max_concurrency, min_slots)
            if args.batch_beside_chat is None
            else args.batch_beside_chat,
            batch_chat_tokens=args.batch_chat_tokens,
        )
        if args.max_concurrency is not None
        else None
    )
    tenant_flags = (args.tenant_rps, args.tenant_tpm, args.api_keys, args.tenant_limits)
    tenants = (
        TenantLimiter(
            rps=args.tenant_rps,
            burst=args.tenant_burst,
            tokens_per_minute=args.tenant_tpm,
            api_keys=_api_keys(args.api_keys) if args.api_keys else None,
            overrides=args.tenant_limits,
        )
        if any(f is not None for f in tenant_flags)
        else None
    )
    snapshot = (
        CacheSnapshotter(cache, args.cache_snapshot, args.snapshot_interval or None)
        if args.cache_snapshot
        else None
    )
    if snapshot is not None and semantic is not None:
        snapshot.attach_semantic(semantic)
    if snapshot is not None and isinstance(backend, CascadeBackend):
        snapshot.attach_cascade(backend, weight=args.cascade_restore_weight)
    ledger_flags = (args.usage_ledger, args.model_prices, args.tenant_daily_dollars, args.tenant_caps)
    caps = args.tenant_caps or {}
    ledger = (
        SpendLedger(
            prices=parse_prices(args.model_prices) if args.model_prices else None,
            default_price=(args.price_per_mtok, args.price_per_mtok),
            caps={name: caps[n] for name, n in with_key_names(caps).items()},
            default_cap=args.tenant_daily_dollars,
            path=args.usage_ledger or None,
            hourly_days=args.ledger_hourly_days or None,
        )
        if any(f is not None for f in ledger_flags)
        else None
    )
    return create_app(
        backend,
        cache,
        semantic,
        dollars_per_mtok=args.price_per_mtok,
        scheduler=scheduler,
        default_slo_s=args.slo_ms / 1000 if args.slo_ms is not None else None,
        tenants=tenants,
        cache_scope=args.cache_scope,
        models=_model_ids(args.served_models),
        batch_api=args.batch_concurrency > 0,
        batch_concurrency=max(1, args.batch_concurrency),
        batch_state_dir=args.batch_state_dir,
        batch_retention_s=args.batch_file_days * 86_400 or None,
        batch_max_open=args.batch_max_open or None,
        batch_max_stored_bytes=int(args.batch_storage_mb * 2**20) or None,
        embeddings=(
            EmbeddingService(backend.embed, EmbeddingCache(args.embedding_cache_size))
            if hasattr(backend, "embed")
            else None
        ),
        rerank=(
            RerankService(backend.rerank, RerankCache(args.rerank_cache_size), args.rerank_cache)
            if hasattr(backend, "rerank")
            else None
        ),
        snapshot=snapshot,
        honest_usage=not args.raw_usage,
        orphan_policy=args.orphan_policy,
        reasoning_control=args.reasoning_control,
        pdfs=pdf_text.PdfReader(args.pdf_timeout) if args.read_pdfs else None,
        orphan_min_reuse=args.orphan_min_reuse,
        responses=ResponseStore(args.response_store_size, args.response_store_days * 86_400),
        ledger=ledger,
        ledger_admins=list(with_key_names(t.strip() for t in args.ledger_admins.split(",") if t.strip())),
        ledger_interval_s=args.ledger_interval or None,
        metrics_token=args.metrics_token,
        max_body_bytes=int(args.max_body_mb * 1e6) or None,
        shared=_shared_cache(args.shared_cache) if args.shared_cache else None,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = {}
    if args.config:
        config = load_config(args.config)
        known = {a.dest for a in parser._actions}
        unknown = set(config) - known
        if unknown:
            parser.error(f"unknown config keys: {', '.join(sorted(unknown))}")
    profile = args.profile or config.get("profile")
    if profile is not None and profile not in PROFILES:
        parser.error(f"unknown profile {profile!r} in {args.config} (known: {', '.join(sorted(PROFILES))})")
    if config or profile:
        parser.set_defaults(**{**PROFILES.get(profile, {}), **config})
        args = parser.parse_args(argv)  # explicit flags still win
    return args


def check_upstream(upstream: str | None) -> None:
    """Refuse to start without a model server. Falling back to the mock would look like
    a working gateway, with status 200 and made-up answers."""
    if not upstream:
        raise SystemExit(
            "Which model server should this gateway use? Name it with --upstream, for example\n"
            "  softmaxx-gateway --upstream http://localhost:8000/v1\n"
            "or try the gateway without a model server:\n"
            "  softmaxx-gateway --upstream mock"
        )
    if upstream == "mock":
        print("No model server: answers come from a stand-in and are made up.", file=sys.stderr)
        return
    for url in filter(None, (u.strip() for u in upstream.split(","))):
        if not url.startswith(("http://", "https://")):
            raise SystemExit(f"--upstream {url}: write the whole address, such as http://localhost:8000/v1")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    check_upstream(args.upstream)
    serve(
        build_app(args),
        host=args.host,
        port=args.port,
        drain_delay=args.drain_delay,
        drain_timeout=args.drain_timeout or None,
    )


if __name__ == "__main__":
    main()

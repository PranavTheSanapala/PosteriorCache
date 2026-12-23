"""Command-line benchmark comparing batching and caching policies."""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable

from .cache import (
    BlockHashCache,
    LRUPrefixCache,
    PosteriorAdmissionCache,
    PosteriorEvictionCache,
    RadixCache,
)
from .calibrate import load_cost_model
from .costmodel import CostModel
from .entrypoints import add_version_flag
from .metrics import Summary, slo_attainment, summarize
from .schedulers import (
    ContinuousBatcher,
    LongestPrefixBatcher,
    ShortestJobFirstBatcher,
    SLOAwareBatcher,
    StaticBatcher,
)
from .simulator import EngineStats, simulate
from .speculative import AdaptiveSpeculation, PerRequestSpeculation, SpeculativeDecoding
from .workload import poisson_workload, session_workload

Policy = Callable[[], tuple]


def policies(args: argparse.Namespace) -> dict[str, Policy]:
    return {
        "static": lambda: (StaticBatcher(args.static_batch), None),
        "continuous": lambda: (ContinuousBatcher(args.max_batch), None),
        "continuous+lru": lambda: (
            ContinuousBatcher(args.max_batch),
            LRUPrefixCache(args.cache_tokens),
        ),
        "lpm+lru": lambda: _lpm(args, LRUPrefixCache(args.cache_tokens)),
        "sjf+lru": lambda: _sjf(args, LRUPrefixCache(args.cache_tokens)),
        "slo-edf+lru": lambda: (
            SLOAwareBatcher(args.max_batch, ttft_slo_s=args.ttft_slo),
            LRUPrefixCache(args.cache_tokens),
        ),
        "continuous+lru+posterior": lambda: (
            ContinuousBatcher(args.max_batch),
            PosteriorAdmissionCache(
                LRUPrefixCache(args.cache_tokens),
                threshold=args.admit_threshold,
                horizon=args.reuse_horizon,
            ),
        ),
        "continuous+posterior-evict": lambda: (
            ContinuousBatcher(args.max_batch),
            PosteriorEvictionCache(args.cache_tokens, horizon=args.reuse_horizon),
        ),
    }


def _lpm(args: argparse.Namespace, cache) -> tuple:
    return LongestPrefixBatcher(cache, args.max_batch, max_wait_s=args.max_wait), cache


def _sjf(args: argparse.Namespace, cache) -> tuple:
    sched = ShortestJobFirstBatcher(args.max_batch, cache=cache, max_wait_s=args.max_wait)
    return sched, cache


def token_policies(args: argparse.Namespace) -> dict[str, Policy]:
    """Policies that need token ids, available on the sessions workload."""
    return {
        "continuous+radix": lambda: (
            ContinuousBatcher(args.max_batch),
            RadixCache(args.radix_tokens),
        ),
        "continuous+blockhash": lambda: (
            ContinuousBatcher(args.max_batch),
            BlockHashCache(args.radix_tokens, args.block_size),
        ),
    }


def format_table(rows: dict[str, Summary]) -> str:
    headers = ["policy", *next(iter(rows.values())).as_row().keys()]
    lines = [[name, *(f"{v:,.2f}" for v in s.as_row().values())] for name, s in rows.items()]
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *lines, strict=True)]
    fmt = lambda cells: " | ".join(str(c).rjust(w) for c, w in zip(cells, widths, strict=True))
    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([fmt(headers), sep, *(fmt(line) for line in lines)])


def run(args: argparse.Namespace) -> dict[str, Summary]:
    if getattr(args, "cost_model", None):
        cost = load_cost_model(args.cost_model, gpu_dollars_per_hour=args.gpu_price)
    else:
        cost = CostModel(gpu_dollars_per_hour=args.gpu_price)
    candidates = policies(args)
    if args.workload == "sessions":
        reqs = session_workload(
            args.sessions,
            args.rate,
            n_system_prompts=args.prefixes,
            zipf_s=args.zipf,
            system_len=args.prefix_len,
            seed=args.seed,
        )
        candidates.update(token_policies(args))
    else:
        reqs = poisson_workload(
            args.requests,
            args.rate,
            n_prefixes=args.prefixes,
            zipf_s=args.zipf,
            prefix_len=args.prefix_len,
            one_off_frac=args.one_off_frac,
            seed=args.seed,
        )
    results = {}
    for name, make in candidates.items():
        scheduler, cache = make()
        stats = EngineStats()
        spec: SpeculativeDecoding | None = None
        if args.spec_adaptive or args.spec_per_request:
            kw: dict = dict(
                alpha=args.spec_alpha,
                draft_cost_ratio=args.spec_draft_ratio,
                max_draft=args.spec_k or 8,
                seed=args.seed,
            )
            if args.spec_per_request:
                spec = PerRequestSpeculation(max_slowdown=args.spec_max_slowdown, **kw)
            else:
                spec = AdaptiveSpeculation(**kw)
        elif args.spec_k:
            spec = SpeculativeDecoding(
                k=args.spec_k,
                alpha=args.spec_alpha,
                draft_cost_ratio=args.spec_draft_ratio,
                seed=args.seed,
            )
        out = simulate(
            reqs,
            scheduler,
            cost,
            cache,
            stats,
            kv_capacity_tokens=args.kv_capacity,
            speculative=spec,
        )
        results[name] = dataclasses.replace(
            summarize(out, cost, stats), slo_attainment=slo_attainment(out, args.ttft_slo)
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    add_version_flag(p)
    p.add_argument(
        "--workload",
        choices=["single", "sessions"],
        default="single",
        help="independent requests, or multi-turn chat sessions with token ids",
    )
    p.add_argument("--requests", type=int, default=1000, help="single workload size")
    p.add_argument("--sessions", type=int, default=300, help="sessions workload size")
    p.add_argument(
        "--rate", type=float, default=4.0, help="arrivals per second (sessions/s for sessions)"
    )
    p.add_argument("--prefixes", type=int, default=8, help="distinct shared system prompts")
    p.add_argument("--zipf", type=float, default=1.1, help="prefix popularity skew")
    p.add_argument("--prefix-len", type=int, default=1024)
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument("--static-batch", type=int, default=16)
    p.add_argument("--cache-tokens", type=int, default=4096, help="LRU prefix cache capacity")
    p.add_argument(
        "--radix-tokens", type=int, default=16384, help="radix / block-hash cache capacity"
    )
    p.add_argument(
        "--one-off-frac",
        type=float,
        default=0.0,
        help="fraction of single-workload requests with unique, never-reused prefixes",
    )
    p.add_argument("--admit-threshold", type=float, default=0.5, help="posterior admission bar")
    p.add_argument("--reuse-horizon", type=float, default=30.0, help="seconds counted as reuse")
    p.add_argument(
        "--max-wait", type=float, default=30.0, help="LPM starvation bound in seconds"
    )
    p.add_argument(
        "--ttft-slo", type=float, default=2.0, help="TTFT SLO in seconds for SLO %% and slo-edf"
    )
    p.add_argument("--block-size", type=int, default=16, help="block-hash cache block size")
    p.add_argument(
        "--kv-capacity",
        type=int,
        default=None,
        help="GPU KV memory in tokens for running requests (default: unlimited)",
    )
    p.add_argument(
        "--spec-k", type=int, default=0, help="speculative draft tokens per step (0 = off)"
    )
    p.add_argument("--spec-alpha", type=float, default=0.7, help="draft token acceptance rate")
    p.add_argument(
        "--spec-adaptive",
        action="store_true",
        help="learn acceptance with a Beta posterior and pick k (0..--spec-k, default 8) per step",
    )
    p.add_argument(
        "--spec-per-request",
        action="store_true",
        help="like --spec-adaptive, but give each request its own draft length",
    )
    p.add_argument(
        "--spec-max-slowdown",
        type=float,
        default=None,
        help="with --spec-per-request: cap any category's time/token at (1+X) x batch-wide k",
    )
    p.add_argument(
        "--spec-draft-ratio", type=float, default=0.08, help="draft step cost / target step cost"
    )
    p.add_argument("--gpu-price", type=float, default=2.0, help="$ per GPU-hour")
    p.add_argument(
        "--cost-model", help="cost model JSON from posteriorcache-calibrate (default: built-in)"
    )
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(format_table(run(args)))


if __name__ == "__main__":
    main()

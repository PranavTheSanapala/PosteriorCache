"""Command-line benchmark comparing batching and caching policies."""

from __future__ import annotations

import argparse
from typing import Callable

from .cache import LRUPrefixCache
from .costmodel import CostModel
from .metrics import Summary, summarize
from .schedulers import ContinuousBatcher, StaticBatcher
from .simulator import simulate
from .workload import poisson_workload

Policy = Callable[[], tuple]


def policies(args: argparse.Namespace) -> dict[str, Policy]:
    return {
        "static": lambda: (StaticBatcher(args.static_batch), None),
        "continuous": lambda: (ContinuousBatcher(args.max_batch), None),
        "continuous+lru": lambda: (
            ContinuousBatcher(args.max_batch),
            LRUPrefixCache(args.cache_tokens),
        ),
    }


def format_table(rows: dict[str, Summary]) -> str:
    headers = ["policy", *next(iter(rows.values())).as_row().keys()]
    lines = [[name, *(f"{v:,.2f}" for v in s.as_row().values())] for name, s in rows.items()]
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *lines)]
    fmt = lambda cells: " | ".join(str(c).rjust(w) for c, w in zip(cells, widths))  # noqa: E731
    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([fmt(headers), sep, *(fmt(line) for line in lines)])


def run(args: argparse.Namespace) -> dict[str, Summary]:
    cost = CostModel(gpu_dollars_per_hour=args.gpu_price)
    reqs = poisson_workload(
        args.requests,
        args.rate,
        n_prefixes=args.prefixes,
        zipf_s=args.zipf,
        prefix_len=args.prefix_len,
        seed=args.seed,
    )
    results = {}
    for name, make in policies(args).items():
        scheduler, cache = make()
        results[name] = summarize(simulate(reqs, scheduler, cost, cache), cost)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--rate", type=float, default=4.0, help="arrivals per second")
    p.add_argument("--prefixes", type=int, default=8, help="distinct shared system prompts")
    p.add_argument("--zipf", type=float, default=1.1, help="prefix popularity skew")
    p.add_argument("--prefix-len", type=int, default=1024)
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument("--static-batch", type=int, default=16)
    p.add_argument("--cache-tokens", type=int, default=4096, help="prefix cache capacity")
    p.add_argument("--gpu-price", type=float, default=2.0, help="$ per GPU-hour")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(format_table(run(args)))


if __name__ == "__main__":
    main()

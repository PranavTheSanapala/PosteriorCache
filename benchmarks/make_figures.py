"""Render the figures in docs/figures/ from the result tables in docs/results/.

The sweeps are slow (up to a minute each); this script only re-reads their
markdown output, so figures can be rebuilt in well under a second after any
sweep is re-run.

Usage: python benchmarks/make_figures.py [--results docs/results] [--out docs/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from posteriorcache.plots import Table, bar_chart, clean, line_chart, number, parse_tables


def _tables(results: Path, name: str) -> list[Table]:
    return parse_tables((results / name).read_text())


def cache_policies(results: Path) -> str:
    """Hit rate per policy on the Zipf x one-off grid (stationary popularity)."""
    t = _tables(results, "posterior-eviction.md")[0]
    groups = [f"s={r[0]}, {r[1]}%" for r in t.rows]
    series = {name: [number(r[i]) for r in t.rows] for i, name in enumerate(t.header) if i >= 2}
    return bar_chart(
        groups,
        series,
        title="Prefix-cache hit rate by policy (Zipf skew, one-off share)",
        ylabel="hit rate (%)",
        width=960,
    )


def session_policies(results: Path) -> str:
    """Hit rate on multi-turn chat + API traffic, radix cache."""
    t = _tables(results, "session-policy-sweep.md")[0]
    rows = [r for r in t.rows if r[1] == "50"]
    groups = [f"{r[0]} sess/s, {r[2]} tok" for r in rows]
    series = {name: [number(r[i]) for r in rows] for i, name in enumerate(t.header) if i >= 3}
    return bar_chart(
        groups,
        series,
        title="Session workload (50% API traffic): token hit rate",
        ylabel="token hit rate (%)",
        width=960,
    )


def scheduling(results: Path) -> str:
    """TTFT-SLO attainment vs load for each scheduler."""
    tables = [t for t in _tables(results, "sjf-slo-scheduling.md") if "req/s" in t.heading]
    loads = [number(t.heading) for t in tables]
    policies = tables[0].column("policy")
    series = {
        p: [number(t.where(policy=p).column("SLO %")[0]) for t in tables] for p in policies
    }
    return line_chart(
        loads,
        series,
        title="TTFT SLO attainment (2 s) vs offered load",
        ylabel="requests within SLO (%)",
        xlabel="offered load (req/s)",
    )


def disaggregation(results: Path) -> str:
    """Goodput vs load for colocated and P/D-split layouts (chat workload)."""
    t = next(t for t in _tables(results, "pd-disaggregation.md") if t.heading.startswith("chat"))
    def layout(row: list[str]) -> str:
        return clean(row[1]).removesuffix(" best")  # the sweep bolds the winner per load

    loads = sorted({number(r[0]) for r in t.rows})
    layouts = list(dict.fromkeys(layout(r) for r in t.rows))
    goodput = {(number(r[0]), layout(r)): number(r[-2]) for r in t.rows}
    series = {lay: [goodput[(x, lay)] for x in loads] for lay in layouts}
    return line_chart(
        loads,
        series,
        title="Chat goodput: colocated vs prefill/decode disaggregation (4 GPUs)",
        ylabel="goodput (req/s)",
        xlabel="offered load (req/s)",
    )


def speculative(results: Path) -> str:
    """Decode speedup from speculation vs batch size, one line per context length."""
    t = _tables(results, "speculative-decoding.md")[0]
    batches = [number(h) for h in t.header[1:]]
    series = {f"{clean(r[0])} ctx": [number(c) for c in r[1:]] for r in t.rows}
    return line_chart(
        batches,
        series,
        title="Speculative decoding speedup (k=4, alpha=0.7)",
        ylabel="decode speedup (x)",
        xlabel="batch size",
    )


def autoscaling(results: Path) -> str:
    """GPU-hours per autoscaling policy, grouped by cold-start time."""
    t = _tables(results, "autoscaling.md")[0]
    colds = list(dict.fromkeys(r[0] for r in t.rows))
    policies = list(dict.fromkeys(r[1] for r in t.rows))
    series = {
        p: [number(t.where(**{"cold start": c, "policy": p}).column("GPU-hours")[0]) for c in colds]
        for p in policies
    }
    return bar_chart(
        [f"cold start {c}" for c in colds],
        series,
        title="Autoscaling cost under diurnal load (lower is cheaper)",
        ylabel="GPU-hours",
        width=960,
    )


FIGURES = {
    "cache-policies.svg": cache_policies,
    "session-policies.svg": session_policies,
    "scheduling-slo.svg": scheduling,
    "pd-disaggregation.svg": disaggregation,
    "speculative-speedup.svg": speculative,
    "autoscaling-cost.svg": autoscaling,
}


def build(results: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, make in FIGURES.items():
        path = out / name
        path.write_text(make(results))
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=root / "docs" / "results")
    ap.add_argument("--out", type=Path, default=root / "docs" / "figures")
    args = ap.parse_args(argv)
    for path in build(args.results, args.out):
        print(path)


if __name__ == "__main__":
    main()

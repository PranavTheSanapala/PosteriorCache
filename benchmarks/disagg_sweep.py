"""Prefill/decode disaggregation vs. colocated serving on the same GPU budget.

Usage: python benchmarks/disagg_sweep.py > docs/results/pd-disaggregation.md
"""

from __future__ import annotations

from posteriorcache.costmodel import CostModel
from posteriorcache.disagg import KVTransfer, simulate_colocated, simulate_disaggregated
from posteriorcache.schedulers import ChunkedPrefillBatcher
from posteriorcache.workload import poisson_workload

GPUS = 4
TTFT_SLO_S = 2.0
TPOT_SLO_S = 0.03
N = 600

WORKLOADS = {
    # name: (prefix_len, suffix_mean, output_mean, rates)
    "chat (0.6K in / 256 out)": (512, 128, 256, (8, 16, 24)),
    "RAG (3K in / 128 out)": (2048, 1024, 128, (2, 4, 6)),
}


def layouts(transfer: KVTransfer):
    yield "colocated x4", lambda reqs, cost: simulate_colocated(reqs, GPUS, cost)
    yield (
        "colocated x4 + chunked 512",
        lambda reqs, cost: simulate_colocated(
            reqs, GPUS, cost, lambda: ChunkedPrefillBatcher(chunk_tokens=512)
        ),
    )
    for p in range(1, GPUS):
        d = GPUS - p
        yield (
            f"{p}P+{d}D",
            lambda reqs, cost, p=p, d=d: simulate_disaggregated(
                reqs, p, d, cost, transfer
            ),
        )


def main() -> None:
    cost = CostModel()
    transfer = KVTransfer()
    print("# Prefill/decode disaggregation\n")
    print(
        f"{GPUS} GPUs, 7B cost model, {N} Poisson requests per cell. KV ships over a "
        f"{transfer.bandwidth_gb_s:.0f} GB/s link at {transfer.kv_bytes_per_token / 1e6:.2f} MB/token. "
        f"Goodput = requests/s meeting TTFT <= {TTFT_SLO_S:.0f} s and TPOT <= "
        f"{TPOT_SLO_S * 1000:.0f} ms.\n"
    )
    for name, (prefix, suffix, out, rates) in WORKLOADS.items():
        print(f"## {name}\n")
        print(
            "| req/s | layout | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | goodput (req/s) | $/1M tok |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for rate in rates:
            reqs = poisson_workload(
                N, rate, prefix_len=prefix, suffix_mean=suffix, output_mean=out, seed=7
            )
            best = None
            rows = []
            for label, run in layouts(transfer):
                res = run(reqs, cost)
                good = res.goodput(TTFT_SLO_S, TPOT_SLO_S)
                rows.append((label, res, good))
                if best is None or good > best[1]:
                    best = (label, good)
            for label, res, good in rows:
                mark = " **best**" if label == best[0] else ""
                print(
                    f"| {rate} | {label}{mark} | {res.ttft_p50_s * 1000:.0f} | {res.ttft_p99_s * 1000:.0f} | "
                    f"{res.tpot_p50_s * 1000:.1f} | {res.tpot_p99_s * 1000:.1f} | {good:.2f} | "
                    f"{res.dollars_per_million_tokens:.2f} |"
                )
        print()

    print("## KV transfer cost (3K-token prompt)\n")
    print("| link | GB/s | transfer (ms) | vs. prefill |")
    print("|---|---|---|---|")
    prefill = cost.prefill_time(3072, 3072 * 3071 // 2)
    for link, bw in (
        ("100 Gb/s Ethernet", 12.5),
        ("200 Gb/s IB", 25.0),
        ("NVLink (intra-node)", 300.0),
    ):
        s = KVTransfer(bandwidth_gb_s=bw).seconds(3072)
        print(f"| {link} | {bw:g} | {s * 1000:.1f} | {s / prefill:.0%} |")


if __name__ == "__main__":
    main()

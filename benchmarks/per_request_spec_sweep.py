"""Per-request vs. batch-wide speculative draft lengths on mixed traffic.

Same workload as ``adaptive_spec_sweep.py`` (code / chat / creative with very
different acceptance rates). Batch-wide policies pick one ``k`` per decode
iteration; per-request policies give each row its own ``k_i``.

Usage: python benchmarks/per_request_spec_sweep.py > docs/results/per-request-speculation.md
"""

from __future__ import annotations

import random

from posteriorcache.costmodel import CostModel
from posteriorcache.metrics import percentile, summarize
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import EngineStats, simulate
from posteriorcache.speculative import AdaptiveSpeculation, PerRequestSpeculation
from posteriorcache.workload import poisson_workload

ALPHA = {"code": 0.9, "chat": 0.65, "creative": 0.3}
RATES = (2, 10, 30, 60)
N = 600
SLACKS = (0.0, 0.25, 0.5)


def workload(rate: float):
    reqs = poisson_workload(N, rate, seed=0)
    rng = random.Random(1)
    for r in reqs:
        r.category = rng.choice(tuple(ALPHA))
    return reqs


def policies():
    yield "batch-wide posterior", AdaptiveSpeculation(alpha_by_category=ALPHA, seed=0)
    yield "batch-wide oracle", AdaptiveSpeculation(
        alpha_by_category=ALPHA, policy="oracle", seed=0
    )
    yield "per-request posterior", PerRequestSpeculation(alpha_by_category=ALPHA, seed=0)
    yield "per-request oracle", PerRequestSpeculation(
        alpha_by_category=ALPHA, policy="oracle", seed=0
    )
    for slack in SLACKS:
        yield f"per-request fair {slack:.0%}", PerRequestSpeculation(
            alpha_by_category=ALPHA, max_slowdown=slack, seed=0
        )


def tpot_by_category(out) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in out:
        if r.output_len > 1:
            t = (r.finish_time - r.first_token_time) / (r.output_len - 1)
            by.setdefault(r.category, []).append(t)
    return {c: percentile(v, 50) for c, v in by.items()}


def modal_k(hist: dict[int, int]) -> int:
    return max(hist.items(), key=lambda kv: kv[1])[0]


def main() -> None:
    cost = CostModel()
    print("# Per-request speculative draft lengths\n")
    print(
        f"{N} requests per load, continuous batching (max batch 128), 7B cost model, "
        "draft step = 8% of a target step. Each request is code / chat / creative with "
        f"true per-token acceptance {ALPHA['code']} / {ALPHA['chat']} / {ALPHA['creative']}. "
        "Batch-wide policies pick one k in 0..8 per decode iteration from the batch's "
        "category mix; per-request policies pick k_i per row (draft depth = max k_i, "
        "verify work = sum k_i) by Dinkelbach iteration on the batch's tokens/s. "
        "Posterior policies learn acceptance with a Beta(1,1) prior per category. "
        "\"fair X%\" is the per-request posterior with `max_slowdown=X`: no category's "
        "expected time per token may exceed (1+X) times its time under the best batch-wide k "
        "(`--spec-max-slowdown` in the CLI).\n"
    )
    print(
        "| load (req/s) | policy | tok/s | TPOT p50 (ms) | code / chat / creative "
        "TPOT p50 (ms) | E2E p99 (s) | tokens/step | typical k (code/chat/creative) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for rate in RATES:
        reqs = workload(rate)
        for name, spec in policies():
            stats = EngineStats()
            out = simulate(reqs, ContinuousBatcher(128), cost, stats=stats, speculative=spec)
            s = summarize(out, cost, stats)
            cat = tpot_by_category(out)
            per_cat = " / ".join(f"{cat[c] * 1000:.1f}" for c in ALPHA)
            if isinstance(spec, PerRequestSpeculation):
                ks = "/".join(str(modal_k(spec.k_hist_by_category[c])) for c in ALPHA)
            else:
                ks = f"{modal_k(spec.k_hist)} (all)"
            print(
                f"| {rate} | {name} | {s.throughput_tok_s:,.0f} | {s.tpot_p50_s * 1000:.1f} "
                f"| {per_cat} | {s.e2e_p99_s:.2f} | {stats.mean_accepted_len:.2f} | {ks} |"
            )
    print(
        "\n## Takeaways\n\n"
        "- Under load, per-request drafts cut median TPOT ~14% (88.9 -> 76.4 ms at 30 req/s): "
        "code rows get k=2 and run ~28% faster, chat ~13% faster.\n"
        "- It is a redistribution, not free throughput: creative rows get k=0 and their TPOT "
        "rises ~35%, total tok/s is flat (-1%) and E2E p99 is 3-14% worse, because the "
        "engine is compute bound and creative requests now hold batch slots longer.\n"
        "- At light load both policies are memory bound and nearly identical; per-request "
        "drafts long (k=8) only for code.\n"
        "- The posterior matches the oracle within ~1%, as in the batch-wide case.\n"
        "- A fairness cap turns this into a dial. At 25% it keeps about half the median "
        "TPOT win (88.9 -> 82.0 ms at 30 req/s, code still 15% faster) while creative "
        "rows slow down 13% instead of 35%, tok/s is flat (+0.3%) and E2E p99 only "
        "rises 1.6% (vs 6%). It does so by giving creative rows k=1 again.\n"
        "- 0% collapses to the batch-wide plan (k=1 for all): under load the round is "
        "compute bound, so any extra draft for code makes the round longer for creative. "
        "50% is loose enough that the unconstrained plan is already feasible.\n"
        "- Use unconstrained per-request drafts when the SLO is median/interactive TPOT on "
        "draft-friendly traffic, a 20-30% cap when every category has a TPOT SLO, and "
        "batch-wide k when tail E2E matters most.\n"
    )


if __name__ == "__main__":
    main()

"""Fit :class:`CostModel` constants to measurements from a real serving engine.

The simulator's default constants are bandwidth-based estimates for a 7B model
on an A100. This module turns ``vllm bench serve`` results (or any source of
TTFT / TPOT measurements) into fitted constants, so policy comparisons can be
grounded on the hardware you actually run.

Two linear least-squares fits, matching the cost model's two regimes:

* Prefill (compute bound), from low-concurrency runs where TTFT is not inflated
  by queueing: ``ttft = overhead + a * L + b * L*(L-1)/2`` for prompt length L.
* Decode (memory bound): ``tpot = base + s * B + kv * B * ctx`` for batch size B
  (the run's concurrency) and mean context ``ctx = L + out/2`` per sequence.

Coefficients that come out negative (noise, too few points) are pinned to zero
and the remaining ones refit, so the result is always a valid cost model.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .costmodel import CostModel, attn_pairs
from .entrypoints import add_version_flag


@dataclass(frozen=True)
class BenchPoint:
    """One benchmark run: mean prompt/output lengths, concurrency and latencies."""

    input_len: float
    output_len: float
    concurrency: int
    ttft_s: float
    tpot_s: float

    @property
    def mean_context(self) -> float:
        return self.input_len + self.output_len / 2.0


@dataclass(frozen=True)
class Calibration:
    cost_model: CostModel
    prefill_rmse_s: float
    decode_rmse_s: float
    n_prefill: int
    n_decode: int


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a small dense linear system by Gaussian elimination with pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            raise ValueError("singular system: not enough distinct benchmark points")
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def nonneg_lstsq(rows: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
    """Least squares ``rows @ x ~= y`` with ``x >= 0``.

    Uses the normal equations on columns scaled to unit norm (the features span
    many orders of magnitude) and drops the most negative coefficient until all
    are non-negative. Fine for the 2-3 parameter fits here.
    """
    k = len(rows[0])
    norms = [max(sum(r[j] ** 2 for r in rows) ** 0.5, 1e-300) for j in range(k)]
    active = list(range(k))
    while active:
        if len(rows) < len(active):
            raise ValueError(f"need at least {len(active)} points, got {len(rows)}")
        ata = [
            [sum(r[i] * r[j] for r in rows) / (norms[i] * norms[j]) for j in active]
            for i in active
        ]
        aty = [sum(r[i] * yy for r, yy in zip(rows, y, strict=True)) / norms[i] for i in active]
        sol = _solve(ata, aty)
        x = [0.0] * k
        for idx, j in enumerate(active):
            x[j] = sol[idx] / norms[j]
        worst = min(active, key=lambda j: x[j])
        if x[worst] >= 0:
            return x
        active.remove(worst)
    return [0.0] * k


def _rmse(rows, y, x) -> float:
    if not rows:
        return 0.0
    err = [sum(a * b for a, b in zip(r, x, strict=True)) - yy for r, yy in zip(rows, y, strict=True)]
    return (sum(e * e for e in err) / len(err)) ** 0.5


def fit_cost_model(
    points: Iterable[BenchPoint],
    base: CostModel | None = None,
    prefill_max_concurrency: int = 1,
) -> Calibration:
    """Fit prefill and decode constants; other fields are kept from ``base``."""
    pts = list(points)
    base = base or CostModel()
    pre = [p for p in pts if p.concurrency <= prefill_max_concurrency]
    pre_rows = [[1.0, p.input_len, float(attn_pairs(0, round(p.input_len)))] for p in pre]
    pre_y = [p.ttft_s for p in pre]
    o, a, b = nonneg_lstsq(pre_rows, pre_y)

    dec_rows = [[1.0, float(p.concurrency), p.concurrency * p.mean_context] for p in pts]
    dec_y = [p.tpot_s for p in pts]
    d0, ds, dk = nonneg_lstsq(dec_rows, dec_y)

    model = dataclasses.replace(
        base,
        prefill_overhead_s=o,
        prefill_s_per_token=a,
        prefill_s_per_attn_pair=b,
        decode_base_s=d0,
        decode_s_per_seq=ds,
        decode_s_per_kv_token=dk,
    )
    return Calibration(
        cost_model=model,
        prefill_rmse_s=_rmse(pre_rows, pre_y, [o, a, b]),
        decode_rmse_s=_rmse(dec_rows, dec_y, [d0, ds, dk]),
        n_prefill=len(pre),
        n_decode=len(pts),
    )


def point_from_vllm_result(result: dict) -> BenchPoint:
    """Read one ``vllm bench serve --save-result`` JSON object.

    Uses the summary fields (``completed``, ``total_input_tokens``,
    ``total_output_tokens``, ``max_concurrency``, ``mean_ttft_ms``,
    ``mean_tpot_ms``) so it works with or without ``--save-detailed``.
    """
    done = result.get("completed") or result.get("num_prompts")
    if not done:
        raise ValueError("result has no completed requests")
    conc = result.get("max_concurrency") or 1
    return BenchPoint(
        input_len=result["total_input_tokens"] / done,
        output_len=result.get("total_output_tokens", 0) / done,
        concurrency=int(conc),
        ttft_s=result["mean_ttft_ms"] / 1000.0,
        tpot_s=result["mean_tpot_ms"] / 1000.0,
    )


def load_vllm_results(paths: Iterable[str | Path]) -> list[BenchPoint]:
    """Load result files; a file may hold one JSON object or JSON lines."""
    points = []
    for path in paths:
        text = Path(path).read_text().strip()
        try:
            objs = [json.loads(text)]
        except json.JSONDecodeError:
            objs = [json.loads(line) for line in text.splitlines() if line.strip()]
        points.extend(point_from_vllm_result(o) for o in objs)
    return points


_FITTED = (
    "prefill_overhead_s",
    "prefill_s_per_token",
    "prefill_s_per_attn_pair",
    "decode_base_s",
    "decode_s_per_seq",
    "decode_s_per_kv_token",
)


def save_cost_model(model: CostModel, path: str | Path) -> None:
    Path(path).write_text(json.dumps(dataclasses.asdict(model), indent=2) + "\n")


def load_cost_model(path: str | Path, **overrides) -> CostModel:
    """Load a cost model JSON written by ``posteriorcache-calibrate``."""
    data = json.loads(Path(path).read_text())
    known = {f.name for f in dataclasses.fields(CostModel)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown cost model fields: {sorted(unknown)}")
    data.update(overrides)
    return CostModel(**data)


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(
        prog="posteriorcache-calibrate",
        description="Fit CostModel constants from vllm bench serve --save-result files.",
    )
    add_version_flag(p)
    p.add_argument("results", nargs="+", help="result JSON / JSONL files")
    p.add_argument("-o", "--output", help="write the fitted cost model JSON here")
    p.add_argument("--gpu-price", type=float, default=2.0, help="$ per GPU-hour")
    p.add_argument(
        "--prefill-max-concurrency",
        type=int,
        default=1,
        help="only runs at or below this concurrency are used for the prefill fit",
    )
    args = p.parse_args(argv)

    points = load_vllm_results(args.results)
    cal = fit_cost_model(
        points,
        base=CostModel(gpu_dollars_per_hour=args.gpu_price),
        prefill_max_concurrency=args.prefill_max_concurrency,
    )
    default = CostModel()
    print(f"{'constant':<26}{'default':>12}{'fitted':>12}")
    for name in _FITTED:
        print(f"{name:<26}{getattr(default, name):>12.3g}{getattr(cal.cost_model, name):>12.3g}")
    print(
        f"prefill fit: {cal.n_prefill} runs, RMSE {cal.prefill_rmse_s * 1000:.2f} ms; "
        f"decode fit: {cal.n_decode} runs, RMSE {cal.decode_rmse_s * 1000:.2f} ms"
    )
    if args.output:
        save_cost_model(cal.cost_model, args.output)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

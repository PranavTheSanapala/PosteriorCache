import json

import pytest

from posteriorcache.calibrate import (
    BenchPoint,
    fit_cost_model,
    load_vllm_results,
    nonneg_lstsq,
    point_from_vllm_result,
)
from posteriorcache.costmodel import CostModel, attn_pairs

TRUE = CostModel(
    prefill_overhead_s=0.012,
    prefill_s_per_token=6e-5,
    prefill_s_per_attn_pair=2e-9,
    decode_base_s=0.011,
    decode_s_per_seq=2e-4,
    decode_s_per_kv_token=4e-7,
)


def synth_points(model: CostModel) -> list[BenchPoint]:
    pts = []
    for L in (128, 512, 1024, 2048, 4096):
        for out in (64, 256):
            for b in (1, 8, 32):
                ctx = L + out / 2
                pts.append(
                    BenchPoint(
                        input_len=L,
                        output_len=out,
                        concurrency=b,
                        ttft_s=model.prefill_time(L, attn_pairs(0, L)),
                        tpot_s=model.decode_step_time(b, round(b * ctx)),
                    )
                )
    return pts


def test_recovers_known_constants():
    cal = fit_cost_model(synth_points(TRUE))
    m = cal.cost_model
    for field in (
        "prefill_overhead_s",
        "prefill_s_per_token",
        "prefill_s_per_attn_pair",
        "decode_base_s",
        "decode_s_per_seq",
        "decode_s_per_kv_token",
    ):
        assert getattr(m, field) == pytest.approx(getattr(TRUE, field), rel=1e-3), field
    assert cal.prefill_rmse_s < 1e-6 and cal.decode_rmse_s < 1e-6
    assert cal.n_prefill == 10 and cal.n_decode == 30


def test_keeps_non_fitted_fields():
    cal = fit_cost_model(synth_points(TRUE), base=CostModel(gpu_dollars_per_hour=3.5))
    assert cal.cost_model.gpu_dollars_per_hour == 3.5


def test_nonneg_pins_negative_coefficient_to_zero():
    # y = 2 + 3x - tiny * x^2: the quadratic term would fit negative.
    rows = [[1.0, x, x * x] for x in range(1, 8)]
    y = [2 + 3 * x - 1e-3 * x * x for x in range(1, 8)]
    x = nonneg_lstsq(rows, y)
    assert x[2] == 0.0 and all(v >= 0 for v in x)


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        nonneg_lstsq([[1.0, 2.0, 3.0]], [1.0])


def vllm_result(L, out, conc, ttft_ms, tpot_ms, n=100):
    return {
        "completed": n,
        "total_input_tokens": L * n,
        "total_output_tokens": out * n,
        "max_concurrency": conc,
        "mean_ttft_ms": ttft_ms,
        "mean_tpot_ms": tpot_ms,
    }


def test_point_from_vllm_result():
    p = point_from_vllm_result(vllm_result(1024, 128, 16, 85.0, 21.0))
    assert p == BenchPoint(1024, 128, 16, 0.085, 0.021)


def test_point_defaults_missing_concurrency_to_one():
    r = vllm_result(512, 64, None, 40.0, 12.0)
    assert point_from_vllm_result(r).concurrency == 1


def test_load_json_and_jsonl(tmp_path):
    one = tmp_path / "a.json"
    one.write_text(json.dumps(vllm_result(256, 64, 1, 20.0, 10.0)))
    many = tmp_path / "b.jsonl"
    many.write_text(
        "\n".join(json.dumps(vllm_result(L, 64, 4, 30.0, 11.0)) for L in (128, 256))
    )
    pts = load_vllm_results([one, many])
    assert [p.input_len for p in pts] == [256, 128, 256]


def test_cli_fits_and_bench_uses_cost_model(tmp_path, capsys):
    from posteriorcache.calibrate import load_cost_model, main
    from posteriorcache.cli import main as bench_main

    files = []
    for i, p in enumerate(synth_points(TRUE)):
        f = tmp_path / f"r{i}.json"
        f.write_text(
            json.dumps(
                vllm_result(
                    int(p.input_len), int(p.output_len), p.concurrency,
                    p.ttft_s * 1000, p.tpot_s * 1000,
                )
            )
        )
        files.append(str(f))
    out = tmp_path / "cost.json"
    main([*files, "--gpu-price", "3.0", "-o", str(out)])
    assert "decode fit: 30 runs" in capsys.readouterr().out
    model = load_cost_model(out)
    assert model.gpu_dollars_per_hour == 3.0
    assert model.decode_base_s == pytest.approx(TRUE.decode_base_s, rel=1e-3)

    bench_main(["--requests", "40", "--cost-model", str(out)])
    assert "continuous" in capsys.readouterr().out


def test_load_cost_model_rejects_unknown_fields(tmp_path):
    from posteriorcache.calibrate import load_cost_model

    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"decode_base_s": 0.01, "typo_s": 1}))
    with pytest.raises(ValueError, match="typo_s"):
        load_cost_model(f)

# Calibrating the cost model on real hardware

The simulator's `CostModel` defaults are bandwidth-based estimates for a 7B
model on one A100. Policy rankings are fairly robust to them, but absolute
latencies and $ figures are not. To ground results on your own GPU:

```bash
pip install -e . vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct --no-enable-prefix-caching &
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_PRICE=2.5 benchmarks/vllm_calibrate.sh
posteriorcache-bench --workload sessions --cost-model calibration/cost_model.json
```

`benchmarks/vllm_calibrate.sh` runs `vllm bench serve` on random prompts over
prompt lengths 128 to 4096 and concurrency 1, 8 and 32 (15 runs, override with
`INPUT_LENS` / `CONCURRENCIES`), then calls `posteriorcache-calibrate`.
Prefix caching is off on the server so every prompt pays a full prefill; the
simulator adds caching itself.

## What is fitted

| Regime | Model | Runs used |
| --- | --- | --- |
| Prefill (compute bound) | `TTFT = overhead + a*L + b*L(L-1)/2` | concurrency 1 only, so TTFT has no queueing |
| Decode (memory bound) | `TPOT = base + s*B + kv*B*(L + out/2)` | all runs, batch B = concurrency |

Both are non-negative least-squares fits (a coefficient that would go negative
is pinned to zero and the rest refit). The CLI prints default vs. fitted
constants and the RMSE of each fit; a large decode RMSE usually means the
highest concurrency was compute bound or queue limited, so drop it.

`posteriorcache-calibrate` also reads results you already have: any
`vllm bench serve --save-result` JSON (or JSON lines) with `completed`,
`total_input_tokens`, `total_output_tokens`, `max_concurrency`,
`mean_ttft_ms` and `mean_tpot_ms`.

## Caveats

- Mean TPOT at concurrency B includes interference from other requests'
  prefills, which slightly inflates the per-sequence term. Longer outputs
  (`OUTPUT_LEN`) reduce this.
- At concurrency 1 vLLM's TTFT includes tokenization and HTTP overhead; it
  lands in `prefill_overhead_s`, which is where the simulator charges it.

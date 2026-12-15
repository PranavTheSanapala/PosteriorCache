#!/usr/bin/env bash
# Sweep `vllm bench serve` over prompt lengths and concurrencies against a running
# vLLM server, then fit PosteriorCache's CostModel to the results.
#
#   vllm serve meta-llama/Llama-3.1-8B-Instruct --no-enable-prefix-caching &
#   MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_PRICE=2.5 benchmarks/vllm_calibrate.sh
#
# Prefix caching is disabled on the server so every prompt is a real prefill:
# the simulator models cache hits itself. Concurrency 1 runs drive the prefill
# fit (no queueing in TTFT); all runs drive the decode fit.
set -euo pipefail

MODEL=${MODEL:?set MODEL to the served model name}
BASE_URL=${BASE_URL:-http://localhost:8000}
OUT_DIR=${OUT_DIR:-calibration}
GPU_PRICE=${GPU_PRICE:-2.0}
INPUT_LENS=${INPUT_LENS:-"128 512 1024 2048 4096"}
CONCURRENCIES=${CONCURRENCIES:-"1 8 32"}
OUTPUT_LEN=${OUTPUT_LEN:-128}
NUM_PROMPTS=${NUM_PROMPTS:-64}

mkdir -p "$OUT_DIR"
for in_len in $INPUT_LENS; do
  for conc in $CONCURRENCIES; do
    name="in${in_len}_c${conc}.json"
    echo "== input_len=$in_len concurrency=$conc"
    vllm bench serve \
      --backend vllm --base-url "$BASE_URL" --model "$MODEL" \
      --dataset-name random \
      --random-input-len "$in_len" --random-output-len "$OUTPUT_LEN" \
      --ignore-eos \
      --num-prompts "$NUM_PROMPTS" --max-concurrency "$conc" \
      --request-rate inf \
      --save-result --result-dir "$OUT_DIR" --result-filename "$name"
  done
done

posteriorcache-calibrate "$OUT_DIR"/in*_c*.json --gpu-price "$GPU_PRICE" \
  -o "$OUT_DIR/cost_model.json"
echo "Use it with: posteriorcache-bench --cost-model $OUT_DIR/cost_model.json"

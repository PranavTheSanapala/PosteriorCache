# Benchmarking a live endpoint

`posteriorcache-loadgen` drives any OpenAI-compatible `/v1/chat/completions`
server (vLLM, SGLang, TGI, llama.cpp server, a hosted API, or the
PosteriorCache gateway) with streaming requests and records per request:

- **TTFT**: time from send to the first generated text,
- **TPOT**: `(E2E - TTFT) / (output_tokens - 1)`,
- **E2E**: time to the last chunk.

Token counts come from the server's `usage` chunk
(`stream_options.include_usage`), falling back to chunk count and a
4-chars-per-token estimate when the server does not send one.

```bash
pip install -e ".[gateway]"
# Closed-loop concurrency sweep, appending one summary per run
posteriorcache-loadgen --base-url http://localhost:8000 --model meta-llama/Llama-3.1-8B-Instruct \
    --num-prompts 200 --concurrency 1 8 32 --out live.jsonl
# Open loop: Poisson arrivals at 5 req/s
posteriorcache-loadgen --base-url http://localhost:8000 --rate 5 --concurrency 64
```

`OPENAI_API_KEY` is sent as a bearer token when set.

## Prompts

Prompts share one of `--n-prefixes` long system prompts (`--prefix-tokens`,
default 512) followed by a unique question (`--unique-tokens`, default 64).
That is the traffic shape prefix caching is built for. To measure the gain
on a real server, run the same sweep with prefix caching on and off, or set
`--n-prefixes` equal to `--num-prompts` for a no-sharing baseline.

## Output and calibration

Each run appends a JSON line that uses `vllm bench serve --save-result` field
names (`completed`, `total_input_tokens`, `mean_ttft_ms`, `mean_tpot_ms`,
`max_concurrency`, plus p99 and throughput fields). The file can therefore be
fed straight to the cost-model fit, for servers that have no `vllm bench`:

```bash
posteriorcache-calibrate live.jsonl -o calibration/cost_model.json
```

For a clean prefill fit, use `--n-prefixes` equal to `--num-prompts` (or turn
server-side prefix caching off) and vary `--prefix-tokens` across runs; see
[calibration.md](calibration.md).

A reasoning model's thinking counts as generated text, so TTFT is the time to
its first thought. Add `--temperature 0` when the endpoint is the gateway, or it
will not cache anything.

Failed requests (non-200, timeouts, broken streams) are counted in `failed`
and left out of the latency statistics rather than aborting the run.

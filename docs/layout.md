# Where the code is

Everything is under `src/softmaxx/`.

| Module | What it does |
| --- | --- |
| `workload.py` | Poisson requests and multi-turn token-level chat sessions |
| `costmodel.py` | Prefill and decode step time, $ per GPU-hour |
| `schedulers.py` | Static, continuous, chunked-prefill and longest-prefix-match batching |
| `simulator.py` | Discrete-event engine loop |
| `cache/` | Prefix caches (LRU, LFU, radix, block-hash, tenant-fair, GPU+DRAM tiers) and Bayesian admission |
| `metrics.py` | TTFT, TPOT, latency percentiles, throughput, $ per 1M tokens |
| `cli.py` | `softmaxx-bench` comparison table |
| `calibrate.py` | `softmaxx-calibrate`: fit cost-model constants to `vllm bench serve` runs ([guide](calibration.md)) |
| `loadgen.py` | `softmaxx-loadgen`: streaming TTFT/TPOT benchmark of any live OpenAI-compatible endpoint ([guide](live-endpoint.md)) |
| `compare.py` | `softmaxx-compare`: a real model server with and without the gateway ([guide](gpu-benchmark.md)) |
| `estimate.py` | `softmaxx-estimate`: what the gateway would have saved on your own request log ([guide](estimate.md)) |
| `requestlog.py` | Reads that log: plain bodies, OpenAI batch files, LiteLLM, Helicone |
| `traces.py` | Loader for the Qwen Bailian production traces |
| `plots.py` | Dependency-free SVG charts rebuilt from `docs/results/` tables (`benchmarks/make_figures.py`) |
| `entrypoints.py` | Console-command wrappers: `--version` and the missing-extra hint |
| `gateway/` | FastAPI gateway; where to start reading it is below |

## Reading the gateway

A request passes through these files of `src/softmaxx/gateway/`, in this order:

| File | What happens there |
| --- | --- |
| `app.py` | `create_app` checks the options, builds the parts and registers the routes |
| `routes/` | One module per API: reads the request and shapes the reply. `routes/inner.py` sends the Completions, Messages and Responses APIs through chat |
| `chat.py` | `ChatService.answer`: cache, then an identical call already in flight, then the model server, streamed or not |
| `core.py` | `Gateway`: what the routes share, and the steps every request takes: tenant, budget, queue, billing, upstream errors |
| `backends.py`, `router.py`, `cascade.py` | The call itself: one server, several replicas, or a small model first |

Everything else in the folder is one feature each, named after it, and knows
nothing about HTTP routes. `metrics.py` holds the counters and `/metrics`.

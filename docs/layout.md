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
| `gateway/` | FastAPI gateway: backends, response cache, coalescing, metrics |

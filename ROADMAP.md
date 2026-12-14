# Roadmap

Each item is meant to be one small, tested commit. Check items off as they land.

## Phase 1: Simulator foundations
- [x] Project scaffold: packaging, CI, roadmap
- [x] Synthetic workload generator (Poisson arrivals, shared system prompts)
- [x] GPU cost model (prefill / decode step time, $ per GPU-hour)
- [x] Metrics: TTFT, TPOT, end-to-end latency percentiles, throughput, $ per 1M tokens
- [x] Discrete-event serving simulator
- [x] Static batching vs. continuous (iteration-level) batching
- [x] LRU prefix cache that skips prefill for shared prompt prefixes
- [ ] Benchmark CLI that prints a comparison table

## Phase 2: Caching research (the "posterior" in PosteriorCache)
- [ ] Bayesian cache admission: Beta-Bernoulli posterior on prefix reuse probability
- [ ] Posterior-weighted eviction (expected saved prefill tokens per cached token)
- [ ] Thompson-sampling admission variant
- [ ] Compare LRU vs. LFU vs. posterior policies across workload skews (Zipf)
- [ ] Paged KV block manager with memory capacity limits and preemption
- [ ] Radix-tree prefix matching (partial prefix hits)

## Phase 3: Scheduling and latency SLOs
- [ ] Chunked prefill to protect decode latency
- [ ] Shortest-job-first and SLO-aware schedulers
- [ ] Prefill/decode disaggregation model
- [ ] Speculative decoding cost model (draft acceptance rate vs. speedup)
- [ ] Autoscaling simulation: replicas vs. cost under a p99 latency SLO

## Phase 4: Real-world grounding
- [ ] Load real trace formats (e.g. ShareGPT-style length distributions)
- [ ] Calibrate the cost model against published vLLM / TensorRT-LLM numbers
- [ ] Optional adapter to benchmark a live OpenAI-compatible endpoint
- [ ] Plots and a results report in docs/

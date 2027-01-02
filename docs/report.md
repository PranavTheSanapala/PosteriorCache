# Softmaxx results report

All numbers come from the discrete-event simulator with the 7B cost model unless noted; each section links the full tables in `docs/results/`. Figures are regenerated from those tables with `python benchmarks/make_figures.py`, and a test fails if they go stale.

## 1. Cache policy: what to keep

![Prefix-cache hit rate by policy](figures/cache-policies.svg)

- Frequency beats recency on Zipf prefix traffic: LFU leads LRU by 6 to 14 points in every cell.
- Posterior admission (skip keys unlikely to be reused within the horizon) recovers most of LRU's loss to one-off traffic, e.g. 17.3% to 23.3% at skew 1.1 with 30% one-offs.
- Posterior eviction tracks LFU on stationary popularity and wins under drift (42.6% vs. LRU 33.8% and LFU 30.3%). [Tables](results/posterior-eviction.md)

## 2. Multi-turn sessions

![Session workload hit rate](figures/session-policies.svg)

- At token level the picture flips: LFU loses up to 23 points to LRU, because old turns of finished chats look popular.
- Keying admission by session and keeping the shared system prompt lifts hits from 48% to 60% and cuts p99 TTFT by 26% (0.3 sessions/s, 32K-token cache). [Tables](results/session-policy-sweep.md)
- On the real Qwen Bailian trace, session-keyed admission lifts radix hits from 20.3% to 25.0% ([details](simulator.md#replaying-a-real-production-trace)).

## 3. Scheduling under overload

![TTFT SLO attainment vs load](figures/scheduling-slo.svg)

- FCFS collapses first. Cache-aware ordering (longest prefix match, learned SJF) holds 94 to 95% of requests within a 2 s TTFT SLO at 8 req/s versus 72% for FCFS.
- SLO-aware EDF is the most robust past saturation, with 3.2x the TTFT goodput of FCFS at 12 req/s.
- Oracle SJF loses to cache-aware SJF: knowing job length matters less than keeping prefix hits. [Tables](results/sjf-slo-scheduling.md)

## 4. Prefill/decode disaggregation

![Chat goodput by layout](figures/pd-disaggregation.svg)

- Below saturation, four colocated GPUs are as good or better: disaggregation adds a KV transfer and idles one pool.
- In overload (24 req/s chat), 2P+2D delivers 1.6x the SLO goodput of colocation.
- The P:D ratio is the whole game: 1P+3D or 3P+1D is far worse than colocation. [Tables](results/pd-disaggregation.md)

## 5. Speculative decoding

![Speculative decoding speedup](figures/speculative-speedup.svg)

- At batch 1, k=4 with 70% acceptance gives about 2x decode speed.
- With short contexts the gain disappears past batch ~64 and turns into a slowdown; long contexts stay memory bound and keep ~2x even at batch 256.
- A gateway should choose k per batch size and acceptance rate, and switch speculation off when it does not pay. [Tables](results/speculative-decoding.md)

## 6. Autoscaling cost

![Autoscaling GPU-hours](figures/autoscaling-cost.svg)

- A reactive policy at 80% target utilisation uses 23% fewer GPU-hours than a peak-sized fleet at 100% SLO attainment.
- A mean-sized static fleet is cheapest but meets the SLO for only 24% of requests.
- With 120 s cold starts the reactive policy slips to 89% SLO; forecasting (oracle here) brings it back. [Tables](results/autoscaling.md)

## What this means for the gateway

1. Admit by posterior reuse probability keyed by session, and always keep shared prefixes.
2. Order the queue by prefix match while healthy and switch to deadline order under overload.
3. Treat speculation, P:D split and replica count as load-dependent knobs, not fixed settings.

## Reproducing

```bash
pip install -e ".[dev]"
python benchmarks/eviction_sweep.py > docs/results/posterior-eviction.md   # any sweep
python benchmarks/make_figures.py                                          # rebuild figures
```

To ground the cost model in real hardware, see [gpu-benchmark.md](gpu-benchmark.md), [calibration.md](calibration.md) and [live-endpoint.md](live-endpoint.md).

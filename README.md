# PosteriorCache

An inference layer research toolkit that cuts LLM serving latency and compute cost.

PosteriorCache simulates an LLM serving engine in pure Python so that scheduling
and caching ideas can be measured on a laptop, with no GPU:

- **Throughput**: tokens per second under load
- **Latency**: time to first token (TTFT), time per output token (TPOT), p50/p99
- **Cost**: dollars per 1M generated tokens at a given GPU price

The research focus is **posterior-driven caching**: deciding which prompt prefixes
(and their KV cache) are worth keeping, using a Bayesian estimate of how likely
each prefix is to be reused.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
```

## Results

All numbers come from an analytical cost model (simulated 7B model on one
A100-class GPU at $2/hour), not real hardware; they compare policies against
each other. `util %` is GPU busy time; `busy $/1M tok` is the cost if you only
paid while the GPU computes, which is what a policy saves once you right-size
the fleet.

### Independent requests

`posteriorcache-bench --seed 5`: 1,000 requests at 4 req/s, 8 shared 1K-token
system prompts.

```
        policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
---------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
        static | 318.84 |    128,760.59 |    233,098.03 |         14.57 |      235.18 |        0.00 |     1.74 | 100.00 |          1.74
    continuous | 611.08 |        184.21 |        607.15 |         32.74 |       19.89 |        0.00 |     0.91 | 100.00 |          0.91
continuous+lru | 616.14 |         53.24 |        296.03 |         15.68 |        8.36 |       60.36 |     0.90 |  99.93 |          0.90
```

- Continuous batching roughly halves cost per token versus static batching and
  removes the queueing collapse (static TTFT grows to minutes at this load).
- An LRU prefix cache holding just 4 of the 8 system prompts cuts median TTFT
  3.5x and p99 end-to-end latency 2.4x.

### Multi-turn chat sessions

`posteriorcache-bench --workload sessions --rate 1 --seed 0`: 300 sessions
(about 1,300 turns), each turn's prompt is the full conversation so far.

```
              policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
---------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
              static | 243.56 |    194,240.39 |    399,001.81 |         17.13 |      402.60 |        0.00 |     2.28 |  99.89 |          2.28
          continuous | 447.88 |     23,752.57 |     49,992.36 |        127.15 |       92.80 |        0.00 |     1.24 |  97.12 |          1.20
      continuous+lru | 447.99 |        251.72 |      5,365.01 |         53.81 |       35.00 |       39.32 |     1.24 |  88.36 |          1.10
    continuous+radix | 448.43 |         95.36 |        557.35 |         23.16 |       16.13 |       64.57 |     1.24 |  87.68 |          1.09
continuous+blockhash | 448.43 |         96.25 |        531.86 |         23.19 |       15.77 |       64.50 |     1.24 |  87.68 |          1.09
```

- A whole-prefix LRU cache only reuses the system prompt. The radix-tree cache
  also reuses each session's earlier turns: cache hits rise from 39% to 64% of
  prompt tokens, p99 TTFT falls 9x (5.4 s to 0.58 s) and p99 end-to-end latency
  falls 2.2x with the same GPU.
- The vLLM-style block-hash cache (16-token blocks) matches the radix tree on
  hit rate. With whole-leaf eviction the radix tree lost on p99 TTFT (576 ms vs.
  532 ms) because it dropped entire conversation branches at once; trimming
  only the needed tokens from a leaf's tail closes part of that gap (557 ms).
  At 2x the capacity the two are identical (83% hits).
- GPU busy time drops only about 10%: at these lengths decode, not prefill,
  dominates compute, so prefix caching mainly buys latency, not throughput.

### Posterior admission with one-off traffic

`posteriorcache-bench --requests 2000 --rate 4 --prefixes 16 --one-off-frac 0.5 --seed 5`:
half the requests carry a unique prompt that is never reused (think batch jobs
with per-item prompts), mixed with chat traffic on 16 shared system prompts.

```
                  policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
-------------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
                  static | 330.32 |    229,101.53 |    443,444.49 |         14.56 |      444.87 |        0.00 |     1.68 | 100.00 |          1.68
              continuous | 624.40 |        186.83 |      1,205.41 |         34.43 |       23.43 |        0.00 |     0.89 | 100.00 |          0.89
          continuous+lru | 625.11 |        161.19 |        659.87 |         28.32 |       19.61 |       11.09 |     0.89 | 100.00 |          0.89
continuous+lru+posterior | 625.67 |        151.37 |        565.87 |         24.47 |       15.44 |       21.14 |     0.89 |  99.98 |          0.89
```

- Plain LRU caches every one-off prompt, which evicts the hot shared prefixes.
- `PosteriorAdmissionCache` learns a Beta posterior on reuse probability per
  traffic category and per prefix, and only admits prefixes likely to come back
  within 30 s. Cache hits nearly double (11% to 21% of prompt tokens), p99 TTFT
  drops 14% and p99 end-to-end latency drops 21%, with the same cache size.

## Layout

| Module | What it does |
| --- | --- |
| `workload.py` | Poisson requests and multi-turn token-level chat sessions |
| `costmodel.py` | Prefill and decode step time, $ per GPU-hour |
| `schedulers.py` | Static and continuous (iteration-level) batching |
| `simulator.py` | Discrete-event engine loop |
| `cache/` | Prefix caches (LRU, radix tree, block-hash chain) and Bayesian posterior admission |
| `metrics.py` | TTFT, TPOT, latency percentiles, throughput, $ per 1M tokens |
| `cli.py` | `posteriorcache-bench` comparison table |

## Status

Early development. See [ROADMAP.md](ROADMAP.md) for what is done and what is next.

## License

MIT

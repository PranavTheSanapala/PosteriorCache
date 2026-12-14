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

## First results

`posteriorcache-bench --seed 5` (1,000 requests at 4 req/s, 8 shared 1K-token system
prompts, simulated 7B model on one A100-class GPU at $2/hour):

```
        policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | prefix hit % | $/1M tok
---------------+--------+---------------+---------------+---------------+-------------+--------------+---------
        static | 318.84 |    128,760.59 |    233,098.03 |         14.57 |      235.18 |         0.00 |     1.74
    continuous | 611.08 |        184.21 |        607.15 |         32.74 |       19.89 |         0.00 |     0.91
continuous+lru | 616.14 |         53.24 |        296.03 |         15.68 |        8.36 |        69.60 |     0.90
```

- Continuous batching roughly halves cost per token versus static batching and
  removes the queueing collapse (static TTFT grows to minutes at this load).
- An LRU prefix cache holding just 4 of the 8 system prompts cuts median TTFT
  3.5x and p99 end-to-end latency 2.4x.

These numbers come from an analytical cost model, not real hardware; they are for
comparing policies against each other.

## Layout

| Module | What it does |
| --- | --- |
| `workload.py` | Poisson arrivals, Zipf-skewed shared prefixes, lognormal lengths |
| `costmodel.py` | Prefill and decode step time, $ per GPU-hour |
| `schedulers.py` | Static and continuous (iteration-level) batching |
| `simulator.py` | Discrete-event engine loop |
| `cache/` | Prefix cache policies (LRU today, posterior-based next) |
| `metrics.py` | TTFT, TPOT, latency percentiles, throughput, $ per 1M tokens |
| `cli.py` | `posteriorcache-bench` comparison table |

## Status

Early development. See [ROADMAP.md](ROADMAP.md) for what is done and what is next.

## License

MIT

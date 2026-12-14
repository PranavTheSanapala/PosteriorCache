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

## Status

Early development. See [ROADMAP.md](ROADMAP.md) for what is done and what is next.

## License

MIT

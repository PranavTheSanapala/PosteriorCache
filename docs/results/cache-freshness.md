# Per-request freshness: `Cache-Control` vs. one global TTL

Reproduce: `python benchmarks/cache_freshness.py` (about 1 s).

One gateway, two kinds of callers. 80% are fine with any cached answer up to an
hour old (FAQ and support bots); 20% need answers at most 30 s old (prices,
live tool results). An hour of Poisson traffic at 5 req/s over 2,000
Zipf(1.1) prompts, replayed through the gateway's cache path on a virtual clock.

18357 requests, 20% need answers <= 30 s old

| Policy | Hit rate | Backend calls | Stale answers to sensitive callers |
| --- | ---: | ---: | ---: |
| global TTL 3600 s | 91.4% | 1,575 | 3,380 (91.0%) |
| global TTL 30 s | 51.9% | 8,826 | 0 (0.0%) |
| TTL 3600 s + max-age=30 on sensitive | 79.6% | 3,752 | 0 (0.0%) |

## Takeaways

- With one TTL the operator must choose between correctness and cost: the long
  TTL answers sensitive callers from stale entries 91% of the time; the short
  one is safe but sends 5.6x more requests to the GPUs.
- Letting the sensitive 20% send `Cache-Control: max-age=30` gets both: no
  stale answers and 2.4x fewer backend calls than the 30 s TTL.
- The fresh answers they fetch replace the cached entry, so tolerant callers
  get fresher answers too, at no extra cost.

## Directives the gateway honours

| Request header | Effect |
| --- | --- |
| `Cache-Control: no-cache` | Skip exact and semantic lookups, ask the backend, refresh the entry |
| `Cache-Control: max-age=N` | Serve only answers at most N s old (semantic cache skipped) |
| `Cache-Control: no-store` | Do not keep this answer |
| `X-PosteriorCache-TTL: N` | Keep this answer at most N s (capped by `--ttl`) |

Cache hits carry an `Age` header. `/metrics` exports
`posteriorcache_cache_control_total{directive=...}` and
`posteriorcache_cache_stale_total`.

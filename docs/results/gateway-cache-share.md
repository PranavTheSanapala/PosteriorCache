# Cross-tenant response caching: isolation vs reuse, LRU vs fair share

`python benchmarks/gateway_cache_share.py` (~50 s). Mock backend, gateway
response cache of 134 entries, `TenantLimiter` with no limits (accounting only).

Workload (4,500 requests, shuffled): three quiet tenants send 500 requests
each, half drawn Zipf(1.1) from a 50-question pool every tenant asks (an FAQ)
and half from a 50-question pool of their own. A noisy tenant sends 3,000
one-off prompts that never repeat, twice the quiet tenants' combined volume.

| scope | eviction | quiet hit rate | noisy hit rate | backend calls | noisy entries at end |
|---|---|---|---|---|---|
| shared | global LRU | 53.6% | 0.0% | 3696 | 96 |
| shared | fair share | 79.5% | 0.0% | 3308 | 34 |
| tenant | global LRU | 41.9% | 0.0% | 3872 | 92 |
| tenant | fair share | 65.9% | 0.0% | 3511 | 34 |

A larger run (13,500 requests, 400 entries, 150+150 pools) gives the same
ordering: 60.5% / 84.8% / 51.6% / 74.5%.

## Findings

- **Fair-share eviction is the big lever.** Under global LRU the one-off flood
  holds ~70% of the cache while never getting a hit. Evicting from the largest
  owner caps it at an equal share (134 / 4 ≈ 34) and lifts the quiet tenants'
  hit rate by 24-26 points in both scopes, cutting backend calls 10%.
- **Isolation has a measurable price.** Per-tenant scope stops cross-tenant
  answer reuse and cross-tenant cache-timing probes (a tenant can tell another
  asked something from a fast hit). Here that costs 12-14 points of hit rate
  because the FAQ half of the traffic is cached once per tenant instead of
  once overall.
- **Recommendation:** `--cache-fair-share` on by default for any multi-tenant
  deployment; `--cache-scope tenant` when tenants are separate customers or
  prompts carry private data, `shared` for teams inside one organisation.
  Posterior admission (`--admission-threshold`) is complementary: it keeps
  one-off prompts out of the cache entirely instead of bounding them.

## Usage

```bash
posteriorcache-gateway --upstream mock --tenant-rps 50 \
    --cache-scope tenant --cache-fair-share
```

`/stats` → `cache.owners` and `/metrics` →
`posteriorcache_cache_owner_entries{owner=...}` and
`posteriorcache_cache_evicted_total` show who holds the cache.

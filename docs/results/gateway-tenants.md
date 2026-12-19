# Multi-tenant limits: noisy-neighbour isolation and cache-free budgets

`python benchmarks/gateway_tenants.py` (~13 s). Mock 7B backend with 4 FIFO
slots (wall time scaled by 0.05, about 146 req/s of capacity), 800-character
prompts, 64 output tokens, every prompt unique unless stated.

## A. Noisy neighbour

`quiet` sends Poisson traffic at 40% of capacity, `noisy` at 150%, for 4 s.
The limited run gives every tenant `--tenant-rps` = 50% of capacity with a
burst of 10% of capacity.

| policy | tenant | sent | served | p50 latency | p99 latency |
| --- | --- | --- | --- | --- | --- |
| no limits | quiet | 219 | 100% | 2186 ms | 3951 ms |
| no limits | noisy | 894 | 100% | 1962 ms | 3952 ms |
| per-tenant rps | quiet | 219 | 100% | 41 ms | 116 ms |
| per-tenant rps | noisy | 894 | 34% | 39 ms | 116 ms |

## B. Token budget, unique vs. repeated prompts

One tenant, 200 requests, `--tenant-tpm` set to what 40 unique requests cost.
Only backend tokens are charged.

| traffic | answered | throttled | backend tokens | tokens served from cache |
| --- | --- | --- | --- | --- |
| unique prompts | 41 | 159 | 10906 | 0 |
| 70% repeats | 180 | 20 | 10906 | 36974 |

## Takeaways

- Without limits the backend queue is shared, so the quiet tenant inherits the
  flood's 2 s median and 4 s p99. A per-tenant request bucket turns the excess
  into immediate 429s with `Retry-After`; the quiet tenant is fully served at
  41 ms p50, about 1.5x the bare service time, and the noisy tenant still gets
  its fair half of capacity.
- Charging only backend tokens makes the cache visible in the bill: the same
  budget buys 4.4x more answers when 70% of prompts repeat, and the tenant
  burns exactly the same backend tokens either way. A provider-style TPM limit
  that counted every token would have stopped both at about 41 requests.
- The budget is charged after a response (its size is unknown before), so one
  request may overdraw it; the next backend-bound request then waits for the
  refill. Cache hits keep being served while the budget is negative.

Settings: `--tenant-rps`, `--tenant-burst`, `--tenant-tpm`, `--api-keys
key=tenant,...` (unknown keys get a 401), or in the TOML config an
`[gateway.api_keys]` table and per-tenant `[gateway.tenant_limits.<name>]`
overrides. Usage per tenant is on `/stats` and as
`posteriorcache_tenant_{requests,throttled,tokens}_total` in `/metrics`.

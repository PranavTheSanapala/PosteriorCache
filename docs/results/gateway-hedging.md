# Hedged requests: cutting the straggler tail

`python benchmarks/gateway_hedging.py` (~25 s). Four mock replicas (7B cost
model, wall time scaled by 0.03) sit behind the gateway's `ReplicaRouter`
(least-loaded). Each call independently straggles with probability 3% and then
takes 10x as long, which stands in for GC pauses, noisy neighbours or a request
stuck behind a long prefill. 24 closed-loop clients send 3,000 requests whose
`max_tokens` is 16, 64 or 256. "Slowdown" is each request's latency divided by
its straggler-free service time, so short and long requests count alike.

| hedging | p50 ms | p99 ms | slowdown p50 | slowdown p99 | slowdown p99.9 | extra backend calls % | hedge wins | req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no hedging | 17 | 167 | 1.04x | 10.06x | 10.27x | 0.0 | 0 | 591 |
| p95, 5% budget, fixed delay | 17 | 128 | 1.05x | 10.01x | 10.29x | 2.5 | 67 | 753 |
| p95, 5% budget, per-token delay | 17 | 154 | 1.05x | 2.57x | 3.00x | 3.4 | 101 | 756 |
| p90, 10% budget, per-token delay | 17 | 150 | 1.05x | 2.50x | 2.75x | 3.3 | 97 | 693 |
| p99, 2% budget, per-token delay | 17 | 629 | 1.05x | 10.07x | 10.27x | 1.0 | 17 | 581 |

Takeaways:

* **Hedging at p95 with a per-token delay cuts the p99 slowdown from 10x to
  2.6x for 3.4% extra backend calls**, and lifts throughput 28% because
  clients stop waiting on stragglers. The median does not move.
* **Scale the delay by request size.** One fixed delay over mixed lengths is
  the p95 of all latencies, which is set by the long generations. It rescues
  slow long requests (p99 ms drops) but a short request that straggles is
  never hedged in time, so the per-request p99 slowdown stays at 10x.
* **The quantile must sit below the straggler rate.** With 3% stragglers a p99
  trigger fires after the stragglers have already finished; it costs calls and
  helps nothing. p90 and p95 behave alike here. The budget keeps hedging from
  adding load when the whole fleet is slow (every call is then over the
  quantile, but at most `budget` of them get a copy).
* Hedges are cheap in this setup because a cancelled loser stops at once. On a
  real server a cancelled request may keep its GPU slot until the engine sees
  the disconnect, so budget conservatively (`--hedge-budget 0.05`).

Usage: `posteriorcache-gateway --upstream http://a:8000,http://b:8000
--hedge-quantile 0.95 --hedge-budget 0.05`. Only non-streamed calls are
hedged. `/metrics` exports `posteriorcache_hedges_total{outcome=won|lost|over_budget}`.

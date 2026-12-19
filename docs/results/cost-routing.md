# Cost-aware SLO routing over a mixed fleet

`python benchmarks/cost_routing.py` (~13 s, deterministic: it runs on a
virtual-time event loop). One fast replica (price 3 per output token, think
H100) sits next to two spot replicas (price 1, 2.5x slower per token). Each
replica is a small continuous-batching simulator: every decode step gives all
running requests one token, a step takes `0.4 ms x (1 + batch/16)` on the fast
replica, and calls beyond a batch of 32 queue. 2,000 Poisson arrivals ask for
16, 64 or 256 tokens, and each carries a deadline proportional to its size,
passed to the router the way the gateway does (`X-PosteriorCache-Deadline-Ms`
or `--slo-ms`). Cost is price x completion tokens, relative to sending
everything to the fast replica.

- `fast_only`: only the fast replica (what you get if you only buy H100s).
- `least_loaded`: price-blind balancing over all three.
- `cheapest`: spot first, no deadline awareness.
- `cost_slo`: cheapest replica whose learned latency bound meets the request's deadline,
  else the fastest predicted (`--route cost_slo --replica-prices 3,1,1`).
- `cost_slo+protect`: also skips a replica where the new call would push an
  on-time in-flight call past its deadline (`--protect-inflight`).
- `cost_slo+delay`: protection plus a charge of 200 price units per second of
  slowdown the call adds to in-flight calls (`--delay-price 200`).

## Loose deadline: 3 ms per requested token

| rate (req/s) | policy | SLO met | cost / req (vs fast_only) | fast share | p50 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | fast_only | 100.0% | 1.00 | 100% | 38 | 186 |
| 100 | least_loaded | 100.0% | 0.66 | 50% | 72 | 340 |
| 100 | cheapest | 100.0% | 0.33 | 0% | 104 | 495 |
| 100 | cost_slo | 100.0% | 0.33 | 0% | 104 | 495 |
| 100 | cost_slo+protect | 100.0% | 0.33 | 0% | 104 | 495 |
| 100 | cost_slo+delay | 100.0% | 0.33 | 0% | 109 | 585 |
| 200 | fast_only | 98.2% | 1.00 | 100% | 64 | 342 |
| 200 | least_loaded | 100.0% | 0.69 | 53% | 87 | 430 |
| 200 | cheapest | 10.8% | 0.33 | 0% | 689 | 1607 |
| 200 | cost_slo | 98.3% | 0.42 | 37% | 163 | 737 |
| 200 | cost_slo+protect | 97.9% | 0.56 | 52% | 53 | 744 |
| 200 | cost_slo+delay | 97.7% | 0.46 | 43% | 119 | 807 |
| 250 | fast_only | 28.5% | 1.00 | 100% | 508 | 904 |
| 250 | least_loaded | 100.0% | 0.69 | 54% | 50 | 489 |
| 250 | cheapest | 5.9% | 0.33 | 0% | 1597 | 3180 |
| 250 | cost_slo | 98.2% | 0.52 | 46% | 128 | 779 |
| 250 | cost_slo+protect | 97.8% | 0.73 | 76% | 59 | 762 |
| 250 | cost_slo+delay | 96.7% | 0.73 | 70% | 67 | 909 |

## Tight deadline: 2 ms per requested token (spot is ~1 ms idle, ~2 ms at batch 16)

| rate (req/s) | policy | SLO met | cost / req (vs fast_only) | fast share | p50 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | fast_only | 100.0% | 1.00 | 100% | 38 | 186 |
| 100 | least_loaded | 100.0% | 0.66 | 50% | 72 | 340 |
| 100 | cheapest | 97.8% | 0.33 | 0% | 104 | 495 |
| 100 | cost_slo | 98.9% | 0.34 | 8% | 103 | 460 |
| 100 | cost_slo+protect | 99.4% | 0.35 | 10% | 102 | 461 |
| 100 | cost_slo+delay | 98.8% | 0.36 | 11% | 102 | 489 |
| 200 | fast_only | 96.2% | 1.00 | 100% | 64 | 342 |
| 200 | least_loaded | 100.0% | 0.69 | 53% | 87 | 430 |
| 200 | cheapest | 1.4% | 0.33 | 0% | 689 | 1607 |
| 200 | cost_slo | 96.8% | 0.77 | 83% | 48 | 541 |
| 200 | cost_slo+protect | 97.7% | 0.78 | 84% | 47 | 635 |
| 200 | cost_slo+delay | 98.2% | 0.79 | 80% | 50 | 518 |
| 250 | fast_only | 14.5% | 1.00 | 100% | 508 | 904 |
| 250 | least_loaded | 97.8% | 0.69 | 54% | 50 | 489 |
| 250 | cheapest | 0.9% | 0.33 | 0% | 1597 | 3180 |
| 250 | cost_slo | 98.1% | 0.70 | 65% | 54 | 492 |
| 250 | cost_slo+protect | 95.6% | 0.75 | 72% | 56 | 534 |
| 250 | cost_slo+delay | 93.2% | 0.84 | 71% | 72 | 550 |

## Takeaways

- With a deadline the spot pool can usually meet, `cost_slo` keeps 98%+ of
  requests in SLO at **0.33 / 0.42 / 0.52** of all-fast cost at 100 / 200 / 250
  req/s, against 0.66 to 0.69 for least-loaded: **25% to 50% cheaper than
  price-blind balancing**. It moves load to the fast replica only as the spot
  replicas' predicted latency approaches the deadline.
- Deadline-blind cheapest-first collapses as soon as spot queues build (11%
  in SLO at 200 req/s); fast-only collapses past its own capacity (29% at 250).
- Honest limit: with a tight deadline near capacity, `cost_slo` is no better
  than least-loaded (96.8% in SLO at 0.77 cost vs 100% at 0.69 at 200 req/s).

## Charging the batch externality (negative result)

A new call on a continuous-batching replica slows every call already in its
batch, which the newcomer's own prediction ignores. The router now tracks
each in-flight call's predicted finish and deadline, delays them by the
fitted batch term `b` times their estimated remaining tokens whenever a call
joins, and can either charge that delay (`--delay-price`) or refuse a replica
where it would make an on-time call late (`--protect-inflight`).

It does not close the gap above, and mostly costs money:

- Protection moves load to the fast replica: at 3 ms/token and 200 req/s cost
  rises 0.42 -> 0.56 with SLO flat (98.3% -> 97.9%); at 250 req/s 0.52 -> 0.73.
- At the tight 2 ms deadline and 200 req/s the delay charge lifts SLO
  96.8% -> 98.2% for +0.02 cost, but at 250 req/s it drops 98.1% -> 93.2%.
- A side sweep over `delay_price` 20 to 1000 (no protection) found no setting
  that beats plain `cost_slo` on both SLO and cost in any of the four
  near-capacity cells. Below ~100 the charge never flips a decision: one more
  call at batch 32 delays the batch by ~0.2 s in total, small next to the
  price gap of 2 x 64 tokens.

So batch interference is not what holds `cost_slo` back at tight deadlines in
this fleet. Both knobs stay off by default. Untested next suspects: the
learned conformal margin swinging load between pools, and queueing past the
batch limit (where a newcomer waits instead of slowing anyone), which the
`b` term over-charges.

## How it works

`LatencyModel` (`src/posteriorcache/gateway/costroute.py`) fits, per replica,
`latency = a*max_tokens + b*max_tokens*calls_in_flight + c*tokens_in_flight`
by least squares over exponentially decayed sums (decay 0.98), with an active
set that keeps every term non-negative. `a` is idle seconds per token, `b` the
batch slowdown, `c` the wait behind queued work. Replicas with fewer than five
samples count as feasible so they get explored. Instead of a fixed headroom,
the router compares the deadline with the prediction times the 95th
percentile of that replica's recent actual/predicted ratios (split-conformal
style, `slo_quantile`), so a replica the model under-predicts gets a wider
margin automatically. Early versions show why the features matter: a model
with only tokens in flight learned spot replicas as about 1.75 ms/token (they
are 1.0 ms idle), so at a 2 ms deadline it sent most traffic to the fast
replica and cost more than least-loaded.

`/stats` shows each replica's price and learned seconds per token;
`/metrics` adds `posteriorcache_routed_total{route="in_slo"|"slo_fallback"|"protected"}`,
`posteriorcache_router_cost_total` and
`posteriorcache_router_delay_inflicted_seconds_total`. Try it without GPUs:

```bash
posteriorcache-gateway --mock-replicas 3 --mock-replica-scales 1,2.5,2.5 \
  --route cost_slo --replica-prices 3,1,1 --slo-ms 2000
```

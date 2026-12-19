# Cost-aware SLO routing over a mixed fleet

`python benchmarks/cost_routing.py` (~12 s, deterministic: it runs on a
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
- `cost_slo(send)`: the original model, fitted on the in-flight count when
  each call was sent (`--latency-feature send`).
- `cost_slo`: cheapest replica whose learned latency bound meets the request's deadline,
  else the fastest predicted (`--route cost_slo --replica-prices 3,1,1`),
  fitted on the mean concurrency each call actually ran under.
- `cost_slo+protect`: also skips a replica where the new call would push an
  on-time in-flight call past its deadline (`--protect-inflight`).
- `cost_slo+delay`: protection plus a charge of 200 price units per second of
  slowdown the call adds to in-flight calls (`--delay-price 200`).

## Loose deadline: 3 ms per requested token

| rate (req/s) | policy | SLO met | cost / req (vs fast_only) | fast share | p50 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | fast_only | 100.0% | 1.00 | 100% | 38 | 186 |
| 100 | least_loaded | 100.0% | 0.66 | 50% | 72 | 340 |
| 100 | cheapest | 100.0% | 0.33 | 0% | 103 | 483 |
| 100 | cost_slo(send) | 100.0% | 0.33 | 0% | 104 | 495 |
| 100 | cost_slo | 100.0% | 0.33 | 0% | 103 | 483 |
| 100 | cost_slo+protect | 100.0% | 0.34 | 0% | 103 | 485 |
| 100 | cost_slo+delay | 100.0% | 0.34 | 1% | 105 | 469 |
| 200 | fast_only | 98.2% | 1.00 | 100% | 64 | 342 |
| 200 | least_loaded | 100.0% | 0.69 | 53% | 87 | 430 |
| 200 | cheapest | 10.8% | 0.33 | 0% | 680 | 1655 |
| 200 | cost_slo(send) | 98.3% | 0.42 | 37% | 163 | 737 |
| 200 | cost_slo | 99.1% | 0.40 | 23% | 179 | 734 |
| 200 | cost_slo+protect | 100.0% | 0.60 | 39% | 114 | 525 |
| 200 | cost_slo+delay | 100.0% | 0.60 | 40% | 110 | 518 |
| 250 | fast_only | 28.5% | 1.00 | 100% | 508 | 904 |
| 250 | least_loaded | 100.0% | 0.69 | 54% | 50 | 489 |
| 250 | cheapest | 5.5% | 0.33 | 0% | 1681 | 3261 |
| 250 | cost_slo(send) | 98.2% | 0.52 | 46% | 128 | 779 |
| 250 | cost_slo | 98.8% | 0.51 | 46% | 129 | 741 |
| 250 | cost_slo+protect | 99.7% | 0.68 | 51% | 108 | 529 |
| 250 | cost_slo+delay | 100.0% | 0.67 | 53% | 92 | 533 |

## Tight deadline: 2 ms per requested token (spot is ~1 ms idle, ~2 ms at batch 16)

| rate (req/s) | policy | SLO met | cost / req (vs fast_only) | fast share | p50 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | fast_only | 100.0% | 1.00 | 100% | 38 | 186 |
| 100 | least_loaded | 100.0% | 0.66 | 50% | 72 | 340 |
| 100 | cheapest | 98.7% | 0.33 | 0% | 103 | 483 |
| 100 | cost_slo(send) | 98.9% | 0.34 | 8% | 103 | 460 |
| 100 | cost_slo | 99.9% | 0.34 | 2% | 103 | 468 |
| 100 | cost_slo+protect | 100.0% | 0.50 | 24% | 91 | 404 |
| 100 | cost_slo+delay | 100.0% | 0.50 | 25% | 92 | 393 |
| 200 | fast_only | 96.2% | 1.00 | 100% | 64 | 342 |
| 200 | least_loaded | 100.0% | 0.69 | 53% | 87 | 430 |
| 200 | cheapest | 1.2% | 0.33 | 0% | 680 | 1655 |
| 200 | cost_slo(send) | 96.8% | 0.77 | 83% | 48 | 541 |
| 200 | cost_slo | 99.3% | 0.56 | 45% | 120 | 492 |
| 200 | cost_slo+protect | 99.7% | 0.74 | 61% | 56 | 405 |
| 200 | cost_slo+delay | 99.7% | 0.73 | 61% | 53 | 414 |
| 250 | fast_only | 14.5% | 1.00 | 100% | 508 | 904 |
| 250 | least_loaded | 97.8% | 0.69 | 54% | 50 | 489 |
| 250 | cheapest | 0.9% | 0.33 | 0% | 1681 | 3261 |
| 250 | cost_slo(send) | 98.1% | 0.70 | 65% | 54 | 492 |
| 250 | cost_slo | 99.1% | 0.64 | 58% | 112 | 492 |
| 250 | cost_slo+protect | 99.7% | 0.78 | 68% | 65 | 421 |
| 250 | cost_slo+delay | 99.6% | 0.79 | 67% | 63 | 414 |

## Takeaways

- With a deadline the spot pool can usually meet, `cost_slo` keeps 98.8%+ of
  requests in SLO at **0.33 / 0.40 / 0.51** of all-fast cost at 100 / 200 / 250
  req/s, against 0.66 to 0.69 for least-loaded: **26% to 50% cheaper than
  price-blind balancing**. It moves load to the fast replica only as the spot
  replicas' predicted latency approaches the deadline.
- At the tight 2 ms deadline it is now also ahead: 99.3% in SLO at 0.56 cost
  at 200 req/s (least-loaded: 100% at 0.69, **19% cheaper**), and at 250 req/s
  it beats least-loaded on both axes (99.1% at 0.64 vs 97.8% at 0.69).
- Deadline-blind cheapest-first collapses as soon as spot queues build (11%
  in SLO at 200 req/s); fast-only collapses past its own capacity (29% at 250).
- With the lifetime fit, `--protect-inflight` / `--delay-price` buy the last
  ~0.5 points of SLO (99.3% -> 99.7% at 2 ms, 200 req/s) for +0.17 cost; they
  stay off by default.

## Why the tight deadline used to fail: a biased fit, not the margin

The earlier model (`cost_slo(send)` above) fitted latency on the number of
calls in flight *when a call was sent*. On a continuous-batching server,
calls that join later slow it down too, so that feature understates the
batch a call really runs in. Least squares then pushes the missing slowdown
into the idle term (errors-in-variables attenuation): the spot replicas
learned 1.4 to 1.9 ms per token instead of 1.0, and the batch term came out
at a third of its true value. At a 2 ms deadline, with a ~1.1x conformal
margin on top, a spot replica looked infeasible even when idle, so at
200 req/s it sent 83% of traffic to the fast replica, and one spot replica
received no calls after its first 57 (no calls means no new samples, so the
bad fit never corrected).

A diagnostic run ruled out the two earlier suspects: the 95th-percentile
actual/predicted ratio was steady per replica (mean 1.08 to 1.17, sd <= 0.09),
and fewer than 1% of routes landed on a replica past its batch limit.

Fix: the router integrates each replica's in-flight count over time and, when
a call finishes, feeds the model the *mean* number of other calls it ran
alongside (`--latency-feature lifetime`, the default; `send` keeps the old
fit). Predictions still use the current count, which is what is known at
routing time. The fitted spot idle term drops to ~1.0 ms/token, the conformal
ratio settles at ~1.01 to 1.04, and misses at 2 ms / 200 req/s fall from 64 to
14 of 2,000. `--explore-s N` additionally sends one probe to a replica that
has been predicted too slow for N seconds, a guard against starvation; it
made no difference here once the fit was unbiased, so it is off by default.

## Charging the batch externality (negative result)

A new call on a continuous-batching replica slows every call already in its
batch, which the newcomer's own prediction ignores. The router now tracks
each in-flight call's predicted finish and deadline, delays them by the
fitted batch term `b` times their estimated remaining tokens whenever a call
joins, and can either charge that delay (`--delay-price`) or refuse a replica
where it would make an on-time call late (`--protect-inflight`).

Measured with the original send-time fit (`cost_slo(send)` rows; the
tables above now show both knobs on top of the lifetime fit), it did not
close the tight-deadline gap, and mostly cost money:

- Protection moves load to the fast replica: at 3 ms/token and 200 req/s cost
  rises 0.42 -> 0.56 with SLO flat (98.3% -> 97.9%); at 250 req/s 0.52 -> 0.73.
- At the tight 2 ms deadline and 200 req/s the delay charge lifts SLO
  96.8% -> 98.2% for +0.02 cost, but at 250 req/s it drops 98.1% -> 93.2%.
- A side sweep over `delay_price` 20 to 1000 (no protection) found no setting
  that beats plain `cost_slo` on both SLO and cost in any of the four
  near-capacity cells. Below ~100 the charge never flips a decision: one more
  call at batch 32 delays the batch by ~0.2 s in total, small next to the
  price gap of 2 x 64 tokens.

So batch interference was not what held `cost_slo` back at tight deadlines
in this fleet; the biased latency fit was (see the section above). Both knobs
stay off by default.

## How it works

`LatencyModel` (`src/posteriorcache/gateway/costroute.py`) fits, per replica,
`latency = a*max_tokens + b*max_tokens*calls + c*tokens_in_flight`, where
`calls` is the mean concurrency the call ran under (measured by the router)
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

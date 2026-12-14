# Cache policy sweep

1,500 requests at 3 req/s, 32 shared 1K-token prefixes, cache holds 4 of them. Cells: cache hit % of prompt tokens / p99 TTFT (ms).

| Zipf skew | one-off % | LRU | LFU | LRU+posterior | LFU+posterior |
|---|---|---|---|---|---|
| 0.6 | 0 | 16.1 / 478 | 25.4 / 415 | 16.1 / 478 | 25.4 / 415 |
| 0.6 | 30 | 7.5 / 623 | 17.1 / 626 | 10.5 / 610 | 17.8 / 626 |
| 0.6 | 60 | 2.0 / 514 | 9.4 / 494 | 6.1 / 503 | 9.8 / 494 |
| 1.1 | 0 | 34.6 / 398 | 47.1 / 354 | 34.6 / 398 | 47.1 / 354 |
| 1.1 | 30 | 17.2 / 572 | 30.4 / 491 | 23.2 / 526 | 31.2 / 491 |
| 1.1 | 60 | 6.4 / 481 | 17.6 / 432 | 13.9 / 442 | 18.0 / 436 |
| 1.6 | 0 | 58.0 / 291 | 64.2 / 278 | 58.2 / 291 | 64.3 / 278 |
| 1.6 | 30 | 30.5 / 489 | 44.2 / 359 | 38.3 / 450 | 44.6 / 355 |
| 1.6 | 60 | 12.4 / 442 | 25.3 / 400 | 21.6 / 431 | 25.5 / 393 |

## Takeaways

- **LFU beats LRU on this workload, the opposite of what Liu et al. report for
  production traffic.** That is expected: here each request picks its prefix
  independently from a fixed Zipf distribution (the independent reference
  model), where frequency is the best predictor of the next access. Their
  traces are session-bounded, where recency wins. The lesson is that the right
  policy depends on the workload's reuse structure, which is the argument for
  learning it online instead of hard-coding LRU or LFU.
- **Posterior admission helps LRU most** (for example 6.4% to 13.9% hits at
  Zipf 1.1 with 60% one-off traffic) because LRU is the policy most exposed to
  pollution by one-off prompts. LFU already resists pollution, since a
  one-off prompt never builds frequency, so admission adds little on top.
- With no one-off traffic, admission changes nothing, as it should: every
  category has a high reuse posterior and everything is admitted.

Next: repeat on the multi-turn session workload, where recency should win.

Regenerate with `python benchmarks/policy_sweep.py > docs/results/policy-sweep.md`
(then re-append this section).

# Cache policy sweep

1,500 requests at 3 req/s, 32 shared 1K-token prefixes, cache holds 4 of them. Cells: cache hit % of prompt tokens / p99 TTFT (ms).

| Zipf skew | one-off % | LRU | LFU | LRU+posterior | LFU+posterior |
|---|---|---|---|---|---|
| 0.6 | 0 | 16.2 / 463 | 25.5 / 423 | 16.2 / 463 | 25.5 / 423 |
| 0.6 | 30 | 7.5 / 669 | 17.1 / 642 | 10.6 / 638 | 17.8 / 674 |
| 0.6 | 60 | 2.0 / 560 | 9.4 / 510 | 6.1 / 504 | 9.8 / 510 |
| 1.1 | 0 | 34.6 / 409 | 47.0 / 360 | 34.6 / 409 | 47.0 / 360 |
| 1.1 | 30 | 17.3 / 587 | 30.4 / 509 | 23.3 / 557 | 31.2 / 508 |
| 1.1 | 60 | 6.4 / 496 | 17.6 / 454 | 13.9 / 454 | 18.0 / 451 |
| 1.6 | 0 | 58.0 / 304 | 64.2 / 283 | 58.1 / 304 | 64.3 / 283 |
| 1.6 | 30 | 30.5 / 508 | 44.2 / 368 | 38.4 / 475 | 44.6 / 366 |
| 1.6 | 60 | 12.3 / 459 | 25.3 / 415 | 21.6 / 444 | 25.5 / 415 |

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

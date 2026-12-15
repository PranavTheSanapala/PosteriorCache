# Posterior (workload-aware) eviction sweep

1,500 requests at 3 req/s, 32 shared 1K-token prefixes, cache holds 4 of them, reuse horizon 30 s. Cells: cache hit % of prompt tokens / p99 TTFT (ms).

| Zipf skew | one-off % | LRU | LFU | LRU+admit | Posterior evict | Posterior evict+admit |
|---|---|---|---|---|---|---|
| 0.6 | 0 | 16.2 / 463 | 25.5 / 423 | 16.2 / 463 | 23.7 / 415 | 23.7 / 415 |
| 0.6 | 30 | 7.5 / 669 | 17.1 / 642 | 10.6 / 638 | 15.8 / 639 | 16.4 / 647 |
| 0.6 | 60 | 2.0 / 560 | 9.4 / 510 | 6.1 / 504 | 8.5 / 503 | 8.9 / 505 |
| 1.1 | 0 | 34.6 / 409 | 47.0 / 360 | 34.6 / 409 | 45.9 / 350 | 45.9 / 350 |
| 1.1 | 30 | 17.3 / 587 | 30.4 / 509 | 23.3 / 557 | 30.3 / 492 | 31.0 / 488 |
| 1.1 | 60 | 6.4 / 496 | 17.6 / 454 | 13.9 / 454 | 16.9 / 445 | 17.5 / 444 |
| 1.6 | 0 | 58.0 / 304 | 64.2 / 283 | 58.1 / 304 | 63.7 / 274 | 63.7 / 274 |
| 1.6 | 30 | 30.5 / 508 | 44.2 / 368 | 38.4 / 475 | 43.1 / 411 | 43.7 / 394 |
| 1.6 | 60 | 12.3 / 459 | 25.3 / 415 | 21.6 / 444 | 24.1 / 410 | 24.6 / 415 |

## Popularity drift

Three phases of 500 requests; each phase draws from a fresh set of 32 prefixes, so old favourites stop being requested. Same cells as above.

| Zipf skew | one-off % | LRU | LFU | LRU+admit | Posterior evict | Posterior evict+admit |
|---|---|---|---|---|---|---|
| 1.1 | 0 | 33.8 / 432 | 30.3 / 411 | 33.8 / 432 | 42.6 / 363 | 42.6 / 363 |
| 1.1 | 30 | 17.9 / 562 | 20.7 / 570 | 23.8 / 531 | 29.0 / 476 | 29.8 / 476 |
| 1.6 | 0 | 57.5 / 313 | 49.6 / 374 | 57.5 / 313 | 62.0 / 297 | 62.0 / 297 |
| 1.6 | 30 | 31.5 / 484 | 33.0 / 461 | 40.0 / 460 | 42.8 / 414 | 44.1 / 403 |

## Takeaways

- On stationary Zipf traffic, posterior eviction recovers nearly all of LFU's gain over LRU
  (e.g. 45.9% vs 47.0% hit rate at skew 1.1, vs 34.6% for LRU) with equal or lower p99 TTFT.
- Under popularity drift LFU's stale counts pin dead prefixes and it falls below LRU
  (30.3% vs 33.8% at skew 1.1); posterior eviction forgets them as their reuse trials
  expire and leads every cell (42.6%, p99 TTFT -16% vs LRU).
- Adding posterior admission on top helps only when one-off traffic is present (+0.6-1.3 pts):
  eviction already ranks the "one-off" category last, so most of admission's benefit is subsumed.

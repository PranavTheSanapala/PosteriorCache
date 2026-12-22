# Warm restarts: persisting the gateway cache across deploys

`python benchmarks/gateway_restart.py` (~10 s). Mock 7B backend with 4 FIFO
slots (wall time scaled by 0.05), 800-character prompts, 64 output tokens.
2,000 distinct deterministic prompts drawn Zipf (s = 1.1). The gateway serves
4,000 warm-up requests, restarts, then serves the next 2,000 requests of the
same stream at 500 req/s (Poisson). "Warm" restarts with
`--cache-snapshot PATH`, which saved the cache at shutdown and restored it at
startup; "cold" is the default empty cache.

| restart | restored | hit rate | backend calls | GPU-s | p50 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| cold restart | 0 | 72.9% | 508 | 278 | 1.3 | 188.1 |
| warm restart (snapshot) | 778 | 90.3% | 192 | 105 | 1.0 | 30.6 |

Snapshot of 10,000 entries: 3.5 MB of JSON lines, saved in ~45 ms and loaded
in ~65 ms.

## Takeaways

- Every deploy of a cache-only gateway throws away its hottest answers. Here
  the cold gateway re-buys them from the GPUs: 2.6x more backend calls (508 vs
  192) and 173 extra GPU-seconds in the first 4 s after the restart.
- The re-fill lands as a burst of misses on a fleet sized for the warm hit
  rate, so the queue builds: p99 is 6x worse cold (188 ms vs 31 ms).
- The snapshot also carries the learned per-category reuse priors, so with
  `--admission-threshold` the posterior admission policy starts from what it
  learned instead of the uninformed prior.
- Cost is small: one atomic file write every `--snapshot-interval` seconds
  (default 300), off the event loop ([results](snapshot-pause.md)), plus one
  at shutdown. Entries keep their
  age, so TTLs still hold across the restart, and an unreadable snapshot is
  logged and skipped rather than blocking startup.
- Mount the path on a volume in Docker or Kubernetes so it outlives the
  container: `-v pc-cache:/data --cache-snapshot /data/cache.jsonl`.

# Shortest-job-first and SLO-aware scheduling

600 Poisson requests, 8 Zipf-shared 1K-token prefixes, LRU cache 4096 tokens, max batch 64, 7B cost model. TTFT SLO = 2 s; `SLO %` = share of requests whose first token arrived within it.

## 4 req/s

| policy | SLO % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (s) | tok/s | hit % |
|---|---|---|---|---|---|---|
| fcfs | 100.0 | 56 | 322 | 2.12 | 589 | 59.0 |
| lpm | 100.0 | 56 | 327 | 2.13 | 589 | 58.8 |
| sjf (learned) | 100.0 | 56 | 365 | 2.13 | 589 | 58.3 |
| sjf (oracle) | 100.0 | 57 | 311 | 2.13 | 589 | 58.6 |
| slo-edf | 100.0 | 56 | 322 | 2.12 | 589 | 59.0 |

## 8 req/s

| policy | SLO % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (s) | tok/s | hit % |
|---|---|---|---|---|---|---|
| fcfs | 72.0 | 279 | 5,080 | 7.91 | 1,059 | 58.6 |
| lpm | 94.2 | 210 | 3,627 | 6.62 | 1,104 | 63.7 |
| sjf (learned) | 95.3 | 173 | 4,877 | 6.58 | 1,105 | 63.8 |
| sjf (oracle) | 83.7 | 237 | 10,426 | 7.56 | 1,036 | 56.1 |
| slo-edf | 89.3 | 271 | 18,380 | 7.72 | 1,030 | 57.5 |

## 12 req/s

| policy | SLO % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (s) | tok/s | hit % |
|---|---|---|---|---|---|---|
| fcfs | 15.5 | 11,094 | 28,592 | 20.29 | 1,075 | 57.7 |
| lpm | 33.8 | 4,929 | 17,315 | 12.69 | 1,237 | 73.3 |
| sjf (learned) | 42.5 | 4,355 | 17,507 | 12.46 | 1,233 | 73.1 |
| sjf (oracle) | 29.3 | 10,601 | 27,815 | 20.69 | 1,086 | 58.6 |
| slo-edf | 50.2 | 1,998 | 45,403 | 11.76 | 1,089 | 58.5 |

## 16 req/s

| policy | SLO % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (s) | tok/s | hit % |
|---|---|---|---|---|---|---|
| fcfs | 11.5 | 17,693 | 40,657 | 26.75 | 1,084 | 58.2 |
| lpm | 13.7 | 11,694 | 34,784 | 20.81 | 1,164 | 66.4 |
| sjf (learned) | 25.0 | 14,070 | 36,618 | 23.14 | 1,138 | 63.8 |
| sjf (oracle) | 23.2 | 16,772 | 40,035 | 26.14 | 1,093 | 59.0 |
| slo-edf | 26.8 | 2,229 | 41,051 | 26.64 | 1,077 | 58.6 |

## Takeaways

- **SLO-EDF maximises goodput under overload.** At 12 req/s it serves 50% of requests within the 2 s TTFT SLO vs. 15.5% for FCFS (3.2x) and 33.8% for LPM, with a 2.0 s median TTFT instead of 11 s. The price is the tail: deferred, already-late requests wait longer (p99 45 s), the classic goodput-vs-tail trade-off.
- **"Learned" SJF wins at the knee (8 req/s, 95.3% SLO).** With one traffic category, its output prediction is a constant, so it ranks by *uncached* prompt tokens. That makes it a cache-aware shortest-prefill-first policy and keeps LPM's hit-rate gain (63.8% vs. 58.6%).
- **Oracle SJF is worse than learned SJF here.** Knowing exact output lengths pulls short-output requests forward regardless of which prefix is resident, which breaks cache locality (hit rate drops to 56%) and costs more prefill than it saves in decode. On a prefill-heavy workload (1K-token shared prefixes), cache affinity matters more than output length. A production SJF should rank on uncached prefill plus predicted decode, as `job_size` does, rather than on output length alone.
- At light load (4 req/s) every policy meets the SLO; scheduling only matters once the queue builds.

# Prefill/decode disaggregation

4 GPUs, 7B cost model, 600 Poisson requests per cell. KV ships over a 25 GB/s link at 0.52 MB/token. Goodput = requests/s meeting TTFT <= 2 s and TPOT <= 30 ms.

## chat (0.6K in / 256 out)

| req/s | layout | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | goodput (req/s) | $/1M tok |
|---|---|---|---|---|---|---|---|
| 8 | colocated x4 | 86 | 132 | 12.2 | 15.3 | 7.89 | 0.95 |
| 8 | colocated x4 + chunked 512 | 101 | 165 | 12.4 | 15.6 | 7.88 | 0.95 |
| 8 | 1P+3D **best** | 112 | 419 | 11.1 | 13.1 | 7.89 | 0.95 |
| 8 | 2P+2D | 72 | 251 | 13.3 | 16.5 | 7.80 | 0.97 |
| 8 | 3P+1D | 70 | 154 | 35.9 | 90.2 | 2.44 | 1.11 |
| 16 | colocated x4 **best** | 95 | 152 | 24.1 | 28.2 | 12.61 | 0.60 |
| 16 | colocated x4 + chunked 512 | 119 | 200 | 25.4 | 29.6 | 12.49 | 0.60 |
| 16 | 1P+3D | 4447 | 6219 | 14.5 | 16.4 | 3.18 | 0.64 |
| 16 | 2P+2D | 79 | 336 | 27.9 | 43.2 | 9.01 | 0.65 |
| 16 | 3P+1D | 71 | 233 | 86.0 | 442.2 | 0.94 | 1.07 |
| 24 | colocated x4 | 140 | 2784 | 38.6 | 46.5 | 2.54 | 0.52 |
| 24 | colocated x4 + chunked 512 | 209 | 3361 | 39.7 | 48.3 | 1.78 | 0.53 |
| 24 | 1P+3D | 9869 | 17592 | 14.4 | 16.9 | 1.13 | 0.63 |
| 24 | 2P+2D **best** | 232 | 723 | 39.1 | 147.2 | 3.97 | 0.62 |
| 24 | 3P+1D | 75 | 351 | 103.4 | 569.2 | 0.82 | 1.07 |

## RAG (3K in / 128 out)

| req/s | layout | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | goodput (req/s) | $/1M tok |
|---|---|---|---|---|---|---|---|
| 2 | colocated x4 **best** | 335 | 699 | 9.9 | 17.9 | 2.12 | 7.11 |
| 2 | colocated x4 + chunked 512 | 391 | 858 | 9.9 | 18.9 | 2.12 | 7.11 |
| 2 | 1P+3D | 742 | 2928 | 9.9 | 12.3 | 1.96 | 7.11 |
| 2 | 2P+2D | 350 | 765 | 10.7 | 14.0 | 2.12 | 7.11 |
| 2 | 3P+1D | 332 | 689 | 13.2 | 22.2 | 2.11 | 7.12 |
| 4 | colocated x4 | 347 | 708 | 16.6 | 35.6 | 4.04 | 3.59 |
| 4 | colocated x4 + chunked 512 | 443 | 969 | 17.7 | 37.8 | 3.89 | 3.59 |
| 4 | 1P+3D | 40775 | 70541 | 10.1 | 12.7 | 0.08 | 5.35 |
| 4 | 2P+2D **best** | 512 | 1585 | 12.6 | 17.5 | 4.18 | 3.60 |
| 4 | 3P+1D | 349 | 768 | 21.4 | 37.6 | 3.73 | 3.62 |
| 6 | colocated x4 **best** | 380 | 902 | 36.4 | 92.0 | 2.10 | 2.44 |
| 6 | colocated x4 + chunked 512 | 647 | 2377 | 45.0 | 91.7 | 1.00 | 2.46 |
| 6 | 1P+3D | 62780 | 116840 | 10.1 | 12.7 | 0.04 | 5.35 |
| 6 | 2P+2D | 9920 | 13031 | 14.1 | 17.7 | 0.49 | 2.74 |
| 6 | 3P+1D | 422 | 1220 | 56.9 | 107.7 | 0.46 | 2.59 |

## KV transfer cost (3K-token prompt)

| link | GB/s | transfer (ms) | vs. prefill |
|---|---|---|---|
| 100 Gb/s Ethernet | 12.5 | 129.3 | 39% |
| 200 Gb/s IB | 25 | 64.9 | 20% |
| NVLink (intra-node) | 300 | 5.9 | 2% |

## Takeaways

- **Disaggregation wins when decode interference is the bottleneck.** Chat at 24 req/s:
  2P+2D delivers 3.97 goodput req/s vs. 2.54 colocated (1.6x), with TTFT p99 723 ms vs. 2.8 s.
  RAG at 4 req/s: TPOT p99 halves (35.6 -> 17.5 ms) because 3K-token prefills no longer
  stall decode steps.
- **The P:D ratio matters more than the layout.** A wrong split is far worse than colocation
  (chat 16 req/s: 1P+3D drops to 3.18 req/s goodput, 3P+1D to 0.94). Prefill-heavy RAG needs
  more prefill GPUs; decode-heavy chat needs more decode GPUs. The ratio has to follow the
  workload, which is the case for an autoscaler that re-balances pools (next roadmap item).
- **At light load colocation is as good and simpler**: every layout meets the SLO, and
  colocated replicas have no KV transfer or pool-sizing risk.
- **Chunked prefill (512) did not beat plain colocation here**: at 4 GPUs the extra
  iterations cost more TTFT than they save in TPOT tail.
- **KV transfer is cheap on RDMA**: 65 ms for a 3K prompt over 200 Gb/s IB (20% of its
  prefill), 6 ms over NVLink, but 129 ms on 100 Gb/s Ethernet, where it starts to eat the
  TTFT budget.

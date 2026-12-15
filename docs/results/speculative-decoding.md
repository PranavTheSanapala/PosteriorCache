# Speculative decoding

Draft k=4 tokens per step, draft step = 8% of a target step, 7B cost model.

## Decode speedup by batch size and context length (alpha = 0.7)

| context \ batch | 1 | 8 | 32 | 128 | 256 |
|---|---|---|---|---|---|
| 128 | 2.03x | 1.66x | 1.17x | 0.82x | 0.74x |
| 1,000 | 2.03x | 1.72x | 1.40x | 1.21x | 1.17x |
| 8,000 | 2.04x | 1.91x | 1.86x | 1.84x | 1.84x |
| 32,000 | 2.06x | 2.03x | 2.03x | 2.03x | 2.03x |

## Best draft length k (1K context; k=0 means turn speculation off)

| alpha \ batch | 1 | 8 | 32 | 128 | 256 |
|---|---|---|---|---|---|
| 0.5 | k=2 (1.48x) | k=2 (1.34x) | k=1 (1.20x) | k=1 (1.13x) | k=1 (1.12x) |
| 0.7 | k=4 (2.03x) | k=3 (1.73x) | k=2 (1.47x) | k=2 (1.33x) | k=2 (1.30x) |
| 0.9 | k=10 (3.57x) | k=8 (2.74x) | k=6 (2.10x) | k=5 (1.79x) | k=4 (1.73x) |

## Simulated serving (600 requests, continuous batching, max batch 64)

| load (req/s) | spec | tok/s | TPOT p50 (ms) | E2E p99 (s) | accepted/step |
|---|---|---|---|---|---|
| 2 | off | 298 | 10.70 | 5.66 | 1.00 |
| 2 | k=4 | 299 | 5.22 | 2.76 | 2.75 |
| 10 | off | 1,097 | 55.54 | 31.67 | 1.00 |
| 10 | k=4 | 1,220 | 48.80 | 25.91 | 2.75 |
| 30 | off | 1,108 | 55.61 | 63.27 | 1.00 |
| 30 | k=4 | 1,232 | 49.86 | 55.84 | 2.75 |

## Takeaways

- At batch 1, k=4 with 70% acceptance roughly halves time per output token (2.0x), matching the closed form of Leviathan et al.
- With short contexts the gain collapses at scale and inverts past batch ~64: verifying k extra positions per sequence turns into real matmul work once decode is no longer memory bound.
- Long contexts keep decode memory bound (KV reads dominate), so speculation stays near 2x even at batch 256. This is MagicDec's argument for speculating harder on long-context serving.
- The best k shrinks as the batch grows; a gateway should pick k per batch size and acceptance rate (SmartSpec-style) and switch speculation off when `best_k` returns 0.
- In the simulated server, speculation halves TPOT at light load but only buys ~11% throughput under overload, because there iteration time is dominated by un-chunked prefill. Combining it with chunked prefill is the obvious next experiment.

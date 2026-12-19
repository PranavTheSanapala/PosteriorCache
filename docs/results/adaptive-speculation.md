# Adaptive speculative decoding

600 requests per load, continuous batching (max batch 128), 7B cost model, draft step = 8% of a target step. Each request is code / chat / creative with true per-token acceptance 0.9 / 0.65 / 0.3. `posterior` starts from a Beta(1,1) prior per category, updates it from every verify step, and each iteration picks k in 0..8 that maximises expected tokens/s for the batch's category mix; `oracle` knows the true rates.

| load (req/s) | policy | tok/s | TPOT p50 (ms) | E2E p99 (s) | tokens/step | k used |
|---|---|---|---|---|---|---|
| 2 | off | 298 | 10.70 | 5.66 | 1.00 | - |
| 2 | fixed k=2 | 299 | 6.12 | 3.66 | 1.92 | k=2 |
| 2 | fixed k=4 | 299 | 5.94 | 4.20 | 2.26 | k=4 |
| 2 | fixed k=8 | 299 | 7.17 | 5.59 | 2.48 | k=8 |
| 2 | posterior | 299 | 5.91 | 4.03 | 2.24 | k=1 36%, k=3 17% |
| 2 | oracle | 299 | 5.96 | 4.10 | 2.25 | k=1 36%, k=3 17% |
| 10 | off | 1,163 | 100.35 | 43.00 | 1.00 | - |
| 10 | fixed k=2 | 1,238 | 78.06 | 44.07 | 1.92 | k=2 |
| 10 | fixed k=4 | 1,141 | 84.10 | 52.50 | 2.25 | k=4 |
| 10 | fixed k=8 | 951 | 105.18 | 68.58 | 2.48 | k=8 |
| 10 | posterior | 1,253 | 82.00 | 40.83 | 1.67 | k=1 60%, k=2 26% |
| 10 | oracle | 1,251 | 81.57 | 41.39 | 1.69 | k=1 59%, k=2 27% |
| 30 | off | 1,184 | 102.08 | 61.65 | 1.00 | - |
| 30 | fixed k=2 | 1,256 | 87.03 | 57.91 | 1.92 | k=2 |
| 30 | fixed k=4 | 1,160 | 89.29 | 65.29 | 2.26 | k=4 |
| 30 | fixed k=8 | 962 | 106.85 | 81.91 | 2.48 | k=8 |
| 30 | posterior | 1,277 | 88.89 | 57.00 | 1.66 | k=1 66%, k=2 27% |
| 30 | oracle | 1,275 | 88.93 | 57.89 | 1.66 | k=1 65%, k=2 29% |
| 60 | off | 1,185 | 102.03 | 67.91 | 1.00 | - |
| 60 | fixed k=2 | 1,257 | 87.11 | 64.54 | 1.92 | k=2 |
| 60 | fixed k=4 | 1,161 | 89.42 | 70.85 | 2.26 | k=4 |
| 60 | fixed k=8 | 961 | 108.22 | 86.97 | 2.48 | k=8 |
| 60 | posterior | 1,279 | 88.77 | 63.15 | 1.65 | k=1 66%, k=2 24% |
| 60 | oracle | 1,276 | 88.79 | 63.36 | 1.65 | k=1 68%, k=2 25% |

## Learned acceptance (posterior mean after the run)

| load (req/s) | code | chat | creative |
|---|---|---|---|
| true | 0.90 | 0.65 | 0.30 |
| 2 | 0.90 | 0.65 | 0.30 |
| 10 | 0.90 | 0.65 | 0.30 |
| 30 | 0.90 | 0.65 | 0.30 |
| 60 | 0.90 | 0.65 | 0.30 |

## Takeaways

- The posterior converges to the true per-category acceptance within the run and
  then tracks the oracle to within 0.3% tok/s at every load: learning alpha costs
  almost nothing.
- Without tuning it matches or beats the best fixed draft length at every load
  (+2% over k=2, +10% over k=4, +33% over k=8 under overload) and has the
  lowest E2E p99 from 10 req/s up. A fixed k that suits light load (k=4-8) is
  a net loss once batches grow (k=8: -19% vs no speculation).
- One k per batch is the limit here: the policy settles on k=1-2 because creative
  requests drag the batch average down. Per-request draft lengths (long drafts
  for code, none for creative, as in SpecServe/AdaSpec) are the next step.

Reproduce: `python benchmarks/adaptive_spec_sweep.py` (~2 s).

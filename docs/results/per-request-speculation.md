# Per-request speculative draft lengths

600 requests per load, continuous batching (max batch 128), 7B cost model, draft step = 8% of a target step. Each request is code / chat / creative with true per-token acceptance 0.9 / 0.65 / 0.3. Batch-wide policies pick one k in 0..8 per decode iteration from the batch's category mix; per-request policies pick k_i per row (draft depth = max k_i, verify work = sum k_i) by Dinkelbach iteration on the batch's tokens/s. Posterior policies learn acceptance with a Beta(1,1) prior per category. "fair X%" is the per-request posterior with `max_slowdown=X`: no category's expected time per token may exceed (1+X) times its time under the best batch-wide k (`--spec-max-slowdown` in the CLI).

| load (req/s) | policy | tok/s | TPOT p50 (ms) | code / chat / creative TPOT p50 (ms) | E2E p99 (s) | tokens/step | typical k (code/chat/creative) |
|---|---|---|---|---|---|---|---|
| 2 | batch-wide posterior | 299 | 5.9 | 3.3 / 5.9 / 9.5 | 4.03 | 2.24 | 1 (all) |
| 2 | batch-wide oracle | 299 | 6.0 | 3.3 / 6.0 / 9.5 | 4.10 | 2.25 | 1 (all) |
| 2 | per-request posterior | 299 | 5.9 | 3.2 / 5.9 / 9.7 | 4.08 | 2.27 | 8/3/1 |
| 2 | per-request oracle | 299 | 5.9 | 3.2 / 6.0 / 9.6 | 4.14 | 2.27 | 8/3/1 |
| 2 | per-request fair 0% | 299 | 5.9 | 3.2 / 5.9 / 9.5 | 4.03 | 2.24 | 8/3/1 |
| 2 | per-request fair 25% | 299 | 5.9 | 3.2 / 5.9 / 9.7 | 4.08 | 2.27 | 8/3/1 |
| 2 | per-request fair 50% | 299 | 5.9 | 3.2 / 5.9 / 9.7 | 4.08 | 2.27 | 8/3/1 |
| 10 | batch-wide posterior | 1,253 | 82.0 | 72.2 / 85.7 / 107.6 | 40.83 | 1.67 | 1 (all) |
| 10 | batch-wide oracle | 1,251 | 81.6 | 71.5 / 85.4 / 106.5 | 41.39 | 1.69 | 1 (all) |
| 10 | per-request posterior | 1,246 | 68.5 | 52.1 / 75.1 / 142.2 | 46.54 | 1.71 | 2/2/0 |
| 10 | per-request oracle | 1,245 | 68.5 | 53.1 / 74.9 / 139.3 | 46.72 | 1.73 | 2/2/0 |
| 10 | per-request fair 0% | 1,251 | 81.9 | 72.1 / 84.9 / 108.4 | 41.36 | 1.68 | 1/1/1 |
| 10 | per-request fair 25% | 1,255 | 75.2 | 63.6 / 80.1 / 120.6 | 43.40 | 1.82 | 2/2/1 |
| 10 | per-request fair 50% | 1,247 | 68.1 | 54.8 / 72.8 / 141.6 | 46.50 | 1.70 | 2/2/0 |
| 30 | batch-wide posterior | 1,277 | 88.9 | 77.6 / 90.6 / 118.9 | 57.00 | 1.66 | 1 (all) |
| 30 | batch-wide oracle | 1,275 | 88.9 | 78.0 / 91.5 / 119.4 | 57.89 | 1.66 | 1 (all) |
| 30 | per-request posterior | 1,268 | 76.4 | 56.1 / 78.6 / 160.5 | 60.42 | 1.66 | 2/2/0 |
| 30 | per-request oracle | 1,271 | 77.3 | 55.8 / 79.8 / 160.1 | 60.29 | 1.70 | 2/2/0 |
| 30 | per-request fair 0% | 1,277 | 88.9 | 77.6 / 90.6 / 118.9 | 57.00 | 1.66 | 1/1/1 |
| 30 | per-request fair 25% | 1,281 | 82.0 | 66.3 / 84.3 / 134.6 | 57.92 | 1.80 | 2/2/1 |
| 30 | per-request fair 50% | 1,268 | 76.4 | 56.1 / 78.6 / 160.5 | 60.42 | 1.66 | 2/2/0 |
| 60 | batch-wide posterior | 1,279 | 88.8 | 78.0 / 91.0 / 118.7 | 63.15 | 1.65 | 1 (all) |
| 60 | batch-wide oracle | 1,276 | 88.8 | 77.5 / 92.1 / 119.2 | 63.36 | 1.65 | 1 (all) |
| 60 | per-request posterior | 1,267 | 76.7 | 55.5 / 79.5 / 160.7 | 65.05 | 1.66 | 2/2/0 |
| 60 | per-request oracle | 1,273 | 76.4 | 56.3 / 78.6 / 159.8 | 64.69 | 1.70 | 2/2/0 |
| 60 | per-request fair 0% | 1,278 | 89.3 | 77.0 / 91.3 / 119.1 | 63.24 | 1.67 | 1/1/1 |
| 60 | per-request fair 25% | 1,282 | 81.8 | 66.7 / 84.4 / 134.2 | 63.31 | 1.82 | 2/2/1 |
| 60 | per-request fair 50% | 1,267 | 76.7 | 55.5 / 79.5 / 160.7 | 65.05 | 1.66 | 2/2/0 |

## Takeaways

- Under load, per-request drafts cut median TPOT ~14% (88.9 -> 76.4 ms at 30 req/s): code rows get k=2 and run ~28% faster, chat ~13% faster.
- It is a redistribution, not free throughput: creative rows get k=0 and their TPOT rises ~35%, total tok/s is flat (-1%) and E2E p99 is 3-14% worse, because the engine is compute bound and creative requests now hold batch slots longer.
- At light load both policies are memory bound and nearly identical; per-request drafts long (k=8) only for code.
- The posterior matches the oracle within ~1%, as in the batch-wide case.
- A fairness cap turns this into a dial. At 25% it keeps about half the median TPOT win (88.9 -> 82.0 ms at 30 req/s, code still 15% faster) while creative rows slow down 13% instead of 35%, tok/s is flat (+0.3%) and E2E p99 only rises 1.6% (vs 6%). It does so by giving creative rows k=1 again.
- 0% collapses to the batch-wide plan (k=1 for all): under load the round is compute bound, so any extra draft for code makes the round longer for creative. 50% is loose enough that the unconstrained plan is already feasible.
- Use unconstrained per-request drafts when the SLO is median/interactive TPOT on draft-friendly traffic, a 20-30% cap when every category has a TPOT SLO, and batch-wide k when tail E2E matters most.


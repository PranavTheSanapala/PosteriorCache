# Verified semantic cache: learn the threshold from an error budget

> **Removed from the gateway on Dec 28, 2026.** On questions real customers asked and
> answers from a real model it served nothing at a budget of 2% or 5%, even with an 8B
> model as judge: [the semantic cache on real questions](semantic-real.md). This page
> stays as a record of a simulated result that did not hold. Its code and flags are in
> commit [`23aaf29`](https://github.com/PranavTheSanapala/softmaxx/tree/23aaf29).

**Question.** A semantic cache answers near-duplicate prompts, but one cosine
threshold has to fit all traffic. Rewordings of an FAQ are safe at 0.85;
"convert 5 km to miles" vs "convert 15 km to miles" is wrong at 0.95. Can the
gateway learn a safe cut-off per traffic type, with labels it already has?

**Method.** `VerifiedThreshold` (src/softmaxx/gateway/verified.py),
enabled with `--semantic-max-error 0.02`:

- Candidates down to `--semantic-min-sim` (0.7) are scored in 0.02-wide
  similarity bins per category (`X-Softmaxx-Category`).
- An unsure candidate is treated as a miss. The backend answers anyway, and
  the gateway compares that answer with the cached one (word-set Jaccard >= 0.8
  by default; pluggable judge). That label costs nothing extra.
- A candidate in bin b is served when a Beta posterior over the labels of all
  bins >= b (the error rate a threshold at b would have) has a 95% lower bound
  above 1 - max_error, and bin b has >= 5 labels of its own with an error
  within 4x the budget.
- 2% of confident hits are still sent upstream (`--semantic-audit`), so a
  bin that turns bad closes again.

**Setup.** `python benchmarks/semantic_verify.py` (~20 s). 8,000 requests,
half FAQ (48 intents sharing templates, e.g. "reset my password" vs "reset my
email", 7 wordings plus typos), half unit conversions (120 intents, e.g.
"5 km to miles" vs "15 km to miles" vs "5 miles to km"). Intents Zipf(1.1).
An exact cache sits in front, as in the gateway. A served candidate whose
answer differs from the true one is a wrong hit.

| policy | backend calls | 2nd-half calls | semantic hits | wrong hits | faq wrong | units wrong | learned threshold (faq / units) |
|---|---|---|---|---|---|---|---|
| fixed 0.75 | 172 (2.1%) | 26 | 78.6% | 47.12% | 16.24% | 79.03% | - |
| fixed 0.80 | 255 (3.2%) | 36 | 69.2% | 38.17% | 8.31% | 69.02% | - |
| fixed 0.85 | 390 (4.9%) | 62 | 52.3% | 26.24% | 2.07% | 51.21% | - |
| fixed 0.90 | 676 (8.5%) | 139 | 34.7% | 11.04% | 0.00% | 22.44% | - |
| fixed 0.95 | 1276 (16.0%) | 394 | 16.4% | 0.24% | 0.00% | 0.48% | - |
| verified, max error 1% | 1255 (15.7%) | 254 | 3.1% | 0.00% | 0.00% | 0.00% | 0.9 / none |
| verified, max error 2% | 1131 (14.1%) | 231 | 5.2% | 0.00% | 0.00% | 0.00% | 0.9 / none |
| verified, max error 5% | 928 (11.6%) | 161 | 10.5% | 0.19% | 0.37% | 0.00% | 0.88 / 0.98 |

**Findings.**
- Every fixed threshold below 0.95 is unusable on this mix: 0.90 (the README's
  old example) answers **22% of unit conversions wrongly**, while the same
  threshold makes no FAQ errors. The safe cut-off is a property of the
  traffic, not of the embedder.
- With a 2% budget the verifier makes **zero wrong hits** and, once it has
  learned, needs **41% fewer backend calls than fixed 0.95** in the second half
  of the trace (231 vs 394). It finds the FAQ cut-off (0.90) by itself and keeps
  units closed, because their near-misses are as similar as their rewordings.
- A 5% budget opens units only at 0.98 and spends 0.19% wrong hits for a
  further 30% fewer calls: the knob trades errors for cost directly.
- The cost is a cold start: every bin needs a few labels before it serves, so
  the first half of the trace looks like a strict threshold. Pooling labels
  from higher bins cut that from ~26 labels per bin to 5.

## Surviving a restart

The verifier's cold start is paid again on every deploy unless its labels
survive. With `--cache-snapshot`, the gateway now also writes
`<snapshot>.semantic`: the semantic entries (vectors are recomputed on load,
so a new embedder applies to old entries) and the verifier's labels per
(category, similarity bin). `--semantic-restore-weight W` counts restored
labels W times (below 1 after a model upgrade; 0 relearns every bin).

`python benchmarks/semantic_verify.py --restart` (~30 s) restarts the gateway
at request 4,000 of 8,000 with the exact-match cache kept warm:

| semantic cache after restart | 2nd-half backend calls | 2nd-half semantic hits | wrong hits (whole run) | thresholds at end (faq / units) |
|---|---|---|---|---|
| no restart | 231 | 293 | 0 | 0.9 / none |
| cold (lost) | 498 | 0 | 0 | none / none |
| entries, labels relearned (weight 0) | 366 | 137 | 0 | 0.9 / none |
| entries + verifier labels | 230 | 295 | 0 | 0.9 / none |

- Losing the semantic cache on a deploy **doubles backend calls** for the rest
  of the trace (498 vs 231): with only 4,000 requests left, no bin collects
  enough labels to serve again.
- Restoring entries alone recovers half of that; the labels recover the rest,
  so a restart is indistinguishable from no restart (230 vs 231 calls).
- No configuration produces a wrong hit: restored labels are the same evidence
  the live verifier would have had.

**Caveats.** The n-gram embedder and Jaccard judge are crude; with a real
embedding model the bins shift but the mechanism is unchanged, and prose
answers need an embedding or LLM judge. Labels come only from candidates the
verifier sends upstream, so the audit rate bounds how fast a drifting bin is
noticed.

Based on vCache ([arXiv:2502.03771](https://arxiv.org/abs/2502.03771)), which
learns per-embedding thresholds online with a user-set error bound.

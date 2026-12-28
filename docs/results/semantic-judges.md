# Verifier judges: labelling semantic candidates when the backend samples

> **Removed from the gateway on Dec 28, 2026.** On questions real customers asked and
> answers from a real model it served nothing at a budget of 2% or 5%, even with an 8B
> model as judge: [the semantic cache on real questions](semantic-real.md). This page
> stays as a record of a simulated result that did not hold. Its code and flags are in
> commit [`23aaf29`](https://github.com/PranavTheSanapala/softmaxx/tree/23aaf29).

The verified semantic cache ([verified-semantic-cache.md](verified-semantic-cache.md))
learns its thresholds from labels: when it is not yet sure about a
near-duplicate it lets the backend answer, then a **judge** compares that
fresh answer with the cached one. Agreement means the candidate would have
been a correct hit.

The first judge compared word sets (Jaccard >= 0.8). That works when the
backend answers deterministically. Real LLM traffic is usually sampled at
temperature > 0, so the same question gets a differently worded answer each
time, and a word-set judge calls those rewordings *wrong*. The verifier then
never trusts a bin, and the semantic cache stops answering anything.

## Judges (`--semantic-judge`)

| judge | how it decides |
|---|---|
| `jaccard` | word-set overlap >= 0.8 (optional number check) |
| `embedding` | character n-gram cosine >= 0.8, numbers must agree |
| `idf` | TF-IDF cosine >= 0.6 with document frequencies learned online from answers, numbers must agree |
| `anchored` (default) | uses the two **prompts**: the words that tell them apart (their symmetric difference, minus stopwords) are anchors; both answers must mention each anchor the same way, and their numbers must agree |

Why anchored works: "reset my password" vs "change my password" has anchors
{reset, change}, and a cached answer saying "reset" disagrees with a fresh one
saying "change". A rewording ("how can I reset my password please") has no
anchor that an answer mentions, so any rewording of the answer agrees.
Numbers use a subset rule: "5 km is 3.11 miles" agrees with "That's 3.11
miles" but not with "That's 9.32 miles". Without prompts, the anchored judge
falls back to Jaccard.

## Result

`python benchmarks/semantic_verify.py --judges` (about 50 s): the support-bot
workload from the verified-cache benchmark, 8,000 requests, max error 2%.
"Sampled wordings" draws every backend answer from 4-5 wordings per intent.
Label accuracy is scored against the true intents; a false "agree" label is
the dangerous kind (it can open a bin that serves wrong answers).

| backend answers | judge | backend calls | 2nd-half calls | semantic hits | wrong hits | label accuracy | false 'agree' labels | learned threshold (faq / units) |
|---|---|---|---|---|---|---|---|---|
| deterministic | jaccard | 1131 | 231 | 5.2% | 0 | 98.7% | 14 of 1110 | 0.9 / none |
| deterministic | embedding | 1131 | 231 | 5.2% | 0 | 98.0% | 22 of 1110 | 0.9 / none |
| deterministic | idf | 1131 | 231 | 5.2% | 0 | 98.0% | 22 of 1110 | 0.9 / none |
| deterministic | anchored | 1131 | 231 | 5.2% | 0 | 99.9% | 1 of 1110 | 0.9 / none |
| sampled wordings | jaccard | 1490 | 481 | 0.0% | 0 | 54.3% | 3 of 1469 | none / none |
| sampled wordings | embedding | 1490 | 481 | 0.0% | 0 | 54.3% | 3 of 1469 | none / none |
| sampled wordings | idf | 1490 | 481 | 0.0% | 0 | 61.4% | 3 of 1469 | none / none |
| sampled wordings | anchored | 1218 | 254 | 3.7% | 0 | 99.7% | 1 of 1197 | 0.9 / none |

- **Sampled answers break lexical judges.** Jaccard, n-gram embedding and
  TF-IDF label 54-61% of candidates correctly; almost every reworded but
  correct answer is labelled wrong, no bin opens, and the semantic cache
  serves nothing (0.0%).
- **Anchored keeps 99.7% label accuracy** under sampling, opens faq at 0.90
  as with deterministic answers, and cuts 2nd-half backend calls 481 -> 254
  (1.9x) and total calls 18%, with 0 wrong hits.
- **It is also the most accurate with deterministic answers**: 1 false agree
  in 1,110 labels vs 14-22. Template answers that differ in one word ("Done
  in 2 steps" vs "Done in 3 steps") fool overlap judges; numbers and anchors
  do not.
- Units stay closed for every judge, as before: near-duplicate conversions
  mostly have different answers, so the verifier correctly refuses them.

Limits: anchors are lexical. A backend that answers with synonyms of the
prompt's words ("press reset" answered as "restore your password") makes the
anchored judge call a correct answer wrong, which costs hits, not
correctness. A real embedding model or an LLM judge can be plugged in as any
callable `(cached, fresh[, prompts]) -> bool`.

Reproduce: `python benchmarks/semantic_verify.py --judges`

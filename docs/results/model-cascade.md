# Model cascade routing

**This is a simulation in which the small model knows exactly when it is wrong. Real
models do not: [measured with two of them](cascade-real.md), the saving mostly disappears.**

4000 requests, mix {'faq': 0.4, 'chat': 0.3, 'code': 0.2, 'math': 0.1}, small-model quality per category {'faq': 0.95, 'chat': 0.75, 'code': 0.3, 'math': 0.05}. Cost is relative to sending everything to the large model; quality is the share of answers that are good (large-model answers count as good).

## cost ratio 0.1, verifier noise 0%

| policy | cost | quality | p50 latency s | p99 latency s | small tried | escalated |
|---|---|---|---|---|---|---|
| large | 100.0% | 100.0% | 1.210 | 2.107 | 0.0% | 0.0% |
| small | 10.0% | 68.1% | 0.263 | 0.460 | 100.0% | 0.0% |
| cascade | 42.2% | 100.0% | 0.357 | 2.520 | 100.0% | 31.9% |
| posterior | 41.9% | 100.0% | 0.357 | 2.507 | 92.8% | 25.2% |

Posterior acceptance learned: chat 0.77, code 0.30, faq 0.96, math 0.06.

## cost ratio 0.3, verifier noise 0%

| policy | cost | quality | p50 latency s | p99 latency s | small tried | escalated |
|---|---|---|---|---|---|---|
| large | 100.0% | 100.0% | 1.210 | 2.107 | 0.0% | 0.0% |
| small | 30.0% | 68.1% | 0.263 | 0.460 | 100.0% | 0.0% |
| cascade | 62.2% | 100.0% | 0.357 | 2.520 | 100.0% | 31.9% |
| posterior | 60.3% | 100.0% | 0.371 | 2.380 | 76.3% | 13.4% |

Posterior acceptance learned: chat 0.77, code 0.26, faq 0.96, math 0.07.

## cost ratio 0.5, verifier noise 0%

| policy | cost | quality | p50 latency s | p99 latency s | small tried | escalated |
|---|---|---|---|---|---|---|
| large | 100.0% | 100.0% | 1.210 | 2.107 | 0.0% | 0.0% |
| small | 50.0% | 68.1% | 0.263 | 0.460 | 100.0% | 0.0% |
| cascade | 82.2% | 100.0% | 0.357 | 2.520 | 100.0% | 31.9% |
| posterior | 74.1% | 100.0% | 0.375 | 2.279 | 70.5% | 9.1% |

Posterior acceptance learned: chat 0.77, code 0.27, faq 0.96, math 0.17.

## cost ratio 0.3, verifier noise 10%

| policy | cost | quality | p50 latency s | p99 latency s | small tried | escalated |
|---|---|---|---|---|---|---|
| large | 100.0% | 100.0% | 1.210 | 2.107 | 0.0% | 0.0% |
| small | 30.0% | 68.1% | 0.263 | 0.460 | 100.0% | 0.0% |
| cascade | 66.1% | 96.9% | 0.373 | 2.522 | 100.0% | 35.8% |
| posterior | 64.8% | 98.6% | 0.393 | 2.443 | 75.3% | 17.3% |

Posterior acceptance learned: chat 0.73, code 0.28, faq 0.87, math 0.10.

## Findings

- Any cascade beats one model: with a 10x cheaper small model, both cascades
  answer at 42% of the large-model cost with no quality loss (the small model
  alone is 10% cost but only 68% good answers), and median latency drops 3.4x
  because most traffic never touches the large model.
- The always-try cascade pays for it at the tail: every escalated request
  waits for the small model first, so p99 is 20% worse than large-only.
- The posterior cascade learns per category whether the small attempt pays
  (try iff sampled acceptance > cost ratio). At a 10x price gap almost every
  category clears the bar, so it matches the plain cascade. As the gap
  narrows it stops wasting attempts on math and code: at a 2x gap it tries
  the small model on 70% of requests instead of 100%, escalates 9% instead
  of 32%, costs 74% instead of 82% and trims p99 by 10%.
- With a noisy confidence check (10% of verdicts flipped) both cascades let
  some bad answers through; the posterior one lets fewer through (98.6% vs.
  96.9% good) because it sends hopeless categories straight to the large
  model, where the verifier cannot be fooled.
- Caveat: the mock's confidence signal is the answer's true quality, so this
  measures routing cost, not how good mean-logprob is as a verifier on a real
  model; FrugalGPT and RouteLLM train scorers for that.

Reproduce: `python benchmarks/cascade_sweep.py` (about 2 s). Gateway usage:
`softmaxx-gateway --upstream http://big:8000/v1 --cascade-small http://small:8001/v1 --cascade-cost-ratio 0.1`,
then send `"model": "auto"` with an `X-Softmaxx-Category` header. Free text is only tried on the
small model with `--cascade-min-logprob`; read [what that does on real models](cascade-real.md) first.

# Orphaned streams: finish, cancel, or ask the posterior

When a streaming client disconnects (stop button, closed tab, client
timeout) in the middle of a cacheable miss, the gateway's shared upstream call
has no listener left. `--orphan-policy` decides its fate:

| policy | behaviour |
|---|---|
| `finish` (default) | the call runs to the end and its answer is cached for the next asker |
| `cancel` | the upstream call is cancelled at once, so the backend stops decoding for nobody |
| `posterior` | run on only if the response cache's reuse posterior for the request is at least `--orphan-min-reuse` (default 0.5) and the client did not send `no-store`; otherwise cancel |

A call is an orphan only when *every* listener has gone: a coalesced
subscriber or a non-streaming client waiting on the same miss keeps it alive.
A cancelled call is never cached, and the client that started it is billed
(tenant budget and spend ledger) for the prompt plus the tokens generated
before the cancel. `/metrics` exports
`posteriorcache_orphaned_streams_total{action="cancelled"|"finished"}`.

## Benchmark

`python benchmarks/orphan_streams.py` (about 30 s) streams 400 requests
through the gateway one user at a time: 60% are popular questions drawn
Zipf-style from a 40-question pool and 40% are one-off questions; 30% of
clients leave after the first chunk. The mock backend decodes one chunk per
millisecond, and the reuse horizon is 1 s because the run compresses roughly
25 minutes of traffic into a few seconds. "Tagged" runs send
`X-PosteriorCache-Category: faq` on pool questions and `chat` on one-offs, as
an app that labels its traffic would.

| orphan policy | upstream chunks | vs finish | orphans cancelled | orphans finished | hit rate (stayed) |
|---|---:|---:|---:|---:|---:|
| finish | 1,044 | +0% | 0 | 43 | 53.4% |
| cancel | 861 | -18% | 45 | 0 | 51.6% |
| posterior >= 0.6 | 1,045 | +0% | 1 | 42 | 53.0% |
| posterior >= 0.8 | 976 | -7% | 16 | 27 | 52.7% |
| posterior >= 0.6 (tagged) | 861 | -18% | 38 | 5 | 53.0% |
| posterior >= 0.8 (tagged) | 856 | -18% | 40 | 3 | 52.7% |

## Findings

- **Cancelling orphans cuts upstream decode work by 18%** here, at a cost of
  1.8 points of hit rate for the clients that stayed: abandoned popular
  questions no longer fill the cache for the next asker.
- **The posterior needs categories to tell orphans apart.** In one untagged
  category an unseen key's reuse probability is the category mean, which the
  popular questions hold above 0.6, so the policy behaves like `finish`. A
  higher bar (0.8) saves only 7%.
- **With tagged traffic the posterior gets both:** the same 18% saving as
  `cancel` while keeping 53.0% hits (vs 53.4% for `finish`), because it lets
  the few abandoned FAQ answers finish and cancels the one-off chats, which
  would never have been reused.
- Hit-rate differences are a few requests out of ~280 that stayed; the
  compute saving is the robust part. With real decode times (tens of ms per
  token rather than 1 ms per chunk) the saved GPU time per cancelled orphan is
  proportionally larger.

# Usage accounting: what each reply really cost

A cached answer used to replay the `usage` block of the call that first
produced it. Clients that bill or budget from `usage` (most SDK wrappers,
LangChain callbacks, per-team chargeback scripts) therefore charged full price
for answers no GPU computed, and the savings the gateway reports in `/metrics`
never showed up in anyone's ledger.

The gateway now rewrites `usage` on every reply it serves (`honest_usage=True`,
the default):

| Outcome | `prompt_tokens_details.cached_tokens` | `softmaxx.billed_tokens` | `softmaxx.saved_tokens` |
|---|---|---|---|
| `hit`, `semantic`, `coalesced` | = `prompt_tokens` | 0 | `total_tokens` |
| `miss`, `bypass` | backend's own value (if any) | `total_tokens` | 0 |

```json
"usage": {
  "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42,
  "prompt_tokens_details": {"cached_tokens": 30},
  "softmaxx": {"source": "hit", "billed_tokens": 0, "saved_tokens": 42,
                     "billed_dollars": 0.0, "saved_dollars": 0.000084}
}
```

- `cached_tokens` is the field OpenAI itself uses for prompt-cache reads, so
  existing cost dashboards discount it without changes. On `/v1/messages` it
  becomes Anthropic's `cache_read_input_tokens` (with `input_tokens` = 0).
- Token counts are left alone, so length-based client logic is unaffected.
- Dollar fields appear when the gateway runs with `--price-per-mtok`.
- JSON replies also carry `X-Softmaxx-Billed-Tokens` and
  `X-Softmaxx-Saved-Tokens` headers, readable without parsing the body.
- Streamed replies get the same rewrite on their final usage chunk. As with
  OpenAI, that chunk is only sent to clients that set
  `stream_options: {"include_usage": true}`: it has no `choices`, and code that
  reads `choices[0]` of every chunk would crash on it. `/v1/messages` and
  `/v1/responses` streams always end with usage.
- The cache stores the backend's original response, so a hit never inherits a
  previous request's accounting.

Server-side, the same split already feeds per-tenant budgets: tenants are only
charged tokens the backend processed (see
[gateway-tenants](results/gateway-tenants.md)).

Opt out with `--raw-usage` (or `create_app(..., honest_usage=False)`) to
replay the original usage verbatim. Code: `src/softmaxx/gateway/usage.py`.

## Spend ledger and daily dollar caps

Per-reply accounting tells a client what one answer cost; a platform team also
needs "what did each team spend today, on which model, and how much did the
cache save them". `--usage-ledger` keeps that ledger
(`src/softmaxx/gateway/ledger.py`):

```bash
softmaxx-gateway --upstream http://localhost:8000/v1 \
  --api-keys sk-a=search,sk-b=support,sk-ops=ops \
  --model-prices gpt-4o=2.5/10,gpt-4o-mini=0.15/0.6 \
  --tenant-daily-dollars 50 --ledger-admins ops \
  --usage-ledger /data/ledger.json
```

- Every answer (chat, stream, embeddings, batch lines) is booked per tenant,
  model and hour. Backend answers are **billed** at the model's input/output
  rate; prices match by longest model-name prefix, so `gpt-4o` also covers
  `gpt-4o-2024-08-06`. Other models use `--price-per-mtok`.
- Cache, semantic and coalesced answers bill nothing and are booked as
  **saved** dollars.
- `GET /v1/usage` returns the caller's own spend with
  `?group_by=model|tenant|bucket` (comma list) and `?start=`/`?end=` (unix
  seconds), plus `budget` (window, spent, cap, remaining). A tenant key asking
  for another tenant gets 403; keys of `--ledger-admins` tenants can read
  everyone.
- With `--tenant-daily-dollars` (or a `[gateway.tenant_caps]` table for
  per-tenant caps), a tenant at its cap gets `429` with code `spend_cap` and a
  `Retry-After` pointing at UTC midnight, but only for requests that need the
  backend. Cache answers stay free and keep flowing.
- With a path, the ledger is loaded at startup and saved on shutdown, so a
  deploy doesn't reset anyone's budget. While the gateway runs, changed rows
  are appended to `<path>.journal` every `--ledger-interval` seconds (default
  5, `0` turns it off), so a crash loses at most that much spend
  ([results](results/ledger-journal.md)). Run one gateway process per path.
- Spend is kept per hour for `--ledger-hourly-days` (default 31, `0` for
  ever) and per UTC day before that, so the ledger stays quick to load after
  months of traffic ([results](results/ledger-history.md)). Totals don't
  change; with `group_by=bucket`, `bucket_end` shows which rows are days.
- `/stats` has a `ledger` section; `/metrics` adds
  `softmaxx_tenant_dollars_total{tenant,kind="billed|saved"}` and
  `softmaxx_spend_cap_refused_total`, and
  `softmaxx_ledger_journal_flushes_total` / `_failures_total` for the
  journal and `softmaxx_ledger_rows` for its size.

Because cache answers are free against the cap, a team whose traffic repeats
gets far more out of the same budget. `python benchmarks/spend_cap.py` (~2 s)
sends 300 requests from one tenant with a $0.02/day cap at gpt-4o prices:

| repeat rate | answered | refused (429 spend_cap) | billed $ | saved $ |
|---:|---:|---:|---:|---:|
| 0% | 8 | 292 | 0.0209 | 0.0000 |
| 40% | 135 | 165 | 0.0213 | 0.3397 |
| 70% | 215 | 85 | 0.0211 | 0.5537 |
| 90% | 277 | 23 | 0.0217 | 0.7364 |

Every row bills about the cap (the request that crosses it is charged after
the fact, so spend can overshoot by one request). At 70% repeats the same
$0.02 answers 27x more requests than with no repeats.

### Streams without a usage block

The gateway asks the model server for usage on every stream, whatever the
client asked for, so `include_usage: false` does not make a stream free. If the
server does not report it, the call is billed an estimate: the prompt, plus the
reasoning, text and tool-call arguments it generated (per-token logprobs when
present, else ~4 chars/token).

### Streams the client abandons

A streamed reply normally carries its `usage` in the last chunk, so a client
that disconnects halfway (a closed tab, a cancelled agent step) used to leave
no trace in the ledger or the tenant token budget, even though the backend did
the work. That was a free way around a spend cap. The gateway now settles
these streams:

| stream | upstream after the disconnect | booked |
|---|---|---|
| uncacheable (`temperature > 0`, `n > 1`) | stops with the client | prompt tokens + completion tokens relayed so far (per-token logprobs when present, else ~4 chars/token); the usage block is marked `"estimated": true` |
| cacheable miss | keeps running, is cached, and other clients can join it | the full upstream `usage`, once the shared call finishes |
| cacheable miss, cancelled by `--orphan-policy cancel`/`posterior` once every client left ([results](results/orphan-streams.md)) | stopped, not cached | prompt tokens + completion tokens generated before the cancel, marked `"estimated": true` |
| hit / semantic / coalesced | none | nothing (these are free anyway) |

A stream that ends because the *upstream* failed is not billed to the tenant.
`/stats` reports `aborted_streams_billed` and `aborted_billed_tokens`, and
`/metrics` adds `softmaxx_aborted_stream_billed_tokens_total`.

## Quoting a request before sending it

Anthropic clients get a cache preview from `count_tokens`; OpenAI clients get
one, with dollars, from `POST /v1/chat/completions/quote`. It takes the same
body as `/v1/chat/completions` and the same headers (API key, `Cache-Control`,
category), and it is read-only: nothing is booked, admitted, counted against a
rate limit or treated as reuse evidence by the cache.

```bash
curl -s localhost:8000/v1/chat/completions/quote -H "Authorization: Bearer sk-a" \
  -d '{"model": "gpt-4o", "max_tokens": 256, "temperature": 0,
       "messages": [{"role": "user", "content": "Summarise our refund policy"}]}'
```

```json
{"object": "chat.completion.quote", "model": "gpt-4o", "cache": "miss",
 "prompt_tokens": 12, "prompt_tokens_exact": true, "max_completion_tokens": 256, "n": 1,
 "cost": {"billed_dollars": {"min": 0.00003, "max": 0.00259},
          "saved_dollars": {"min": 0.0, "max": 0.0},
          "refused": false, "may_exceed_cap": false,
          "budget": {"spent_dollars": 1.2, "cap_dollars": 50, "remaining_dollars": 48.8, "...": "..."},
          "...": "..."}}
```

- `prompt_tokens_exact` is true when the model server counted them
  ([how](anthropic-api.md#counting-tokens-with-a-cost-preview)), false for an estimate.
- `cache` is `hit` (exact cache, with `Age`), `coalesced` (an identical call is
  in flight and the request would join it), `miss` or `bypass` (uncacheable,
  e.g. `temperature > 0`, or `Cache-Control: no-cache`). It is also sent as
  `X-Softmaxx-Preview`. Semantic matches are not previewed: deciding one
  feeds the verifier, so a quote can only under-promise.
- `max_completion_tokens` is per answer, as in the request. With `n` > 1 the
  dollar range covers all `n` answers.
- `cost` needs `--usage-ledger`. Input is priced exactly, output at the
  `max_completion_tokens`/`max_tokens` bound (`max` is `null` without one).
  Free answers bill `0` and show the list price as `saved_dollars`.
- `refused` is what the next call would get: `true` once the tenant's spend
  has reached its cap and the request needs the backend. Caps are soft, so
  `may_exceed_cap` warns when the call could finish past the cap.

A budget-aware client can quote first and send only `hit`/`coalesced`
requests once `remaining_dollars` runs low, or route expensive misses to a
cheaper model. `/stats` reports `quote_previews` and `/metrics` adds
`softmaxx_quotes_total{preview}`.

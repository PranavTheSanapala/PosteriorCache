# Usage accounting: what each reply really cost

A cached answer used to replay the `usage` block of the call that first
produced it. Clients that bill or budget from `usage` (most SDK wrappers,
LangChain callbacks, per-team chargeback scripts) therefore charged full price
for answers no GPU computed, and the savings the gateway reports in `/metrics`
never showed up in anyone's ledger.

The gateway now rewrites `usage` on every reply it serves (`honest_usage=True`,
the default):

| Outcome | `prompt_tokens_details.cached_tokens` | `posteriorcache.billed_tokens` | `posteriorcache.saved_tokens` |
|---|---|---|---|
| `hit`, `semantic`, `coalesced` | = `prompt_tokens` | 0 | `total_tokens` |
| `miss`, `bypass` | backend's own value (if any) | `total_tokens` | 0 |

```json
"usage": {
  "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42,
  "prompt_tokens_details": {"cached_tokens": 30},
  "posteriorcache": {"source": "hit", "billed_tokens": 0, "saved_tokens": 42,
                     "billed_dollars": 0.0, "saved_dollars": 0.000084}
}
```

- `cached_tokens` is the field OpenAI itself uses for prompt-cache reads, so
  existing cost dashboards discount it without changes. On `/v1/messages` it
  becomes Anthropic's `cache_read_input_tokens` (with `input_tokens` = 0).
- Token counts are left alone, so length-based client logic is unaffected.
- Dollar fields appear when the gateway runs with `--price-per-mtok`.
- JSON replies also carry `X-PosteriorCache-Billed-Tokens` and
  `X-PosteriorCache-Saved-Tokens` headers, readable without parsing the body.
- Streamed replies (`stream: true`) get the same
  rewrite on their final usage chunk.
- The cache stores the backend's original response, so a hit never inherits a
  previous request's accounting.

Server-side, the same split already feeds per-tenant budgets: tenants are only
charged tokens the backend processed (see
[gateway-tenants](results/gateway-tenants.md)).

Opt out with `--raw-usage` (or `create_app(..., honest_usage=False)`) to
replay the original usage verbatim. Code: `src/posteriorcache/gateway/usage.py`.

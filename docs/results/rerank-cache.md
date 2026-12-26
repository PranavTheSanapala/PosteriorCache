# Per-document rerank cache (`/v1/rerank`)

**Question.** Retrieval services send each query with 20 to 100 candidate
documents to a reranker before they prompt the chat model. Does caching the
scores help, and what should the cache key on?

**Setup.** `python benchmarks/rerank_cache.py` (~15 s). 6,000 requests, each a
query with 50 chunks of ~200 tokens out of 4,000. Twelve times along the way 5%
of the chunks are edited, so a query that comes back brings mostly, but rarely
exactly, the same candidates. Every upstream call is priced by the cost model as
one batched prefill: the GPU seconds are modelled, not measured on hardware.

| queries | cache | upstream calls | documents scored | GPU s | vs no cache |
|---|---|---:|---:|---:|---:|
| popular | none | 6,000 | 300,000 | 6218 | 100% |
| popular | whole request | 2,188 | 109,400 | 2272 | 37% |
| popular | per document | 2,188 | 49,752 | 1040 | 17% |
| mostly new | none | 6,000 | 300,000 | 6235 | 100% |
| mostly new | whole request | 5,431 | 271,550 | 5646 | 91% |
| mostly new | per document | 5,431 | 257,040 | 5347 | 86% |

"Popular" queries follow Zipf(1.1) over 1,500 distinct ones; with "mostly new",
four of five are never seen again.

**Findings.**
- With popular queries, a score per document needs 6x less compute than no cache
  and 2.2x less than a cache of whole requests: after an edit, only the edited
  chunks are scored again.
- It does not save calls over the whole-request cache, only the work in them.
- A score belongs to one query, so new queries gain nothing. With four of five
  new, the cache saves 14%. Reworded queries count as new.

**How it works** (`src/posteriorcache/gateway/rerank.py`). Each score is keyed on
the model, the query, the document and every option that may change it. Documents
nobody has scored for this query go upstream in one call, without `top_n`, since
the cache needs every score. The gateway sorts and cuts the ranking itself, so
any `top_n` shares the scores. A document that another request is having scored
for the same query is waited for, not sent again.

**Listwise rerankers need another setting.** Most rerankers score each document
on its own. Some, such as
[jina-reranker-v3](https://arxiv.org/abs/2509.25085), read all candidates
together, so a score depends on the rest of the list. Mixing scores from
different lists would then change the ranking. Start the gateway with
`--rerank-cache lists` for those: it reuses the scores only for the same query
with the same documents in the same order.

**Using it.**
```bash
posteriorcache-gateway --upstream http://vllm:8000/v1 --rerank-cache-size 500000
curl -s localhost:8080/v1/rerank -H 'content-type: application/json' -d '{
  "model": "BAAI/bge-reranker-v2-m3", "query": "capital of france",
  "documents": ["Berlin has many lakes.", "Paris is the capital of France."], "top_n": 1}'
```
- Served at `/rerank`, `/v1/rerank` and `/v2/rerank`, in the format vLLM, Jina
  and Cohere share. The gateway calls `<upstream>/rerank`.
- Results carry their `document` unless `return_documents` is false. On
  `/v2/rerank`, as at Cohere, they do so only if it is true.
- `X-PosteriorCache` says `hit`, `partial`, `miss`, `coalesced` or `bypass`, and
  `X-PosteriorCache-Inputs-Cached: 48/50` how many documents were not scored
  again. `Cache-Control: no-store` skips the cache.
- Priorities, deadlines, tenant limits and the spend ledger apply as for
  embeddings: a tenant pays only for documents that went upstream. The usage in
  the reply counts every document. Cohere's `meta` (its search units) is not
  passed on.
- `--cache-snapshot` saves the scores too, in `<snapshot>.rerank`.
- `/stats` has a `rerank` block, `/metrics` has `posteriorcache_rerank_*`.
- A reply that lacks a score for some document is refused with a 502 and not
  cached.

Checked with Cohere's Python SDK (7.4.0, both clients) against the gateway's mock
backend, not with a real reranker.

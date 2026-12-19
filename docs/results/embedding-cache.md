# Per-input embedding cache (`/v1/embeddings`)

**Question.** RAG services re-embed the same text constantly: a re-index after a
few documents change sends the whole corpus again, and popular queries repeat.
Does a cache help, and what should it key on?

**Setup.** `python benchmarks/embedding_cache.py` (~1 s). A 4,000-chunk corpus
(~200 tokens per chunk) is embedded in batches of 64, then re-indexed 6 more
times; before each pass 5% of chunks are edited and the batches reshuffled.
Mixed in: 6,000 single-input queries, Zipf(1.1) over 1,500 distinct queries.
Every upstream call is priced by the cost model as one batched prefill.

| gateway | upstream calls | upstream inputs | upstream tokens | GPU s | vs no cache |
|---|---:|---:|---:|---:|---:|
| no cache | 6,440 | 33,999 | 5,726,140 | 604.8 | 100.0% |
| whole-request | 1,295 | 28,854 | 5,690,074 | 575.5 | 99.4% |
| per-input | 1,284 | 6,054 | 1,061,732 | 112.6 | 18.5% |

**Findings.**
- Keying on the whole request (how the chat response cache works) saves almost
  nothing: repeated queries are cheap, and one edited chunk or a new batch
  order makes the whole 64-input batch a miss.
- Keying on each input sends only the new chunks upstream: **5.4x less backend
  compute** (81.5% fewer tokens). The remaining 18.5% is the first index pass
  plus the 5% of edited chunks per pass.
- Upstream calls stay batched: the misses of one request go up in one call, so
  the call count matches the whole-request cache.

**How it works** (`src/posteriorcache/gateway/embeddings.py`). Each input is
keyed on `(model, dimensions, input)` (plus the tenant under
`--cache-scope tenant`). A request is split into hits, inputs another request is
already embedding (awaited, not re-sent) and misses; duplicates within a request
are sent once. Replies are reassembled in order with OpenAI's response shape.
Vectors are cached as floats and base64 replies encoded at the gateway
(little-endian float32), so float and base64 clients share entries. Usage still
reports every input's tokens; tenants are charged only the upstream tokens.

**Using it.**
```bash
posteriorcache-gateway --upstream http://vllm:8000/v1 --embedding-cache-size 200000
curl localhost:8080/v1/embeddings -d '{"model": "bge-m3", "input": ["a", "b"]}' -i
# X-PosteriorCache: partial   X-PosteriorCache-Inputs-Cached: 1/2
```
`Cache-Control: no-cache` or `no-store` bypasses the cache. `/stats` has an
`embeddings` section; `/metrics` exports `posteriorcache_embedding_inputs_total`
by outcome, upstream calls and cache entries.

**Limits.** Entries never expire (embeddings of a fixed model are a pure
function of the input); bump the model id when the model changes. The cache is
in memory and not part of `--cache-snapshot` yet.

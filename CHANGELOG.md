# Changelog

Versions follow [semantic versioning](https://semver.org). From 1.0 on, the
stable surface is the gateway's HTTP API, its command-line flags and TOML keys,
and the `/metrics` names. The simulator's Python API may still change between
minor versions.

## Unreleased

- New: `--shared-cache redis://host:6379/0` lets several gateways share their cached answers.
  Before, each paid for the same question again. Without Redis, or while it is down, every
  gateway uses its own memory as before ([guide](docs/gateway.md#several-gateways),
  [measurements](docs/results/shared-cache.md)).
- Changed: with `--max-concurrency`, batch requests with long prompts run one at a time while
  people chat, because chat waits while the model server reads them. `--batch-chat-tokens` sets
  how many prompt tokens may run together (default 2048)
  ([measurements](docs/results/batch-overload-real.md#long-documents)).
- Changed: with `--max-concurrency`, batch requests take at most a quarter of the slots while
  people chat or have in the last 30 seconds. Before they took every free one, which on a real
  model made chat wait 7 times as long for its first token. Batches run about half as fast
  meanwhile, and at full speed when nobody chats. `--batch-beside-chat` sets the number
  ([measurements](docs/results/batch-overload-real.md)).
- Changed: with `--max-concurrency` 8 or more, batch requests may hold one slot once the oldest
  has waited 30 seconds, even while chat waits. Before, a gateway that stayed overloaded never
  finished a batch. `--batch-min-slots` sets how many, 0 brings the old behaviour back
  ([measurements](docs/results/batch-overload.md)).
- Fixed: on a busy gateway a cancelled batch could hang in `cancelling`, and one past its 24
  hours did not end `expired`. Lines in flight now get a minute to end.
- Fixed: with `--semantic-embeddings` the gateway's memory rose by about 4 MB an hour for as
  long as we watched. Nothing leaked: cached vectors kept holes in the heap open. They are kept
  together now ([measurements](docs/results/soak.md#holes-not-a-leak-jan-1-2027)).
- New: limits on what one tenant may use of the Batch APIs: 10 GB of files (`--batch-storage-mb`)
  and 100 batches that have not ended (`--batch-max-open`). There were none before; 0 lifts them.
- Fixed: with the model cascade on, `/stats`, `/metrics` and the dashboard left out the model
  servers, so nobody was told when one was down.
- Security: without `--api-keys`, a client's own API key was its tenant name and could be read
  on `/stats`, `/metrics` and in the spend ledger. The name is now `key-` and a short hash.
  Limits and caps configured by key still apply. After the upgrade such a client starts with an
  empty cache of its own and a fresh daily cap. An old ledger file still contains the keys.
- Changed: the semantic cache by meaning kept each question's vector twice. One that is alone in
  its context, such as a turn of a conversation, is now kept once: 28 MB instead of 48 for 5,000
  of them with 1,024 numbers each.
- Fixed: when a client left a stream that cannot be cached, a cascade's calls stayed open and
  the model servers went on generating for nobody. The same for hedged calls.
- Fixed: one failed call to the embedding server switched the semantic cache off for five
  seconds, on a busy gateway most of the time. It now takes three in a row.
- Fixed: a quote in a tenant's or category's name made `/metrics` unreadable for Prometheus.
- Changed: without `--api-keys`, the 10,000 tenants seen last are kept apart on `/stats` and
  `/metrics`, and older ones are added up as `(others)`. The number had no limit before.
  Categories have one too.
- Fixed: when a client left a stream, its place under `--max-concurrency` could stay taken
  until Python's garbage collector came by. A quiet gateway with few places could stop
  answering until then. The place is now free as soon as the client is gone.
- Fixed: a model server that answered 200 with an empty stream, broken JSON or a web page
  gave clients an empty answer or a bare 500, and one that stopped halfway looked finished.
  These are now errors (502, `upstream_bad_reply`), tried on another server first if there
  is one, and never cached.
- Fixed: the gateway remembered every different cacheable question it was ever asked, about
  215 bytes each, for as long as it ran. It now remembers ten for each entry of `--max-entries`.
- Fixed: every client that left before the first word put a page of traceback in the log.
- Fixed: idle connections were closed after 5 seconds, the moment the OpenAI SDK may reuse
  them, which could lose a request. They now stay open for 75.
- Changed: passing on a streamed token takes about 40 microseconds of CPU instead of 75.
- New: [a guide](docs/clients.md) for LangChain, LlamaIndex and the Vercel AI SDK, with one
  complete program for each. CI runs them as printed against a real model.
- Fixed: agents built on the Vercel AI SDK's OpenAI provider failed with a 400 after their
  first tool call. It sends earlier items of a conversation as `item_reference`, which
  `/v1/responses` now looks up among the stored responses.
- New: a gateway that cannot write to the folder of its `--cache-snapshot` says so when it
  starts. It used to say it at the first save, which can be the shutdown that loses the cache.
- Changed: the container image runs as user 10001 instead of root, and its working
  directory is `/data`, the only place it can write. A volume that an older image wrote to
  belongs to root: run `chown -R 10001:10001` on it once, or the gateway cannot save there.
- Fixed: on Linux, the docker compose example could not reach a model server on the same
  machine at `host.docker.internal`, the address the quickstart gives.
- Changed: `softmaxx-gateway` and its container image no longer start without a model
  server. They used to fall back to the stand-in model, which looks like a working gateway
  but makes its answers up. Say `--upstream mock` (or `SOFTMAXX_UPSTREAM=mock`) to get it.
- Changed: `softmaxx-gateway --help` fits on one screen, with the flags most people need.
  `--help-all` lists every flag.
- Changed: the README is one screen with the real-model numbers first. What it said about
  each flag is now in [docs/gateway.md](docs/gateway.md), and
  [docs/results/README.md](docs/results/README.md) lists every result by what it was
  measured on.
- Fixed: on a fresh install `softmaxx-demo` began with a deprecation warning from a
  library. It now runs a real gateway on a free local port instead of a test client.
- New: `softmaxx-estimate requests.jsonl` replays your own request log through the
  gateway's cache code and reports the calls, tokens and dollars it would have saved. It
  runs offline and reads plain request bodies, OpenAI batch files, LiteLLM payloads and
  Helicone exports. See [docs/estimate.md](docs/estimate.md).
- Changed: a model cascade tries its small model only on requests whose answers can be
  checked, those with a JSON schema or tools. Free text goes to the large model unless
  `--cascade-min-logprob` is set, which no longer has a default (it was -1.0, and with
  real models it let every answer through). To get the old behaviour back, set it to -1.
  `--cascade-stream-commit` now needs it too. New in `/stats` and `/metrics`: `unchecked`,
  how many requests skipped the small model for this reason. See
  [docs/results/cascade-real.md](docs/results/cascade-real.md).
- Removed: the semantic cache's learned threshold (`--semantic-max-error`,
  `--semantic-min-sim`, `--semantic-audit`, `--semantic-judge`,
  `--semantic-judge-min-sim`, `--semantic-restore-weight` and their metrics). On real
  answers it never served any, and an 8B model as judge did not change that. Use
  `--semantic-embeddings` with a fixed `--semantic-threshold`; old snapshots still load. See
  [docs/results/semantic-real.md](docs/results/semantic-real.md#a-larger-model-as-the-judge).
- New: `--reasoning-control llamacpp`. The `vllm` setting turns reasoning off on llama.cpp
  too, but llama.cpp ignored its thinking budget and reasoned on.
- Fixed: in front of llama.cpp, `count_tokens` and quotes were estimates. The gateway now
  asks llama.cpp's own counting endpoints and the numbers are exact.
- New: a model cascade shows how sure its small model usually is (`small_logprob` in
  `/stats`), and logs a warning if `--cascade-min-logprob` stopped none of the first 200
  small replies. With two real models the default never did. See
  [docs/results/cascade-real.md](docs/results/cascade-real.md).
- New: behind several servers, `/stats` and `/metrics` show how many prompt tokens each
  server says it had cached, next to what the router expected. vLLM reports them when
  started with `--enable-prompt-tokens-details`.
- Fixed: the replica router's `cost` counted a streamed answer at its `max_tokens`
  instead of the tokens it had.
- Changed: `examples/gateway.toml` no longer turns the semantic cache on. Measured on
  real customer questions, some of its answers belong to another question. See
  [docs/results/semantic-real.md](docs/results/semantic-real.md).
- Faster: looking up a reworded question among 5,000 stored ones takes about 4 ms of
  CPU instead of 18. Every other request on the gateway waits while it runs.
- Changed: with `--api-keys`, `/stats` and `/metrics` are no longer open to anyone.
  They name tenants and count their traffic. Give Prometheus a `--metrics-token`, or
  use the key of a `--ledger-admins` tenant.
- Changed: requests over 100 MB are refused with a 413 (`--max-body-mb`, 0 for no
  limit). They were read into memory whatever their size.
- Fixed: with `--reasoning-control vllm`, `thinking: disabled` did not stop older vLLM
  releases from reasoning, and a short `max_tokens` came back as an empty message.
  Found by running the gateway in front of vLLM 0.19.1.
- New: `count_tokens` and quotes give the model server's own count when it has
  vLLM's `/tokenize` endpoint, and say whether a number is exact or an estimate.
- Changed: the project is now called Softmaxx; it was PosteriorCache. Nothing
  answers to the old name: the Python package is `softmaxx`, the commands are
  `softmaxx-*`, request and reply headers are `X-Softmaxx-*`, metrics are
  `softmaxx_*`, the usage block in replies is `softmaxx`, and the Docker variable is
  `SOFTMAXX_UPSTREAM`.
- Changed: uploaded batch files and batch results are deleted after 30 days
  (`--batch-file-days`, 0 keeps them), and message batch results 29 days after the
  batch was made. They used to stay until a client deleted them. After an upgrade,
  files that are already there get a full 30 days. See
  [docs/results/batch-api.md](docs/results/batch-api.md#how-long-files-are-kept).
- New: `expires_after` on `/v1/files`, `output_expires_after` on `/v1/batches`, and
  `GET /v1/files` to list files.
- Fixed: with `--batch-state-dir`, the contents of all batch files were also held in
  memory, and the API key a batch was created with stayed on disk after it ended.
- New: Anthropic Message Batches (`/v1/messages/batches`), on the same store,
  priority class and restart journal as the Batch API. See
  [docs/anthropic-api.md](docs/anthropic-api.md#message-batches).
- New: the Batch API takes `/v1/responses` lines. Their answers are only kept for
  `previous_response_id` when the line sets `store: true`.
- Fixed: Batch API. `GET /v1/batches` ignored `after`, so an SDK paging through
  more than one page never stopped; lines ran as the anonymous tenant when the
  tenant is named by `X-Softmaxx-Tenant`; a prompt with an unescaped U+2028
  failed the whole file; a line with `stream: true` counted as completed with no
  usable answer (now a 400 for that line); a batch still running after 24 hours
  never expired.
- New: `/v1/score` (also `/score`), vLLM's API for scoring pairs of texts, from the
  same cache as `/v1/rerank`. See
  [docs/results/rerank-cache.md](docs/results/rerank-cache.md#scores-without-a-ranking-v1score).
- New: the Batch API takes lines for `/v1/embeddings`, `/v1/rerank` and `/v1/score`.
- New: `/v1/rerank` (also `/rerank` and Cohere's `/v2/rerank`), with a cache of
  scores per query and document: only documents not yet scored for a query go
  upstream. `--rerank-cache lists` is for rerankers that read all candidates
  together. See [docs/results/rerank-cache.md](docs/results/rerank-cache.md).
- Fixed: videos counted as no tokens in quotes, routing and estimated bills. They
  now count by their length and frame size. See [docs/video.md](docs/video.md).
- Fixed: with `--route cache_aware`, a turn that only names its media (vLLM's
  `uuid`) could go to a replica that never got them, which refuses it.
- New: `/v1/responses` takes `input_audio` parts. See [docs/audio.md](docs/audio.md).
- Fixed: a cached spoken answer could be served after the model server had
  forgotten its id, so the client's next turn was refused. Spoken answers now
  leave the cache halfway to their `expires_at`.
- Fixed: recordings counted as no tokens in quotes, routing and estimated bills,
  and neither did the sound and transcript of a spoken answer whose stream
  reported no usage or was abandoned. They now count by the second.
- Fixed: a streamed spoken answer was cut short in the cache if the model server
  encoded each piece of sound on its own.
- Fixed: the model cascade rejected every spoken answer of the small model, and
  the semantic cache's judge took all spoken answers for the same one.
- New: `--read-pdfs` sends a PDF's text to the model server instead of the file,
  on every chat API, for servers that cannot read PDFs. Each PDF is read once, in
  a process with a time and memory limit. Needs the new `pdf` extra. See
  [docs/anthropic-api.md](docs/anthropic-api.md#pdfs-for-servers-that-cannot-read-them).
- New: documents. `/v1/messages` takes `document` and `search_result` blocks and
  `/v1/responses` takes `input_file` with `file_data`, also from tools; all were
  refused with a 400. Text goes into the prompt, PDFs are sent on for the model
  server to read. See [docs/anthropic-api.md](docs/anthropic-api.md#documents).
- Fixed: the semantic cache could answer a question about a long document with
  the answer to another question about it, as the shared text made the two look
  alike. Documents in `<document>` tags must now match exactly, and only the
  question is compared.
- Fixed: PDFs counted as no tokens in `count_tokens`, quotes, cache-aware routing
  and the bill for an abandoned stream. They now count by their pages.
- Fixed: tools that return images (screenshots, charts) were refused with a 400
  on `/v1/messages` and `/v1/responses`. The images now reach the model in the
  user message after the tool results.
- New: the semantic cache also answers reworded questions about the same image,
  and questions sent as text parts instead of a string. It used to skip both.
- Fixed: images counted as no tokens at all in `count_tokens`, in quotes and in
  the bill for a stream the client abandons. They are now estimated from their
  size. A finished reply is still billed by the model server's own count.
- Fixed: `--route cache_aware` did not see images, so conversations about
  different images looked alike and one about a large image looked short. It now
  sends follow-up questions to the replica that has already read the image.
- New: `softmaxx-compare` measures a running model server with and without
  the gateway and writes a report. See
  [docs/gpu-benchmark.md](docs/gpu-benchmark.md).
- New: `POST /v1/completions` (raw prompts, token ids, `suffix`, `echo`,
  `logprobs`), for model servers that serve it, also as a batch endpoint. Each
  prompt of a list is cached on its own. See
  [docs/completions-api.md](docs/completions-api.md).
- Fixed: `softmaxx-loadgen` ignored a reasoning model's thinking when
  timing the first token, counted streams that broke midway as successes, ran at
  most 100 requests at once, and failed when `--base-url` ended in `/v1`. It also
  prints the first failure, and takes `--temperature` and `--ignore-eos`.
- Fixed: requests that joined an identical in-flight call waited forever if the
  first caller was cancelled (a timeout wrapped around the app, for example).
  The call now runs on, its joined requests get the answer, and for chat the
  first caller is still billed.
- Fixed: an embeddings reply with malformed `usage` left joined requests hanging.
- Fixed: an interactive request that joined a queued batch call waited at batch
  priority, and any joined request was refused when the first caller's deadline
  passed. Each request now keeps its own priority and deadline, for chat and
  embeddings. If the first caller is refused, the next one is billed.
- Fixed: identical streamed requests each went upstream while the first was
  still waiting for a slot. They now share that call.
- Fixed: a streamed request the model server refused (prompt too long, rate
  limit) got a 200 with an empty body. It now gets the server's status, message
  and `Retry-After`. A stream that breaks midway ends with an error event.
  See [docs/errors.md](docs/errors.md).
- Fixed: error replies named the model server's internal address and hid its
  message. A 401 or 403 meant for the gateway's own key is now a 502, and a
  model server that does not answer in time is a 504 (was 502).
- Fixed: malformed JSON, unreadable `messages` and a bad deadline header were
  500s. They are now 400s.
- Fixed: at most 100 calls could be in flight to a model server, whatever
  `--max-concurrency` said.
- Fixed: a reasoning model's `reasoning_content` (or `reasoning`) was lost when
  a streamed answer was cached, and when a cached answer was streamed. So were
  `system_fingerprint`, `stop_reason`, citations, Gemini's thought signatures on
  tool calls, and the older `function_call`. Cached replies now keep them all.
  Snapshots saved by an earlier version still hold the shortened answers until
  they expire.
- Fixed: `/v1/messages` and `/v1/responses` dropped the model's reasoning. It is
  now a `thinking` block or a `reasoning` item, streamed too, and goes back to
  the model server between tool calls, where DeepSeek refuses requests without
  it. On `/v1/messages`, `thinking: {"type": "disabled"}` leaves it out; clients
  that read `content[0].text` from a reasoning model need that or a check of the
  block's type.
- Changed: the final usage chunk of a chat stream is only sent when the client
  sets `stream_options.include_usage`, as OpenAI does. It has no `choices`, which
  crashed clients that read `choices[0]` of every chunk.
- Fixed: a stream with `include_usage: false`, or from a server that reports no
  usage, was free in the ledger and token budgets. An abandoned stream was billed
  nothing for reasoning or tool-call arguments.
- New flag: `--upstream-timeout` (default 120 s, as before). Connecting now
  gives up after 10 s.
- New flag: `--reasoning-control openai|vllm|deepseek` passes `thinking` and
  `output_config.effort` from `/v1/messages` on to the model server in its own
  words. The default, `off`, keeps them out of the request, as before.
- Changed: `/v1/messages` answers 400 to an unknown `thinking.type` or effort and
  to a `budget_tokens` under 1024. They used to be ignored.
- Fixed: `/v1/messages` ignored `output_config.format` and `strict` on tools, so
  clients that asked for JSON got free text. Both now reach the model server.
  An unusable format is a 400.
- Fixed: on `/v1/messages`, a chat server's `refusal` arrived as an empty answer
  with `end_turn`. It is now a text block with `stop_reason: "refusal"`.
- Fixed: the model cascade kept a small model's confident reply even when it was
  not the JSON the request asked for. It now checks the reply against the schema
  and escalates if it does not match. Streamed JSON is held back until checked;
  `--cascade-trust-formats` turns the check off.
- Fixed: the cascade escalated every tool call by the small model. Calls that
  match the offered tools are now kept.
- Changed: the cascade learns requests with a JSON format or tools apart from the
  rest, as `<category>:json` and `<category>:tools` in `/stats` and `/metrics`.
- Fixed: when the cascade's small model was down or refused a request, the client
  got the error. The large model now answers. After `--fail-threshold` failures
  in a row the small model is left alone for `--eject-seconds`. A stream that
  breaks after its first tokens were sent still ends with an error.
- Fixed: `GET /v1/models` failed when one of the cascade's servers was down.
- The cascade starts the large model when the small one has been silent for
  `--cascade-patience` times (default 2) its usual wait, and keeps the first good
  answer. A silent server no longer holds requests until the timeout. This can
  mean a few extra large calls; `--cascade-patience 0` turns it off. Waits during
  an outage do not change what counts as usual.
- The small model may take at most `--cascade-max-slowdown` times (default 3) as long
  as the large one usually takes in the category. One that keeps needing longer is
  paused, so more requests go to the large model; 0 turns the limit off.
- Where the small model answers everything, up to `--cascade-time-large` (default 0.02)
  of its requests are also sent to the large model, only to learn the time that limit
  is based on; 0 turns it off. After 20 calls per category it only keeps that time
  fresh, on at most a tenth of that share, so the limit follows a large model that
  gets faster. `--cascade-refresh-large` sets how long a time counts (default 3600
  seconds; 0 = for good).
- The cascade keeps what it learned (acceptance per category, usual waits)
  across restarts, in `<--cache-snapshot path>.cascade`. It starts afresh for
  another small model. New flag: `--cascade-restore-weight`, to discount old
  evidence after an upgrade under the same name.
- Fixed: cascade streams that the client left early were missing from the small
  model's token count.
- Fixed: with `n` > 1, the cascade judged a small model's reply by its first
  answer, and sent only that one to streaming clients. Every answer now has to
  pass and all of them arrive. Good JSON is no longer escalated for having
  several answers in one stream.
- Fixed: `/v1/chat/completions/quote` priced one answer whatever `n` was. It
  covers all of them and reports `n`.
- Fixed: `"n": null` and `"n": 1` share the cache entry of a request without `n`;
  the first was not cached at all.
- New flag: `--cascade-small-timeout`, how long a request waits for the small
  model (default: `--upstream-timeout`).
- New metrics: `softmaxx_batch_promoted_total`,
  `softmaxx_cascade_format_rejected_total`,
  `softmaxx_cascade_small_errors_total`,
  `softmaxx_cascade_large_early_total`,
  `softmaxx_cascade_large_timed_total`,
  `softmaxx_cascade_small_late_total`,
  `softmaxx_cascade_small_too_slow_total`,
  `softmaxx_cascade_small_paused_total`,
  `softmaxx_cascade_small_healthy` and
  `softmaxx_snapshot_restored_cascade`.
- CI runs `ruff check` with a pinned version; `pip install -e ".[dev]"` installs it.

## 1.0.0rc1 (2026-12-22)

First release candidate. The feature set for 1.0 is complete; what remains is
testing and documentation.

### Gateway

- **APIs**: OpenAI chat completions, Responses, embeddings, files, batches and
  models; Anthropic Messages and `count_tokens`. All chat APIs share one cache.
- **Caching**: exact response cache with Bayesian (Beta-Bernoulli) admission,
  semantic cache with an optional error budget (`--semantic-max-error`),
  per-input embedding cache, coalescing of identical in-flight requests, and
  per-request `Cache-Control`.
- **Streaming**: cached replies replay as server-sent events, and one upstream
  stream can feed many waiting clients.
- **Scheduling**: earliest-deadline-first queue with load shedding, and a batch
  priority class that uses idle capacity.
- **Several backends**: cache-aware or cost-aware routing, failover, hedged
  requests, and a small-to-large model cascade.
- **Tenants**: API keys, rate limits, token budgets, daily dollar caps, cache
  isolation, a spend ledger and cost quotes.
- **Operations**: Prometheus metrics, graceful drain, and caches, conversations,
  batches and spend that survive a restart.

### Simulator

- Batching, chunked prefill, paged KV memory, prefill/decode disaggregation,
  speculative decoding and autoscaling, on an analytical cost model that
  `softmaxx-calibrate` can fit to a real GPU.
- Prefix caches (radix, block-hash, two-tier, tenant-fair) with LRU, LFU and
  posterior policies, and replay of the Alibaba Qwen Bailian trace.

### Packaging

- Every command has `--version`, and a running gateway reports its version in
  `/stats` and as `softmaxx_build_info` in `/metrics`.
- `softmaxx-gateway`, `-demo` and `-loadgen` name the install command when
  the `gateway` extra is missing, instead of failing with a traceback.
- CI installs the built wheel in clean environments and runs every command.

### Known limits

- Not published on PyPI; install from the repository.
- Performance figures come from the simulator or the mock backend, not from a
  production GPU deployment.
- Cache state is held by one gateway process and is not shared between gateways.

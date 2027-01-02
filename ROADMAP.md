# Roadmap

Four-week plan (Dec 14, 2026 to Jan 11, 2027) from research simulator to a usable
product: an OpenAI-compatible inference gateway that cuts latency and cost with
posterior-driven caching and smart batching. Each item lands as a few small,
tested commits. Check items off as they land.

| Week | Dates | Focus |
| --- | --- | --- |
| 1 | Dec 14 to Dec 20 | Simulator foundations (done) and posterior caching research |
| 2 | Dec 21 to Dec 27 | KV memory, scheduling, latency SLOs |
| 3 | Dec 28 to Jan 3 | The product: inference gateway service |
| 4 | Jan 4 to Jan 11 | Real-world grounding, benchmarks, docs, v1.0 release |

## Now: from feature-complete to a product (from Dec 27, 2026)

The gateway has more features than evidence. An audit on Dec 27 ran it in front of
a real model for the first time and found bugs within a minute that 1,400 tests
against stand-in servers had missed. So the order is: prove it, make it easy to
judge and adopt, then harden it. New features wait unless one of these needs them.
Take the first open item. Split it if it is larger than one session.

**Prove it on real models**
- [x] Run in front of real vLLM: disabled reasoning gave empty answers, and token counts were off by up to 4x. Both fixed
- [x] Real-model tests in CI (`tests/real_server`, vLLM and Qwen3-0.6B on a CPU)
- [x] First published numbers from a real model ([results](docs/results/real-model.md))
- [x] Semantic cache on real answers: 3,080 questions customers really asked, answered by Qwen3-1.7B ([results](docs/results/semantic-real.md)). At 0.85 it saves 4.5% of calls and 4.5% of what it serves is wrong; the learned threshold serves nothing
- [x] Semantic cache by meaning (`--semantic-embeddings`): at the same error rate as the text comparison it saves 36% of calls instead of 4.5% ([results](docs/results/semantic-real.md))
- [x] Cache-aware routing over two real vLLM replicas, by the `cached_tokens` the servers report ([results](docs/results/routing-real.md)): 44% to 70% of prompt tokens reused, 47% more requests per second; nothing gained when every server can cache every prompt
- [x] Model cascade with two real models, on 600 questions with checkable answers ([results](docs/results/cascade-real.md)): the default bar never triggered, and a tuned one hardly beats random routing, because the small model does not know when it is wrong. `/stats` and a warning now show an idle bar
- [x] The same real-model suite against a second server, llama.cpp ([what it found](docs/results/real-model.md#a-second-server-llamacpp)): token counts were guesses and thinking budgets were ignored. Both fixed, and it runs in CI
- [ ] `softmaxx-compare` on a real GPU (needs a GPU; see [the guide](docs/gpu-benchmark.md))

- [x] The learned semantic threshold works with labels that are right and with none of our judges. Tried models up to 14B as judge ([results](docs/results/semantic-real.md#a-larger-model-as-the-judge)): from 4B up they judge no better, and the threshold still served nothing at a 2% or 5% budget. Taken out, with its six flags
- [x] A cascade signal that is worth its price on real models: asked the small model twice and compared ([results](docs/results/cascade-real.md#asking-the-small-model-twice)). 4 points better than random routing if it is 10x cheaper, worse from about 5x, and only for answers that can be compared. So the cascade now tries the small model only on what a schema can check; free text needs `--cascade-min-logprob`

**Let someone judge it in five minutes**
- [x] `softmaxx-estimate requests.jsonl`: replays a team's own request log offline and reports what the gateway would have saved, with the assumptions listed ([guide](docs/estimate.md)). On the same traffic it matched a running gateway's saved tokens exactly
- [ ] Run `softmaxx-estimate` on a real team's log. So far it has only seen made-up traffic; whether real logs set temperature 0 often enough decides how useful the exact cache is
- [x] A live dashboard at `/dashboard` ([guide](docs/dashboard.md)): hit rate, dollars saved, latency by outcome, queue, model servers, tenants. A static page reading `/stats`, whose access rule it follows
- [x] README cut to one screen before the first link: what it is, the real-model numbers, install, one command. The rest moved to [the gateway guide](docs/gateway.md) and [the simulator's results](docs/simulator.md)
- [x] Mark every number in the README as measured on a real model, on a production trace, with a stand-in model, or simulated. [Every result](docs/results/README.md) is listed by kind, and a test fails if one is missing

**Let someone adopt it**
- [x] README links that work on PyPI too: the packaged copy links to GitHub at the tag of its version, and CI checks that PyPI can show it
- [x] A first start that explains itself: `--help` on one screen instead of 357 lines (`--help-all` for the rest), and no silent fallback to made-up answers when `--upstream` is missing
- [x] Defaults and `--profile` presets that a measurement supports ([results](docs/results/profiles-real.md)): `--profile batch` runs jobs 1.9x as fast on a real vLLM, and the default timeout went from 120 to 600 s after the old one lost 56 of 128 long answers. No `chat` or `rag` preset: the candidates would change nothing for streamed chat
- [x] Release workflow that builds the wheel and a container image on a tag, tries both, and stops if the tag is not `v` plus the package version ([how to release](docs/releasing.md)). The image is now tested in CI too, and no longer runs as root
- [ ] Publish from that workflow: PyPI, a container registry and the GitHub release (needs the owner's go-ahead)
- [ ] v1.0.0: tag and GitHub release, once the first section is done
- [x] [Guides](docs/clients.md) for the LangChain, LlamaIndex and Vercel AI SDK clients, whose programs CI runs as printed against a real model. Trying them found that Vercel AI SDK agents failed after their first tool call (fixed), and that none of the three sends temperature 0 by itself, so none is cached until told to

**Harden it**
- [x] `/stats` and `/metrics` closed on a gateway with API keys; request size limit
- [x] Split `gateway/app.py`: 2,200 lines, most in one function, became `core.py`, `chat.py` and one module per API in `routes/` ([how to read it](docs/layout.md#reading-the-gateway)). Same API schema and same CPU per request and per token as before
- [x] Soak test: an hour of mixed traffic against misbehaving servers ([results](docs/results/soak.md)): 270,293 requests, none stuck, mixed up or left over. The first 90 seconds found that clients who left could keep their place in the queue and that broken replies passed for empty answers. A minute of it runs in CI
- [x] Gateway cost per streamed token: 75 to about 40 microseconds of CPU without the `BaseHTTPMiddleware` layer, some 25,000 tokens a second per process
- [x] Soak the parts that were switched off: tenants, cascade, semantic cache, PDF reading ([results](docs/results/soak.md#the-parts-a-plain-gateway-leaves-off-dec-31-2026)). Found calls that ran on after their client had left, a semantic cache that one failure switched off, a metrics page a tenant's name could break, and names that piled up. All fixed. Memory still rises: finished batches, new tenant names and tables with a limit explain part of it
- [x] Break down the 28 MB an hour that memory rises with `soak.py --all-parts` ([results](docs/results/soak.md#what-still-grows)): nearly half is the table of which questions come back, full after 20,000; new tenant names are a sixth to a third
- [x] Semantic cache by meaning: a question alone in its context keeps its vector once, not twice (28 MB instead of 48 for 5,000 with 1,024 numbers)
- [x] Without `--api-keys` a tenant was named by its bearer key, so that key showed up on `/stats`, `/metrics` and in the ledger. It is a short hash of the key now, which nobody else can claim
- [x] Show that memory stops rising once every table is full ([results](docs/results/soak.md#once-every-table-is-full)): a plain gateway levels off (0.1 MB in the last 24 minutes of an hour). With every part on it still rose by 5.8 MB an hour, and slower over time
- [x] Switch on one part at a time (`soak.py --parts`) to find those 5.8 MB an hour ([results](docs/results/soak.md#one-part-at-a-time-jan-1-2027)): only the semantic cache keeps rising. Its answers are kept as JSON now, which made the gateway 6 MB smaller but did not stop the rise
- [x] Explain the 4 MB an hour that were left with the semantic cache on ([results](docs/results/soak.md#holes-not-a-leak-jan-1-2027)): no leak, but holes in the heap that each cached vector kept open. Kept in a few blocks they no longer do: 0.0 MB an hour instead of 11.8 at 100 requests a second. `soak.py --heap` tells holes from leaks
- [x] Batches while the gateway is overloaded ([results](docs/results/batch-overload.md)): they starved for as long as the overload lasted, and could not even be cancelled. Now one slot is theirs once the oldest has waited 30 s (`--batch-min-slots`): 440 lines in 15 minutes instead of 16, for 4.7 points less chat served. Simulated, and checked on a running gateway with a stand-in model
- [x] The same in front of a real model ([results](docs/results/batch-overload-real.md)). The bigger problem was at half load: a batch took every free slot, and with long prompts 42% of chat was refused. Batches now keep to a quarter of the slots while people chat (`--batch-beside-chat`), and 9% is. Under overload a batch's one slot of 8 costs chat about 14 points, not 4.7
- [x] Count batch work beside chat in prompt tokens too, not only in slots (`--batch-chat-tokens`, [results](docs/results/batch-overload-real.md#long-documents)). With documents of 1,500 words, 16% of chat is refused instead of 30%. It does not close the gap: one document still holds up everybody, and only the model server can read it in smaller steps (9% with llama.cpp's `-b 128`)
- [x] `/stats`, `/metrics` and the dashboard show the model servers with the cascade on too. They were left out, so a dead one went unnoticed
- [x] Per-tenant limits on batch files and open batches (`--batch-storage-mb`, `--batch-max-open`, [docs](docs/results/batch-api.md#how-much-one-tenant-can-use))
- [x] Shared cache for several gateway processes (`--shared-cache`, [results](docs/results/shared-cache.md)), so scaling out does not split the hit rate: four gateways answer 80% without the model instead of 67%, and go on alone when Redis is down
- [ ] Rate limits, spend caps and stored conversations across gateways. Each gateway counts for itself, so four of them let a tenant spend four times its cap, and `previous_response_id` only works on the gateway that stored it

## Phase 1: Simulator foundations
- [x] Project scaffold: packaging, CI, roadmap
- [x] Synthetic workload generator (Poisson arrivals, shared system prompts)
- [x] GPU cost model (prefill / decode step time, $ per GPU-hour)
- [x] Metrics: TTFT, TPOT, end-to-end latency percentiles, throughput, $ per 1M tokens
- [x] Discrete-event serving simulator
- [x] Static batching vs. continuous (iteration-level) batching
- [x] LRU prefix cache that skips prefill for shared prompt prefixes
- [x] Benchmark CLI that prints a comparison table

## Phase 2 (week 1): Caching research
See [docs/research-notes.md](docs/research-notes.md) for the ideas behind these.
- [x] Token-level workloads: real token sequences and multi-turn sessions (append-only history)
- [x] Radix-tree prefix cache with longest-prefix (partial) hits
- [x] Leaf-first LRU eviction that protects referenced and shared root nodes
- [x] Block-hash-chained cache (vLLM APC style) as a comparison index
- [x] Partial-leaf eviction in RadixCache (evict a leaf's tail, not the whole branch)
- [x] Bayesian cache admission: Beta-Bernoulli posterior on prefix reuse probability
- [x] Workload-aware eviction: per-category reuse posteriors (API vs. chat, single vs. multi-turn) ([results](docs/results/posterior-eviction.md))
- [x] Depth-aware eviction: weight victims by recompute cost, evict contiguous chunks (no measurable gain at 7B scale; see research notes)
- [x] Compare LRU vs. LFU vs. posterior policies across workload skews ([results](docs/results/policy-sweep.md))
- [x] Repeat the policy sweep on multi-turn sessions (token-level LFU and posterior keys) ([results](docs/results/session-policy-sweep.md))

## Phase 3 (week 2): Scheduling, memory and latency SLOs
- [x] Longest-prefix-match scheduling with an aging bound against starvation
- [x] Paged KV block manager with memory capacity limits and preemption
- [x] Multi-tenant fairness (PrefixShield-style responsibility) to protect warm tenants
- [x] Two-tier memory (HBM + DRAM offload) with write-through and PCIe load cost
- [x] Chunked prefill to protect decode latency
- [x] Short-prompt-first chunk ordering to recover TTFT under chunked prefill
- [x] Shortest-job-first and SLO-aware schedulers ([results](docs/results/sjf-slo-scheduling.md))
- [x] Prefill/decode disaggregation model ([results](docs/results/pd-disaggregation.md))
- [x] Speculative decoding cost model (draft acceptance rate vs. speedup) ([results](docs/results/speculative-decoding.md))
- [x] Adaptive draft length: per-category Beta posterior over acceptance picks k each iteration ([results](docs/results/adaptive-speculation.md))
- [x] Per-request draft lengths within a batch (long drafts for code, none for creative) ([results](docs/results/per-request-speculation.md))
- [x] Fairness cap on per-request drafts (`max_slowdown` / `--spec-max-slowdown`: bound any category's TPOT slowdown vs batch-wide k) ([results](docs/results/per-request-speculation.md))
- [x] Autoscaling simulation: replicas vs. cost under a p99 latency SLO ([results](docs/results/autoscaling.md))

## Phase 4 (week 3): Inference gateway product
- [x] Async OpenAI-compatible `/v1/chat/completions` gateway (FastAPI) in front of any backend
- [x] Mock backend with the cost model's latency, for tests and demos
- [x] Exact prefix / response cache in the gateway with the posterior admission policy
- [x] Semantic cache: embedding similarity lookup for near-duplicate prompts
- [x] Prompt-layout linter: flag cache-busting prompts (dynamic content before static)
- [x] Request coalescing and micro-batching of concurrent identical requests
- [x] Prometheus-style metrics endpoint (outcomes, backend time, tokens saved)
- [x] Gateway latency histograms and $ saved estimate in /metrics
- [x] CLI entry point and Dockerfile
- [x] Config file for gateway settings
- [x] Deadline-aware upstream scheduler with load shedding (EDF queue, 429 + Retry-After) ([results](docs/results/gateway-scheduling.md))
- [x] Batch priority class (`X-Softmaxx-Priority: batch`, `--batch-reserve`): offline work fills idle capacity without hurting chat SLOs ([results](docs/results/batch-priority.md))
- [x] OpenAI-compatible Files + Batch API (`/v1/files`, `/v1/batches`) on the batch class, and `GET /v1/models` ([results](docs/results/batch-api.md))
- [x] Durable batches: journal finished lines and resume unfinished batches after a restart (`--batch-state-dir`) ([results](docs/results/batch-restart.md))
- [x] Streaming (SSE) passthrough with cache replay, reassembly and TTFT metrics ([results](docs/results/gateway-streaming.md))
- [x] Coalesce concurrent identical streamed misses (fan one upstream stream out to all waiters) ([results](docs/results/gateway-fanout.md))
- [x] Cache-aware routing across several upstream replicas (prefix affinity with load-balance fallback) ([results](docs/results/gateway-routing.md))
- [x] Replica health checks and failover (passive ejection, half-open probe, retry on another replica) ([results](docs/results/gateway-failover.md))
- [x] Multi-tenant API keys, per-tenant rate limits and backend-token budgets (cache hits free) ([results](docs/results/gateway-tenants.md))
- [x] Per-tenant cache isolation (`--cache-scope tenant`) and fair-share eviction by owner ([results](docs/results/gateway-cache-share.md))
- [x] Warm restarts: cache snapshot at shutdown / periodically, restored with learned priors at startup ([results](docs/results/gateway-restart.md))
- [x] Per-request cache control (`Cache-Control` no-cache / no-store / max-age, `X-Softmaxx-TTL`, `Age` header) ([results](docs/results/cache-freshness.md))
- [x] Model cascade routing: small model first, posterior per category decides when to skip straight to the large model ([results](docs/results/model-cascade.md))
- [x] Early-commit streaming for the cascade: relay the small stream once its first N tokens look confident, cut it off otherwise ([results](docs/results/cascade-streaming.md))
- [x] Hedged requests: copy a slow call to a second replica after a per-token latency quantile, first answer wins, with a hedge budget ([results](docs/results/gateway-hedging.md))
- [x] Cost-aware SLO routing over a mixed fleet: cheapest replica whose learned latency bound meets the deadline (`--route cost_slo`) ([results](docs/results/cost-routing.md))
- [x] Charge the batch slowdown a new call imposes on in-flight calls (`--delay-price`, `--protect-inflight`; negative result) ([results](docs/results/cost-routing.md#charging-the-batch-externality-negative-result))
- [x] Fix the tight-deadline gap: fit latency on the mean concurrency each call ran under, not the send-time count (`--latency-feature`, `--explore-s` probes) ([results](docs/results/cost-routing.md#why-the-tight-deadline-used-to-fail-a-biased-fit-not-the-margin))
- [x] `/v1/embeddings` with a per-input cache: only new chunks of a batch go upstream, concurrent inputs coalesce ([results](docs/results/embedding-cache.md))
- [x] Embedding cache in warm-restart snapshots (18.5x less compute on the first re-index after a deploy) and `/v1/embeddings` through the model cascade ([results](docs/results/embedding-cache.md#surviving-a-restart))
- [x] Verified semantic cache: learn per-category similarity thresholds from an error budget (`--semantic-max-error`; removed on Dec 28) ([results](docs/results/verified-semantic-cache.md))
- [x] Sampling-robust verifier labels: prompt-anchored judge with number checks (`--semantic-judge`; removed on Dec 28), so the verified cache still learns when the backend rewords answers ([results](docs/results/semantic-judges.md))
- [x] Semantic cache and verifier labels in warm-restart snapshots (labels removed on Dec 28): 2x fewer backend calls after a deploy than a cold semantic cache ([results](docs/results/verified-semantic-cache.md#surviving-a-restart))
- [x] Anthropic Messages API (`/v1/messages`) translated onto the chat path: one cache for OpenAI and Anthropic SDK clients, streaming events, tool use ([docs](docs/anthropic-api.md))
- [x] Anthropic `count_tokens` with a read-only cache-hit preview (`X-Softmaxx-Preview`), so clients see which requests would be free before sending ([docs](docs/anthropic-api.md#counting-tokens-with-a-cost-preview))
- [x] OpenAI Responses API (`/v1/responses`): streaming events, function tools and tenant-private stored conversations (`previous_response_id`) on any chat upstream ([docs](docs/responses-api.md))
- [x] Cache correctness: streamed tool calls survive caching and replay; the key covers every option that can change an answer
- [x] Keep stored responses across restarts (snapshot alongside the response cache, each message written once, deletions survive a crash) ([docs](docs/responses-api.md#across-restarts))
- [x] Save snapshots on a worker thread: p99 token delay during a save of full caches falls from over 500 ms to about 3 ms ([results](docs/results/snapshot-pause.md))
- [x] Journal the spend ledger while the gateway runs (`--ledger-interval`), so a crash cannot reset a tenant's daily cap; cap checks no longer scan the history ([results](docs/results/ledger-journal.md))
- [x] Fold spend older than a month into daily rows (`--ledger-hourly-days`) and serve `/stats` and `/metrics` from running totals: a restart after a year of traffic takes 3.5 s instead of 24 s ([results](docs/results/ledger-history.md))
- [x] Honest usage on cached replies: prompt reported as `cached_tokens`, billed vs saved tokens/dollars per reply (`--raw-usage` to opt out) ([docs](docs/usage-accounting.md))
- [x] Per-tenant spend ledger (`GET /v1/usage`, per-model prices, billed vs saved dollars) and daily dollar caps (`--tenant-daily-dollars`, 429 `spend_cap`, cache hits stay free) ([docs](docs/usage-accounting.md#spend-ledger-and-daily-dollar-caps))
- [x] Bill streams the client abandons mid-response (partial usage for uncacheable streams, full usage when a shared cacheable miss finishes), closing a spend-cap loophole ([docs](docs/usage-accounting.md#streams-the-client-abandons))
- [x] Orphaned streamed misses: `--orphan-policy finish|cancel|posterior` stops decoding for clients that all left (-18% upstream work), and the posterior keeps the abandoned answers likely to repeat ([results](docs/results/orphan-streams.md))
- [x] OpenAI-side cost preview: `POST /v1/chat/completions/quote` returns prompt tokens, hit/coalesced/miss and the billed dollar range against the tenant's cap, read-only ([docs](docs/usage-accounting.md#quoting-a-request-before-sending-it))
- [x] Zero-downtime deploys: `/readyz` readiness and graceful drain on SIGTERM (`--drain-delay`, `--drain-timeout`), so a rolling restart drops no requests and always saves the snapshot ([results](docs/results/rolling-restart.md))
- [x] Proved block cache: a model of `BlockHashCache` in AnTT (the proof language of Anthropic's Rattle) with machine-checked capacity, pinning and matching theorems, tied to the Python code by recorded traces ([details](verified/README.md))
- [ ] Prove the Rattle version of the cache itself, which needs the full `rattle` compiler (a 32 GB machine)
- [x] Quickstart: `softmaxx-demo` guided workload and a docker-compose stack with Prometheus ([guide](docs/quickstart.md))

## Phase 5 (week 4): Real-world grounding and release
- [x] Replay the Qwen Bailian production trace (alibaba-edu/qwen-bailian-usagetraces-anon) through the simulator
- [x] Posterior admission on the Bailian trace (per-session keys, per-type categories)
- [x] `vllm bench` calibration script that fits CostModel constants on real hardware
- [x] Optional adapter to benchmark a live OpenAI-compatible endpoint (`softmaxx-loadgen`, docs/live-endpoint.md)
- [x] Plots and a results report in docs/ (docs/report.md, docs/figures/, `benchmarks/make_figures.py`)
- [x] 1.0.0rc1: changelog, `--version` and version metrics, and a CI job that installs the built wheel in clean environments and drives every command ([changelog](CHANGELOG.md))
- [x] Run lint in CI (ruff bug-finding rules) and fix what it finds
- [x] Requests that joined another caller's upstream call no longer hang if that caller is cancelled, for chat and embeddings
- [x] Requests that join a queued call keep their own priority and deadline, and identical streams share a call that is still queued: chat over a batch job goes from 36% to 100% in SLO ([results](docs/results/queued-joins.md))
- [x] Faithful errors: the model server's status and message reach the client, in streams too, without its address; malformed requests are a 400 ([docs](docs/errors.md))
- [x] Lift the HTTP client's hidden limit of 100 calls per model server, and add `--upstream-timeout`
- [x] Lossless streams: reasoning, thought signatures and other server-specific fields survive caching and replay; every streamed token is billed, and the usage chunk goes only to clients that ask ([docs](docs/usage-accounting.md#streams-without-a-usage-block))
- [x] Reasoning on the translated APIs: `thinking` blocks on `/v1/messages` and `reasoning` items on `/v1/responses`, streamed, cached and sent back in tool loops ([Messages](docs/anthropic-api.md#thinking), [Responses](docs/responses-api.md#reasoning))
- [x] Let `/v1/messages` clients control reasoning, not just its display: `--reasoning-control` passes `thinking` and `output_config.effort` on in the words of OpenAI-style, vLLM or DeepSeek servers ([docs](docs/anthropic-api.md#how-much-the-model-reasons))
- [x] Structured outputs on `/v1/messages`: `output_config.format` and strict tools reach the model server, and refusals are reported as refusals ([docs](docs/anthropic-api.md#structured-outputs))
- [x] Model cascade: escalate a small model's answer that breaks the request's JSON schema, however confident its logprobs, accept its tool calls when they match the tools, and learn JSON and tools apart from chat ([results](docs/results/cascade-formats.md))
- [x] Model cascade: answer from the large model when the small one's server is down or refuses the request, and pause a small server that keeps failing ([results](docs/results/cascade-outage.md))
- [x] Model cascade: start the large model when the small one is silent for longer than its usual replies take, instead of waiting for `--cascade-small-timeout`: the slowest request in a silent outage takes 3 s, not 122 s ([results](docs/results/cascade-outage.md#server-silent-120-s-timeout))
- [x] Model cascade: keep what it learned (acceptance per category, usual waits) across restarts, like the caches do (`--cascade-restore-weight`): a server that goes silent during a deploy holds requests for 3 s, not 122 s ([results](docs/results/cascade-restart.md))
- [x] Model cascade: stop patience from growing during an outage, while still noticing a small model that got slower for good: with 50 replies on record the slowest request of a 10-minute outage takes 3 s, not 158 s ([results](docs/results/cascade-outage.md#few-replies-on-record))
- [x] Model cascade: limit how long a small model that got slower for good may keep requests waiting, relative to the large one (`--cascade-max-slowdown`): when it takes 8 s and the large one 2 s, the median falls from 8 s to 2 s ([results](docs/results/cascade-outage.md#slower-for-good-with-a-limit))
- [x] Model cascade: time the large model on a few requests when the small one answers everything (`--cascade-time-large`), so the limit also catches a small model that slows down gradually: it is dropped at 6 s instead of keeping every request at 8 s ([results](docs/results/cascade-outage.md#slower-little-by-little))
- [x] Model cascade: keep the large model's times fresh (`--cascade-refresh-large`), so the limit tightens when it gets faster: a small model that then slows down to 4 s is dropped for the large one's 1 s ([results](docs/results/cascade-outage.md#a-large-model-that-gets-faster))
- [x] Several answers per request (`n` > 1): streams keep them apart, the model cascade judges and relays every one, not just the first, and quotes price them all ([docs](docs/results/cascade-formats.md#what-is-checked))
- [x] `/v1/completions` for code autocomplete, base models and evaluation tools: raw prompts reach the model server untouched, and each prompt of a list is cached on its own ([docs](docs/completions-api.md))
- [x] Benchmark kit for real hardware: `softmaxx-compare` measures a running model server with and without the gateway, keeping the server's own prefix cache from favouring either ([guide](docs/gpu-benchmark.md))
- [x] Images: tools may return them on the translated APIs, token estimates count them, cache-aware routing tells them apart, and the semantic cache reuses answers to reworded questions about the same image ([docs](docs/anthropic-api.md))
- [x] Documents: `document` and `search_result` blocks on `/v1/messages`, `input_file` on `/v1/responses`, PDFs in token estimates, and a semantic cache that never mixes up questions about a long document ([docs](docs/anthropic-api.md#documents))
- [x] Optional PDF text extraction in the gateway (`--read-pdfs`), for model servers that cannot read PDFs: each file is read once, in a process with a time and memory limit ([docs](docs/anthropic-api.md#pdfs-for-servers-that-cannot-read-them))
- [x] Sound: recordings count by the second in quotes and routing, and spoken answers are streamed, billed and cached only while the client can still reply to them ([docs](docs/audio.md))
- [x] Video: clips count by length and frame size in quotes and routing, and turns that only name earlier media go to the replica that has them ([docs](docs/video.md))
- [x] `/v1/rerank` with a score cache per query and document: with popular queries over a changing knowledge base, 6x less modelled compute than no cache and 2.2x less than caching whole requests ([results](docs/results/rerank-cache.md))
- [x] `/v1/score` on the same cache, so a pair scored for one API is free for the other, and Batch API lines for embeddings, reranking and scoring ([docs](docs/results/rerank-cache.md#scores-without-a-ranking-v1score))
- [x] Batch jobs for every chat API: `/v1/responses` lines in the Batch API, and Anthropic Message Batches (`/v1/messages/batches`) on the same store, priority class and restart journal ([docs](docs/anthropic-api.md#message-batches))
- [x] Batch files and results clean up after themselves (`--batch-file-days`, `expires_after`), stay on disk instead of in memory, and can be listed ([docs](docs/results/batch-api.md#how-long-files-are-kept))

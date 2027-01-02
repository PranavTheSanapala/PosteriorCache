# Research notes

Short summaries of ideas that shape the roadmap. Numbers quoted from papers are
claims until we reproduce them in the simulator; each is marked **(to verify)**.

## Prefix caching foundations
- **Causal-mask invariance.** With a lower-triangular attention mask, two requests
  that share an identical token prefix produce identical K/V tensors for that
  prefix at every layer, so the prefix's KV cache can be shared.
- **Radix-tree KV index (SGLang RadixAttention).** Store cached prefixes as a
  compressed radix trie whose edges hold token runs pointing at KV pages. Gives
  partial (longest-prefix) hits, not just whole-prompt hits.
- **Block-hash chaining (vLLM automatic prefix caching).** With fixed-size blocks,
  hash each block as `H_k = hash(H_{k-1}, tokens_k, metadata)` so a prefix is
  found with O(1) lookups per block. Simpler than a trie; hits only at block
  boundaries.
- **Leaf-first LRU eviction.** In a radix tree, evict unreferenced leaves first, so
  shared roots (system prompts, tool schemas) survive memory pressure.

## Scheduling
- **Longest-prefix-match (LPM) scheduling.** FCFS interleaves unrelated prompts
  and thrashes the cache; ordering the queue by longest cached prefix groups
  requests on the same branch. Reported up to 6.4x throughput and 3.7x lower TTFT
  for SGLang **(to verify)**. Risk: starvation of cold prompts, so it needs an
  aging bound.

## Eviction policy
- **Recency beats frequency for KV blocks.** Production KV blocks are reused
  within short sessions (reported median intra-session gap ~8 s, p99 lifetime
  under ~97 s for API traffic **(to verify)**), so LRU is a strong baseline and
  LFU mostly measures session length.
- **Workload-aware eviction.** Fit reuse-probability distributions per request
  category (API vs. chat, single vs. multi-turn) and prioritize blocks by them;
  reported +3.9% hit ratio and up to 41.9% lower queued TTFT **(to verify)**. This
  is the natural home for Softmaxx's per-category Beta posteriors.
- **Depth-aware (compute-aware) eviction.** A miss deep in a long prompt costs
  more to recompute because attention spans all earlier tokens. Weight victims by
  recompute cost, and evict contiguous partial-node chunks to avoid
  fragmentation; reported -19.9% TTFT, +18.8% prefill throughput **(to verify)**.
- **Tier-adaptive granularity.** Block-level eviction on GPU HBM; session-level
  eviction in DRAM/SSD tiers (Mooncake, LMCache) to cut index overhead.

### Our result: depth-aware eviction (Dec 14)
Implemented as Greedy-Dual eviction in `RadixCache(eviction="depth")`, with
per-token recompute cost `1 + 3.7e-5 * position` (7B attention / linear FLOP
ratio). On chat sessions (16K-token cache) it matches LRU within noise (64.5%
vs. 64.5% hits, p99 TTFT 622 vs. 625 ms), and on long-context sessions (8K
system prompts, up to 47K-token prompts) it saves only 0.4% of GPU busy time.
At this model size attention is a small share of prefill, so position barely
changes recompute cost. The reported gains likely need larger models, much
longer contexts, or a cost model that includes FlashAttention's real scaling;
revisit after calibrating the cost model against vLLM.

### Our result: posterior admission on real traffic (Dec 14)
On 3,000 requests of the Bailian traceA, a radix cache (200K tokens) that
admits a prompt only when the Beta posterior says its session is likely to
continue within 300 s (category prior per request type) gets 25.0% token hits
vs. 20.3% for admit-everything, inserting 42% of prompts. This is consistent
with the trace paper's observation that reuse is concentrated in a minority of
multi-turn sessions, and it is the project's main positive result so far.

## Multi-tenant fairness
- **Admission debt (PrefixShield).** One tenant flooding new prefixes evicts
  another tenant's warm cache. Meter newly materialized blocks into a per-tenant
  debt bucket, gate promotion while debt is outstanding, and pick eviction
  victims by projected debt.

## Prompt layout (product feature)
- Hash chains start at token 0, so changing any early token invalidates every
  later block. Order prompts static to dynamic: system instructions, sorted tool
  schemas, reference context, few-shot examples, append-only history, then
  timestamps / IDs / the current user turn. Reported up to 93.8% less prefill in
  20+ turn agent sessions **(to verify)**. The gateway can lint for this.

## Sources
- Liu, Yu, Yang (Harvard). *When Fancy Eviction Fails: Rethinking Cache
  Replacement For LLM Prefix Reuse.* [arXiv 2609.28870](https://arxiv.org/pdf/2609.28870).
  Recency vs. frequency, 8.2 s median intra-session gap.
- Wang et al. (Alibaba / SJTU). *KVCache Cache in the Wild: Characterizing and
  Optimizing KVCache Cache at a Large Cloud Provider.* USENIX ATC 2025,
  [arXiv 2506.02634](https://arxiv.org/abs/2506.02634). Workload-aware eviction.
- Wang, Buyya (Melbourne). *Preserving Admission Responsibility in Multi-Tenant
  Large Language Model Prefix Caches.* [arXiv 2608.01657](https://arxiv.org/pdf/2608.01657).
  PrefixShield admission debt.

## Traces
- Qwen Bailian anonymized production traces (timestamps, categories, session
  links, salted token-block hashes):
  [alibaba-edu/qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon).
  Verified to exist and reachable from CI; first trace to support.
- FreeInference / Chutes traces (reported at `harvardMadsys/2026_prefixcache` on
  Hugging Face) and Claude Code agent replays (reported at
  `semianalysisai/cc-traces-weka-062126`): not yet verified.

## Cost-model calibration
- No published 8B-on-A100/H100 prefill and decode numbers found yet, so defaults stay
  bandwidth-based and `benchmarks/vllm_calibrate.sh` + `softmaxx-calibrate` fit
  constants on any GPU ([docs/calibration.md](calibration.md)).
- `vllm bench serve --save-result` writes summary JSON (`completed`, `total_input_tokens`,
  `mean_ttft_ms`, `mean_tpot_ms`, `max_concurrency`); TPOT excludes the first token, which
  matches the simulator's split of prefill and decode
  ([vLLM docs](https://docs.vllm.ai/en/v0.29.0/cli/bench/serve/)).
- Prefill is fitted on concurrency-1 runs only: at higher concurrency TTFT mixes in
  queueing delay, which the simulator models separately.

## Speculative decoding

- Expected tokens per verify step with per-token acceptance alpha and k drafts:
  (1 - alpha^(k+1)) / (1 - alpha) ([Leviathan et al. 2023](https://arxiv.org/abs/2211.17192)).
- Gains shrink at large batch because verification becomes compute bound; SmartSpec
  picks the draft length per step to maximise goodput ([arXiv 2406.14066](https://arxiv.org/abs/2406.14066)).
- MagicDec shows that with long contexts KV loading keeps decode memory bound, so
  speculation helps even at high batch ([arXiv 2408.11049](https://arxiv.org/abs/2408.11049)).
- Implemented in `softmaxx.speculative`; results in [docs/results/speculative-decoding.md](results/speculative-decoding.md).

## SJF and SLO-aware scheduling (Dec 15, 2026)

- FCFS causes head-of-line blocking; SJF needs output lengths, which are unknown, but a
  learned *ranker* (relative order only) is enough to approximate it and cuts chatbot
  latency 2.8x ([Fu et al., NeurIPS 2024, arXiv 2408.15792](https://arxiv.org/abs/2408.15792)).
- Goodput (requests/s that meet TTFT and TPOT SLOs) is the serving metric that maps to
  cost per useful request ([DistServe, arXiv 2401.09670](https://arxiv.org/abs/2401.09670)).
- Implemented as `ShortestJobFirstBatcher` (uncached prefill + predicted decode) and
  `SLOAwareBatcher` (EDF, defers hopeless requests); results in
  [docs/results/sjf-slo-scheduling.md](results/sjf-slo-scheduling.md).

## Prefill/decode disaggregation (Dec 15, 2026)

- DistServe puts prefill and decode on separate GPUs to remove prefill-decode interference
  and sizes each pool for its own SLO (TTFT vs. TPOT), reporting up to 7.4x more requests
  within SLO ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)).
- Gains depend on workload and on the KV transfer link; a pragmatic study finds
  disaggregation pays off mainly for large models, long prompts and tight SLOs, with the
  P:D ratio as the key knob ([arXiv 2506.05508](https://arxiv.org/abs/2506.05508);
  [arXiv 2601.08833](https://arxiv.org/abs/2601.08833)).
- Implemented in `softmaxx.disagg` (prefill pool + KV transfer + decode pool vs.
  round-robin colocated replicas); results in
  [docs/results/pd-disaggregation.md](results/pd-disaggregation.md).

## Session policy sweep at token level (Dec 15, 2026)
- Repeated the LRU/LFU/posterior sweep on multi-turn sessions in the radix tree
  ([results](results/session-policy-sweep.md)). Token-level LFU confirms Liu et al.
  ("When Fancy Eviction Fails", arXiv 2609.28870): counts reward stale branches.
- Design lesson: admission must gate only a request's private tail. Rejecting a
  whole one-shot request also drops the system prompt it shares with chat, which
  made admission worse than plain LRU under overload; `keep_shared_prefix=True`
  fixes it (+11.7 points of hits, p99 TTFT -26%). Mirrors the KVCache-in-the-Wild
  observation (Wang et al., ATC 2025) that reuse is concentrated in shared heads.

## Autoscaling and cold starts (Dec 15, 2026)
- LLM replicas are slow to add: loading checkpoints dominates cold start (tens of seconds to
  minutes). ServerlessLLM cuts it with multi-tier local checkpoint loading
  ([arXiv 2401.14351](https://arxiv.org/abs/2401.14351)); BlitzScale multicasts weights over the
  compute network and serves while loading ([arXiv 2412.17246](https://arxiv.org/abs/2412.17246)).
- Implemented in `softmaxx.autoscale` (thinned diurnal Poisson load, static / reactive /
  predictive policies, billed cold starts, draining scale-down); results in
  [docs/results/autoscaling.md](results/autoscaling.md): with a 120 s cold start reactive
  scaling misses SLO on the ramp, and a one-cold-start-ahead forecast recovers it.

## Workload-aware posterior eviction (Dec 15, 2026)
- Wang et al. find KV reuse probability and reuse-time distributions differ by request category
  (API vs. chat, single- vs. multi-turn) and fit each with an exponential; eviction ranked by the
  per-category predicted reuse beats LRU ([arXiv 2506.02634](https://arxiv.org/abs/2506.02634)).
- Implemented as `PosteriorEvictionCache`: Beta posterior on reuse (key shrunk toward category) x
  exponential survival of the category's mean reuse gap. Results in
  [docs/results/posterior-eviction.md](results/posterior-eviction.md): ~LFU on stationary Zipf,
  best of all policies under popularity drift, where LFU falls below LRU.

## Cache-aware replica routing (Dec 16, 2026)
- SGLang's router keeps an approximate radix tree per worker of the prompts it routed there,
  sends a request to the worker with the longest prefix match when it clears a cache threshold,
  and switches to shortest-queue when load is imbalanced by absolute and relative thresholds
  ([SGLang router docs](https://docs.sglang.ai/router/router.html)). Ray Serve
  ([PrefixCacheAffinityRouter](https://docs.ray.io/en/latest/serve/llm/prefix-aware-request-router.html))
  and NVIDIA Dynamo's KV router
  ([design](https://docs.nvidia.com/dynamo/latest/components/router/configuration-and-tuning))
  apply the same idea.
- Implemented as `gateway.router.ReplicaRouter` with chained block hashes instead of a tree;
  results in [docs/results/gateway-routing.md](results/gateway-routing.md): prefill halved,
  p50 TTFT -36% vs. round robin on 4 replicas.

Ideas brief from Kalyan, Dec 14, 2026; sources above checked the same day.

## Adaptive draft length for speculative decoding (2026-12-17)
- SmartSpec ([arXiv 2406.14066](https://arxiv.org/abs/2406.14066)) picks the speculation length per step by modelling goodput from estimated acceptance and batch cost; it turns speculation off under high load.
- DISCO / dynamic speculation length ([arXiv 2405.04304](https://arxiv.org/abs/2405.04304)) learns when to stop drafting per iteration; SpecServe/AdaSpec ([arXiv 2503.05096](https://arxiv.org/abs/2503.05096)) adapts per request under SLOs.
- Our take: a conjugate Beta posterior per request category over the i.i.d. acceptance rate (accepted drafts = successes, first rejection = one failure), plugged into the existing cost model to choose k in 0..8 per iteration ([results](results/adaptive-speculation.md)).

## Per-request draft lengths in a batch (2026-12-17)

- SpecServe/AdaSpec ([arXiv 2503.05096](https://arxiv.org/abs/2503.05096)) picks a draft length per request inside a batch to meet TPOT SLOs; CORE-DRAFT ([arXiv 2612.06332](https://arxiv.org/abs/2612.06332)) frames it as cost-reward routing, and Cadence ([arXiv 2612.04294](https://arxiv.org/abs/2612.04294)) points out that one request's long draft is an externality on the rest of the batch.
- Our model: draft depth = max k_i, verify cost = sum k_i; the batch tokens/s ratio is solved per depth cap with Dinkelbach iteration (separable per category).
- Result ([per-request-speculation.md](results/per-request-speculation.md)): -14% median TPOT under load, but creative rows +35% and E2E p99 a little worse, which is exactly the externality trade-off.

## Model cascades (2026-12-18)

- FrugalGPT ([arXiv 2305.05176](https://arxiv.org/abs/2305.05176)) chains cheaper to stronger LLMs and stops when a learned scorer trusts the answer; RouteLLM ([arXiv 2406.18665](https://arxiv.org/abs/2406.18665)) instead routes each query to one model up front using preference data.
- Our take sits between them: a per-category Beta posterior over "the small answer is accepted" (mean token logprob as the verifier), and the small model is tried only when a Thompson sample beats the price ratio, i.e. when c_s + (1-p) c_l < c_l.
- Result ([model-cascade.md](results/model-cascade.md)): same cost as an always-try cascade at a 10x price gap, but at a 2x gap 30% fewer small attempts, 82% to 74% cost and 10% lower p99.

## Streaming cascades: deciding on a prefix (2026-12-18)

- Gupta et al., "Language Model Cascades: Token-Level Uncertainty and Beyond" ([ICLR 2024](https://www.iclr.cc/virtual/2024/poster/18893)): sequence-level deferral should aggregate token uncertainties with care (quantiles beat a plain mean), and length biases naive averages.
- "Learning to Partially Defer for Sequences" ([arXiv 2502.01459](https://arxiv.org/pdf/2502.01459)) defers only part of a generated sequence to the expert model, which supports deciding mid-generation rather than after the full reply.
- Our use: commit to the small stream after N tokens whose mean logprob clears the bar, else abort and stream the large model. Result ([cascade-streaming.md](results/cascade-streaming.md)): N=8 gives TTFT p50 23 ms vs 251 ms buffered at the same cost and 99.9% quality. Next idea: a quantile/min aggregate over the prefix instead of the mean.

## Hedged requests (2026-12-18)
- Dean and Barroso, "The Tail at Scale" (CACM 2013, https://research.google/pubs/the-tail-at-scale/): send a second copy after the request has been outstanding longer than the 95th percentile; in their BigTable example this cut p99.9 latency from 1,800 ms to 74 ms for about 2% more requests.
- Envoy ships the same idea as a route `hedge_policy` (hedge on per-try timeout, https://www.envoyproxy.io/docs/envoy/latest/api-v3/config/route/v3/route_components.proto). We add a hedge budget and a size-normalized delay because LLM latency scales with `max_tokens`, so one fixed delay over mixed lengths only ever hedges long generations (docs/results/gateway-hedging.md).

## Cost-aware SLO routing (2026-12-18)
- Angelopoulos and Bates, "A Gentle Introduction to Conformal Prediction" ([arXiv 2107.07511](https://arxiv.org/abs/2107.07511)): scale a point prediction by an empirical quantile of held-out residual ratios to get a bound with roughly the target coverage. We use it per replica as the latency margin instead of a hand-tuned headroom.
- Our use: route each call to the cheapest replica whose bound meets its deadline. Result ([cost-routing.md](results/cost-routing.md)): 25-50% cheaper than least-loaded at a loose deadline; no gain at a tight one, because filling cheap batches slows their in-flight calls, which per-request prediction ignores.

## Latency fits and errors-in-variables (2026-12-19)
- Regression dilution ([Wikipedia: Regression dilution](https://en.wikipedia.org/wiki/Regression_dilution)): when a regressor is measured with noise, least squares shrinks its slope toward zero and other terms absorb the effect. The send-time in-flight count is such a noisy proxy for the batch a call runs in, so our fit learned spot replicas as 1.4-1.9 ms/token (true 1.0) and starved them at tight deadlines.
- Fix: measure the regressor directly. The router integrates in-flight calls over time and fits on each call's mean concurrency; at 2 ms/token, 200 req/s, SLO 96.8% -> 99.3% and cost 0.77 -> 0.56 of all-fast ([cost-routing.md](results/cost-routing.md#why-the-tight-deadline-used-to-fail-a-biased-fit-not-the-margin)). This corrects the earlier note above: the batch externality was not the cause.

## Embedding caches for RAG (2026-12-19)
- OpenAI's embeddings API takes a string, list of strings or token arrays, with optional `dimensions` and `encoding_format` float|base64 ([API reference](https://platform.openai.com/docs/api-reference/embeddings/create)); vLLM serves the same `/v1/embeddings` for pooling models ([vLLM OpenAI server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)), so one gateway route covers both.
- An embedding is a pure function of (model, dimensions, input), so the cache keys each input, not the request. Result ([embedding-cache.md](results/embedding-cache.md)): on a re-index with 5% edits per pass, per-input caching cuts backend compute 5.4x; whole-request caching 0.6%.

## Verified semantic caching (2026-12-20)
- Removed on 2026-12-28: on real questions no judge we tried, up to a 14B model, labels well enough to learn from ([semantic-real.md](results/semantic-real.md#a-larger-model-as-the-judge)). The results below are simulated.
- vCache ([arXiv:2502.03771](https://arxiv.org/abs/2502.03771), ICLR 2026) shows a single static similarity threshold cannot bound a semantic cache's error rate; it learns per-embedding decision boundaries online and guarantees a user-set error rate, using backend answers to cached-near-miss prompts as labels.
- Our version keeps a Beta posterior per (category, similarity bin), pools labels from bins at or above (correctness is monotone in similarity), and serves only when the lower credible bound clears 1 - max_error. Result ([verified-semantic-cache.md](results/verified-semantic-cache.md)): a 2% budget makes zero wrong hits and 41% fewer late-trace backend calls than a fixed 0.95 threshold; fixed 0.90 answers 22% of unit conversions wrongly.

## Verifier judges under sampling (2026-12-21)
- A learned semantic-cache threshold is only as good as its labels. With a sampled backend (temperature > 0) a word-overlap judge labels correct rewordings as wrong (54% label accuracy here), so the verifier never opens a bin and the cache serves nothing.
- Fix: judge with the prompts. Anchors = words that tell the cached prompt from the new one (minus stopwords); answers must treat each anchor alike and their numbers must agree (subset rule). 99.7% label accuracy under sampling, 1.9x fewer 2nd-half backend calls, 0 wrong hits ([semantic-judges.md](results/semantic-judges.md)). Lexical anchors miss synonyms; that costs hits, not correctness.

## Draining before shutdown (2026-12-21)
- Learnkube, "Graceful shutdown in Kubernetes" (https://learnkube.com/graceful-shutdown): after SIGTERM an app should keep processing incoming traffic for a while (they suggest 15 s), because other components may still route to the pod; the kubelet force-kills after 30 s by default.
- Our use: `--drain-delay` keeps accepting while `/readyz` fails, `--drain-timeout` bounds open streams so the snapshot is saved before the kill. Result ([rolling-restart.md](results/rolling-restart.md)): a rolling restart of two gateways drops 40 requests without the delay and 0 with 1.5 probe intervals.

## Reasoning in tool loops (2026-12-23)
- DeepSeek ([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)): with `tools` in the request, every earlier turn's `reasoning_content` must be sent back or the API answers 400; without `tools` it is ignored.
- vLLM ([reasoning outputs](https://docs.vllm.ai/en/latest/features/reasoning_outputs/), [chat utils](https://docs.vllm.ai/en/latest/api/vllm/renderers/chat_utils/)) renamed the field to `reasoning` and reads it on input for interleaved thinking; `reasoning_content` is deprecated there.
- Our use: the translated APIs send reasoning back under both names exactly when the request has tools. Leaving it out otherwise costs nothing and keeps the cache key equal for clients that dropped it.

## Asking for less reasoning (2026-12-23)
- vLLM ([reasoning outputs](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)) maps Messages `disabled` and `between_tools` to `reasoning_effort: none`, `budget_tokens` to `thinking_token_budget`, and lets `adaptive` pin nothing.
- DeepSeek ([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)) has its own `thinking: {type}` switch, and `low`/`high`/`max` efforts it maps the other names onto. It documents no token budget.
- Our use: one operator setting picks the wording, off by default because strict servers refuse unknown fields. Guessing per upstream would turn a wrong guess into a 400 for every request.

## Structured outputs across APIs (2026-12-24)
- Anthropic ([structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)) takes `output_config.format` with a bare schema; the beta's `output_format` is deprecated, prefilled turns are incompatible, and refusals or the token limit can still end an answer early.
- vLLM ([structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)) and OpenAI ([guide](https://developers.openai.com/api/docs/guides/structured-outputs)) take the schema inside `response_format`, with a name. OpenAI reports a refusal in its own message field.
- Our use: always send `strict: true`, since OpenAI only guarantees the schema with it. The price is that its strict mode refuses some schemas Anthropic accepts, such as ones with optional fields.

## Small models and schemas (2026-12-24)
- JSONSchemaBench ([arXiv:2501.10868](https://arxiv.org/abs/2501.10868), table 4): without constrained decoding, Llama-3.2-1B matches the schema 90% of the time on simple function-call schemas and 13% on hard GitHub ones. Engines that enforce schemas reach 6% to 100%, because they do not support every keyword.
- Our use: the cascade checks the small reply itself, on by default even for servers that enforce schemas, and keeps a separate posterior for JSON since compliance differs so much from answer quality. Result ([cascade-formats.md](results/cascade-formats.md)): with those rates confidence alone passes 48% broken JSON.

## Raw prompts next to chat (2026-12-25)
- vLLM ([OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)) still serves `/v1/completions`, with `suffix` only for models that can fill in the middle.
- NVIDIA NeMo Evaluator ([log-probability evaluations](https://docs.nvidia.com/nemo/evaluator/latest/evaluation/run-evals/logprobs.html)): scoring given answers needs a completions endpoint with `echo` and `logprobs`; chat endpoints do not do.
- Our use: pass raw prompts to the upstream's own endpoint, never through chat, and cache each prompt of a list on its own, since evaluation runs repeat prompts in different groupings.

## Comparing two paths to one server (2026-12-25)
- vLLM ([bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/)) sends its warmup requests with their own `cache_salt`, so that they do not prime the prefix cache for the measured run.
- NVIDIA AIPerf ([cache-bust targets](https://docs.nvidia.com/aiperf/v0.14.0/reference/cache-bust-targets.md)) puts a marker in the system message instead, which works on any server, and warns that cross-session reuse skews latency.
- Our use: `softmaxx-compare` tags the start of every prompt per run. Without it, whichever path runs second inherits the first one's prefill.

## What an image costs (2026-12-25)
- Claude ([vision](https://platform.claude.com/docs/en/build-with-claude/vision)) charges one token per started 28x28 patch, up to 4,784 on current models and 1,568 on older ones. OpenAI ([images and vision](https://developers.openai.com/api/docs/guides/images-vision)) charges 32x32 patches times a multiplier, or 512-pixel tiles on GPT-4o-era models. Qwen3-VL ([repository](https://github.com/QwenLM/Qwen3-VL)) uses 32x32 patches.
- vLLM's Messages endpoint ([source](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/anthropic/serving.py)) moves images out of tool results into a user message.
- Our use: estimate 28x28 patches from the file header, capped at 4,784, and do the same with tool images, but after all of a turn's tool messages and labelled with the call they came from.

## Documents through a chat API (2026-12-25)
- Claude ([PDF support](https://platform.claude.com/docs/en/build-with-claude/pdf-support)) reads a page as its text (typically 1,500 to 3,000 tokens) plus a picture of it (at most 1,568).
- OpenAI ([file inputs](https://developers.openai.com/api/docs/guides/file-inputs)) also uses text and page pictures. Its chat endpoint takes PDFs only, as `file_data` or `file_id`, never a URL; it advises sending other files' contents as text.
- vLLM's Messages endpoint ([source](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/anthropic/serving.py)) translates image blocks but has no case for documents.
- Our use: text documents become tagged text, which any server can read. PDFs go on as `file` parts and are estimated at 3,818 tokens a page.

## Reading PDFs that strangers send (2026-12-26)
- Text extraction is an attack surface in any library: pypdf's [CVE-2026-49461](https://access.redhat.com/security/cve/CVE-2026-49461) lets a self-referencing form eat all memory while its text is extracted.
- One informal test ([7 Python extractors](https://dev.to/onlyoneaman/i-tested-7-python-pdf-extractors-so-you-dont-have-to-2025-edition-akm), a single one-page file) has pypdfium2 at about 0.003 s a page and pypdf at 0.024 s, with cleaner spacing from pypdfium2.
- Our use: pypdfium2, in a new process per file with a time and memory limit. Starting it costs most of the 80 ms a short PDF takes, so the text is kept: a conversation sends the whole file again with every question.

## What sound costs (2026-12-26)
- OpenAI ([realtime costs](https://developers.openai.com/docs/guides/realtime-costs)) counts 1 token per 100 ms a user speaks and 1 per 50 ms the model speaks. We assume the same for its chat audio models.
- Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)) hears at 12.5 tokens a second, one per 80 ms.
- Our use: 12.5 a second in and 20 out, from the length in the file's header. OpenAI's API gives every spoken answer an `expires_at`, after which later turns cannot refer to it, so that date limits how long the answer may be cached.

## What a video costs (2026-12-26)
- Qwen3-VL ([video processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)) samples 2 frames a second, 4 to 768 in all, and merges frames in pairs and pixels in 32x32 patches. Its authors ([repository](https://github.com/QwenLM/Qwen3-VL)) advise at most 24,576 patches over all frames, so 12,288 tokens.
- vLLM ([media loader](https://github.com/vllm-project/vllm/blob/main/vllm/multimodal/media/video.py)) also takes a video as a comma-separated list of JPEG frames and reads the first 32 by default. It can keep media under a client's `uuid` ([multimodal inputs](https://github.com/vllm-project/vllm/blob/main/docs/features/multimodal_inputs.md)), and fails a request that names media it does not have.
- Our use: the same count, from the length and size in the file's index. The `uuid` identifies media in cache-aware routing.

## Caching rerank scores (2026-12-26)
- vLLM ([protocol](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/pooling/scoring/protocol.py), [routes](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/pooling/scoring/api_router.py)) serves `/rerank`, `/v1/rerank` and `/v2/rerank`. `top_n` 0 means all, and documents are returned by default.
- Cohere ([v2 reference](https://docs.cohere.com/v2/reference/rerank)) returns an index and a score only, and advises at most 1,000 documents a request.
- jina-reranker-v3 ([arXiv:2509.25085](https://arxiv.org/abs/2509.25085)) reads the query and all candidates in one context window, so its scores are not independent.
- Our use: one cached score per query and document by default, and per candidate list with `--rerank-cache lists`.

## Scoring pairs of texts (2026-12-26)
- vLLM's `/score` ([protocol](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/pooling/scoring/protocol.py)) takes one query for N documents or N pairs, under four sets of field names, and runs the same code as `/rerank`, so their scores can share a cache.
- For jina-reranker-v3 vLLM ([io_processor](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/pooling/scoring/io_processor.py)) puts one query's documents in one prompt, but gives each pair of a list its own. Sending pairs that share a query as one query would change their scores.
- SGLang's `/v1/score` ([decision models](https://lmsysorg.mintlify.app/docs/supported-models/decision_models.md)) and vLLM's [`/generative_scoring`](https://docs.vllm.ai/en/latest/serving/online_serving/generative_scoring/) score `label_token_ids` with a chat model instead.
- vLLM's [batch runner](https://github.com/vllm-project/vllm/blob/main/examples/features/openai_batch/README.md) takes embeddings, score and rerank lines, not just chat.

## Batches on the Messages API (2026-12-26)
- Anthropic ([batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)) takes up to 100,000 requests or 256 MB in one call, checks each request's `params` only while it runs, and reports canceled and expired requests as results. `stream` and `max_tokens: 0` are refused, and counts stay at `processing` until the whole batch ends.
- Our use: the same rules on the Batch API's store, so one queue, cache and journal serve both. Results go after 29 days, as there.

## How long batch files are kept (2026-12-27)
- OpenAI ([create file](https://developers.openai.com/api/reference/resources/files/methods/create), and its Python SDK) deletes files with purpose `batch` after 30 days unless `expires_after` says otherwise (1 hour to 30 days after `created_at`); [batches](https://developers.openai.com/api/reference/resources/batches/methods/create) take `output_expires_after` for their results.
- Anthropic ([batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)) keeps results for 29 days after the batch was created. The batch can still be viewed after that. In the SDK, `archived_at` is when results became unavailable.
- Our use: the same defaults, with `--batch-file-days` as the operator's upper limit, since here the disk is theirs.

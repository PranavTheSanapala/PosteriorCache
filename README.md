# Softmaxx

Cheaper, faster LLM inference through smarter caching and scheduling.

**[See it working: the one-minute interactive explainer](https://pranavthesanapala.github.io/softmaxx/)**

**In plain words:** every question sent to an AI model costs money and time,
even when someone asked the same thing a minute ago. Softmaxx sits
between an app and its model, reuses answers when it can, and learns which
answers are worth keeping in limited memory.

Softmaxx has two parts:

1. **A serving simulator** (pure Python, no GPU needed) that models an LLM
   engine's batching, prefix/KV caching, GPU memory and cost, and replays both
   synthetic workloads and real production traces.
2. **An OpenAI-compatible gateway** that puts the winning ideas in front of
   any LLM server: response and semantic caching, request coalescing, Bayesian
   cache admission, a prompt-layout linter and Prometheus metrics.

The research focus is **posterior-driven caching**: deciding which prompts (and
their KV cache) are worth keeping, using a Beta-Bernoulli posterior on how
likely each one is to be reused, learned online per traffic category.

## Highlights

| Idea | Result |
|---|---|
| **Real model**: gateway in front of vLLM (Qwen3-0.6B on a CPU), 60% repeated questions | 1.45x requests per second, median time to first token 40% lower; no clear cost with no repeats ([results](docs/results/real-model.md)) |
| Bayesian cache admission on a **real production trace** (Alibaba Qwen Bailian) | prefix-cache hits 20.3% to 25.0% at the same memory |
| Bayesian admission with one-off traffic (simulated) | cache hits nearly double, p99 latency -21% |
| Longest-prefix-match scheduling under overload | +54% throughput, 8x lower p99 TTFT |
| Radix-tree KV cache on multi-turn chat | 10x lower p99 TTFT vs. whole-prompt caching |
| GPU + CPU-memory tiered KV cache | 11x lower p99 TTFT vs. GPU-only |
| Chunked prefill with shortest-first chunks | 19x smaller decode stalls, median TTFT kept |
| Prefill/decode disaggregation (2P+2D vs. 4 colocated GPUs, chat overload) | 1.6x SLO goodput, 4x lower p99 TTFT ([results](docs/results/pd-disaggregation.md)) |
| Autoscaling on a diurnal load (reactive vs. peak-sized fleet) | 23% fewer GPU-hours at 100% SLO; forecasting needed once cold starts reach 120 s ([results](docs/results/autoscaling.md)) |
| Session-keyed admission on chat + one-shot API traffic (radix cache) | hits 48% to 60%, p99 TTFT -26%; token-level LFU loses 23 points to LRU ([results](docs/results/session-policy-sweep.md)) |
| Tenant-fair caching next to a noisy neighbour | quiet tenant's hits 40% to 86% |
| Machine-checked proofs of the block cache's algorithm (AnTT, the proof language of Anthropic's Rattle) | never over capacity, never evicts a running request's blocks, pins never leak; the Python code is tested against the proved model ([details](verified/README.md)) |
| Gateway with posterior admission (load test) | 30% fewer backend calls, mean latency -35% |
| Gateway deadline scheduler at 2x overload (EDF + shedding vs. FIFO) | interactive in-SLO 4% to 100%, goodput 3.4x ([results](docs/results/gateway-scheduling.md)) |
| Offline batch priority with 4 reserved slots vs. a shared FIFO queue | backend busy 22% to 84% with chat 99.9% in SLO (FIFO: 0%) ([results](docs/results/batch-priority.md)) |
| 600-line eval job via `/v1/batches` vs. a client-side loop, with live chat | chat 100% in SLO vs. 26-47%; repeated prompts free (600 lines, 400 calls) ([results](docs/results/batch-api.md)) |
| RAG re-index (5% of chunks edited per pass) + repeated queries via `/v1/embeddings` | per-input cache: 5.4x less backend compute (18.5x on the first re-index after a restart, via the snapshot); whole-request cache: 0.6% ([results](docs/results/embedding-cache.md)) |
| RAG reranking (50 candidates per query, popular queries, 5% of chunks edited now and then) via `/v1/rerank` | a score per query and document: 17% of the modelled compute, vs 37% for a whole-request cache; 86% when 4 of 5 queries are new ([results](docs/results/rerank-cache.md)) |
| 2,000-line batch through 3 gateway restarts, durable (`--batch-state-dir`) vs. in memory | 2,032 vs. 5,040 upstream calls, output 2.2x sooner ([results](docs/results/batch-restart.md)) |
| Streaming (SSE) through the gateway with the response cache, Zipf FAQ mix | 2.6x req/s, p50 TTFT 7x lower, 63% fewer GPU calls ([results](docs/results/gateway-streaming.md)) |
| Bursts of identical streamed misses, one upstream stream fanned out | 16x fewer backend calls, p50 TTFT 5.9x lower, 3.1x req/s ([results](docs/results/gateway-fanout.md)) |
| Cache-aware routing over 4 replicas vs. round robin | prefill tokens halved, p50 TTFT 36% lower, 35% more req/s ([results](docs/results/gateway-routing.md)) |
| Cache-aware routing over 2 **real vLLM servers** vs. round robin (12 system prompts, Qwen3-0.6B on CPUs) | prompt tokens reused 44% to 70% as reported by the servers, 47% more req/s; no gain when every server can cache every prompt ([results](docs/results/routing-real.md)) |
| Failover when 1 of 4 replicas hangs (retry + ejection vs. none) | 87.5% to 100% success, 8x fewer calls to the dead replica than retries alone ([results](docs/results/gateway-failover.md)) |
| Hedged requests with 3% straggling calls (p95, per-token delay) | p99 slowdown 10x to 2.6x for 3.4% extra backend calls ([results](docs/results/gateway-hedging.md)) |
| Cost-aware SLO routing, 1 fast + 2 spot replicas | 26-50% cheaper than least-loaded at 98.8%+ in SLO (3 ms/token); 19% cheaper at 99.3% (2 ms/token) ([results](docs/results/cost-routing.md)) |
| Per-tenant rate limits with a noisy neighbour at 150% of capacity | quiet tenant p50 2.2 s to 41 ms; cache hits free against token budgets (4.4x more answers at 70% repeats) ([results](docs/results/gateway-tenants.md)) |
| Model cascade with two **real models** (Qwen3-0.6B before 1.7B, 600 graded maths questions) | judged by its logprobs, 2 points more right answers than random routing at the same cost if the small model is 10x cheaper; by asking it twice, 4 points; at 3x cheaper both are mostly worse than random. So free text goes to the large model by default ([results](docs/results/cascade-real.md)) |
| The same cascade, simulated with a small model that knows when it is wrong | 42% of large-model cost at full quality, median latency 3.4x lower; at a 2x price gap 30% fewer wasted small calls than an always-try cascade ([results](docs/results/model-cascade.md)) |
| Early-commit streaming through the cascade | streamed TTFT p50 251 ms to 23 ms vs judging the whole small reply, same cost, 99.9% quality ([results](docs/results/cascade-streaming.md)) |
| Gateway response cache shared with a one-off-prompt flood | fair-share eviction lifts quiet tenants' hits 54% to 80%; per-tenant isolation costs 12-14 pts ([results](docs/results/gateway-cache-share.md)) |

Simulated numbers come from an analytical cost model of a 7B model on one
A100-class GPU; they compare policies, not absolute hardware speed. Negative
results (depth-aware eviction, LFU vs. LRU) are reported below too.
The [results report](docs/report.md) collects the sweeps with figures.

![Prefix-cache hit rate by policy](docs/figures/cache-policies.svg)

## Would it save you anything?

Ask your own request log. Nothing is sent anywhere, and no model is needed:

```bash
softmaxx-estimate requests.jsonl --model-prices gpt-4o=2.5/10
```

It replays the log through the gateway's cache code and prints the calls, tokens and
dollars that would have been saved, with what the numbers rest on. [How it works, which
logs it reads, and how to record one](docs/estimate.md).

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
```

To run the simulator on constants fitted to your own GPU instead of the
built-in A100 estimates, see [docs/calibration.md](docs/calibration.md).

## Gateway (the product)

`softmaxx-gateway` is a drop-in OpenAI-compatible endpoint you put in
front of vLLM, SGLang or any OpenAI-style API. Point your client's base URL at
it and it:

- answers repeated deterministic requests (temperature 0) from cache,
- can answer reworded questions ("I lost my card", "My card got lost") from a
  semantic cache that compares them by meaning, with any `/v1/embeddings` server:
  `--semantic-embeddings http://localhost:8001/v1 --semantic-embedding-model NAME`.
  Off by default. On [3,080 real customer questions](docs/results/semantic-real.md)
  it saved 12% of the calls at the default threshold with 2.8% of the served answers
  belonging to another question, and 36% with 4.4% at 0.90. `--semantic-threshold`
  alone compares spelling and saves far less.
  Measure on your own questions before lowering the threshold,
- coalesces identical requests that arrive while one is already in flight,
- uses the Bayesian admission policy (optional) so one-off traffic does not
  flush hot entries; tag traffic with an `X-Softmaxx-Category` header,
- lints prompt layout: `POST /v1/lint` flags timestamps, IDs and unsorted tool
  schemas placed before the final user turn, which silently turn every request
  into a prefix-cache miss upstream; the gateway counts them in `/metrics`,
- tags every response `X-Softmaxx: hit | semantic | miss | coalesced | bypass`, and
  exposes `/stats` (JSON) and `/metrics` (Prometheus),
- shows it all live at `/dashboard` ([guide](docs/dashboard.md)).

```bash
pip install -e ".[gateway]"
softmaxx-gateway --upstream http://localhost:8000/v1 --admission-threshold 0.3
# or try it without a GPU:
softmaxx-gateway --upstream mock
# or keep settings in a file (flags still override it):
softmaxx-gateway --config examples/gateway.toml

curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"What is KV caching?"}],"temperature":0}'
```

### Gateway load test

`python benchmarks/gateway_load.py`: 3,000 requests at 400 req/s against the
mock backend; 60% are repeated FAQ questions (Zipf over 50), 40% are one-off
batch prompts tagged with their category. The cache holds only 20 responses.

| policy | backend calls | hit rate | mean latency | p50 latency | p99 latency |
|---|---|---|---|---|---|
| no cache | 2,456 | 0.0% | 25.7 ms | 28.1 ms | 29.1 ms |
| LRU (20 entries) | 1,937 | 31.3% | 18.9 ms | 27.8 ms | 29.1 ms |
| LRU + posterior (20 entries) | 1,713 | 40.7% | 16.6 ms | 27.7 ms | 29.1 ms |

- Coalescing alone (the "no cache" row) already removes 18% of backend calls,
  because popular questions arrive while an identical one is in flight.
- Posterior admission learns that `batch` traffic never repeats and stops
  caching it, so the 20 slots hold FAQs: hit rate 31% to 41% and 30% fewer
  backend calls than no caching (12% fewer than plain LRU), with mean latency
  down 35%.

### Overload protection

`--max-concurrency N` caps backend calls in flight and queues the rest in the
gateway, earliest deadline first. Clients set a budget per request with
`X-Softmaxx-Deadline-Ms` (or a default with `--slo-ms`); a request that
cannot get a slot in time, or arrives to a queue longer than `--max-queue`,
gets an OpenAI-style 429 with `Retry-After` instead of a slow timeout. Cache
hits skip the queue. `/stats` and `/metrics` report queue depth, wait time and
shed counts. Under 2x overload this keeps chat turns 100% inside their SLO
versus 4% with FIFO ([results](docs/results/gateway-scheduling.md)).

A model server's own errors reach the client with their status and message, in
streams too ([docs/errors.md](docs/errors.md)). `--upstream-timeout` sets how
long a silent server is given.

For reasoning models, `--reasoning-control openai|vllm|llamacpp|deepseek` lets
Anthropic SDK clients set how much the model reasons
([docs](docs/anthropic-api.md#how-much-the-model-reasons)).

For model servers that cannot read PDFs, `--read-pdfs` sends their text instead
([docs](docs/anthropic-api.md#pdfs-for-servers-that-cannot-read-them)).

### Streaming

`stream: true` requests are served as server-sent events. Cache hits replay as
a chunk stream; misses are relayed from the upstream as they arrive, then
reassembled and offered to the cache, so streaming and plain clients share
entries. `/metrics` adds a time-to-first-token histogram per outcome
([results](docs/results/gateway-streaming.md)). Concurrent identical misses
share one upstream stream: late joiners replay the chunks already sent and then
follow it live ([results](docs/results/gateway-fanout.md)).

Several upstreams: `--upstream http://gpu0:8000/v1,http://gpu1:8000/v1` puts a
replica router in front of them. `--route cache_aware` (the default) sends each
prompt to the replica that already holds its prefix in KV cache and falls back
to least loaded when the fleet is imbalanced; `round_robin` and `least_loaded`
are there for comparison ([on real servers](docs/results/routing-real.md),
[simulated](docs/results/gateway-routing.md)). Start vLLM with
`--enable-prompt-tokens-details` and `/stats` shows what each server reused. Try it
without GPUs with `--upstream mock --mock-replicas 4`. A replica that fails
`--fail-threshold` calls in a row is ejected for `--eject-seconds` and failed
calls are retried on another replica (`--max-attempts`); if every try fails
the client gets an OpenAI-style 502 ([results](docs/results/gateway-failover.md)).
`--hedge-quantile 0.95` copies a call that is still running after the p95
latency (scaled by `max_tokens`) to a second replica and keeps the first
answer, capped by `--hedge-budget` ([results](docs/results/gateway-hedging.md)).
For a mixed fleet, `--route cost_slo --replica-prices 3,1,1` sends each call
to the cheapest replica whose learned latency bound meets its deadline
(`X-Softmaxx-Deadline-Ms` or `--slo-ms`) ([results](docs/results/cost-routing.md)).

Multi-tenant: `--tenant-rps 50 --tenant-tpm 200000` gives each tenant (bearer
key or `X-Softmaxx-Tenant`) a request bucket and a per-minute token
budget; `--api-keys sk-a=alice,sk-b=bob` makes keys mandatory. Only backend
tokens are charged, so cached answers are free. Over-limit requests get a 429
with `Retry-After`, and per-tenant usage is on `/stats` and `/metrics`, which then need
`--metrics-token` or the key of a `--ledger-admins` tenant
([results](docs/results/gateway-tenants.md)).
`--cache-scope tenant` keeps each tenant's cached answers private (no
cross-tenant hits or timing probes); `--cache-fair-share` evicts from the
tenant holding the most entries so a flood cannot flush everyone else
([results](docs/results/gateway-cache-share.md)).

Warm restarts: `--cache-snapshot /data/cache.jsonl` restores the response
cache (and the admission policy's learned priors) at startup, saves it every
`--snapshot-interval` seconds and on shutdown, so a deploy does not send every
hot prompt back to the GPUs (2.6x fewer backend calls and 6x lower p99 right
after a restart; [results](docs/results/gateway-restart.md)). The semantic
cache is saved alongside, and so are the Responses API's stored conversations ([docs](docs/responses-api.md#across-restarts)).
What the model cascade learned about its small model is kept too, so a server
that goes silent during a deploy does not hold requests until the timeout
([results](docs/results/cascade-restart.md)).
Saves run off the event loop: writing 63 MB of caches delays open streams by
about 3 ms at p99 instead of over 500 ms ([results](docs/results/snapshot-pause.md)).

Zero-downtime deploys: on SIGTERM `/readyz` turns 503 while the gateway keeps
serving for `--drain-delay` seconds, then open streams get `--drain-timeout`
seconds before the snapshot is saved. A rolling restart of two gateways under
load drops 0 requests instead of 40 ([results, Kubernetes settings](docs/results/rolling-restart.md)).

Per-request freshness: clients send `Cache-Control: no-cache`, `no-store` or
`max-age=N` (and `X-Softmaxx-TTL: N` to shorten an answer's life), and
hits carry an `Age` header. Freshness-sensitive callers can share a long-TTL
cache safely: max-age on 20% of traffic keeps 80% hits with no stale answers,
where a short global TTL drops to 52% ([results](docs/results/cache-freshness.md)).

Model cascade: `--cascade-small URL` puts a cheap model in front of
`--upstream` for requests with `"model": "auto"` whose answers can be checked. A
request with a JSON schema or tools is tried on the small model, and goes on to the
large one if the reply does not match the schema
([results](docs/results/cascade-formats.md)). A Beta posterior per
`X-Softmaxx-Category` learns where the small attempt is worth its price, so hopeless
categories go straight to the large model. **Free text goes to the large model**,
because nothing can tell a bad small answer: how sure the small model is
[hardly beat random routing with two real models](docs/results/cascade-real.md), and asking
it twice pays only if it costs less than about a sixth as much. If you
have graded your own small model and want it anyway, set `--cascade-min-logprob` by the
`small_logprob` percentiles in `/stats`; replies less sure than that go on to the large
model. With that bar, add `--cascade-stream-commit 16`
so streamed requests relay the small model live once its first 16 tokens look
confident instead of waiting for the whole reply
([results](docs/results/cascade-streaming.md)). If the
small server is down or refuses a request, the large model answers; if it goes silent
for twice its usual reply time (`--cascade-patience`), the large model is started
beside it and the first good answer wins. A small model that got slower for good is
dropped once it needs over 3 times as long as the large one usually does
(`--cascade-max-slowdown`), also when it slows down little by little
or the large one gets faster
([results](docs/results/cascade-outage.md)).

**Anthropic clients too**: `POST /v1/messages` serves the Anthropic Messages API
(tools, images, streaming events) by translating to chat completions, so both
SDKs share one cache, one scheduler and one set of tenant keys. Message Batches
run in the idle capacity that live chat leaves
([docs/anthropic-api.md](docs/anthropic-api.md)).

**OpenAI Responses API**: `POST /v1/responses` works on any chat-completions
upstream, with streaming events, function tools and stored conversations
(`previous_response_id`), on the same shared cache
([docs/responses-api.md](docs/responses-api.md)).

**Raw prompts**: `POST /v1/completions` serves code autocomplete, base models and
evaluation tools with the same cache and scheduler. Each prompt of a list is cached
on its own ([docs/completions-api.md](docs/completions-api.md)).

**Sound**: recordings count by the second in quotes and routing, and spoken
answers are cached only while the client can still reply to them
([docs/audio.md](docs/audio.md)).

**Video**: clips count by length and frame size in quotes and routing, and a
conversation about a clip stays on the replica that has watched it
([docs/video.md](docs/video.md)).

**Honest usage**: replies served from cache report their prompt as
`cached_tokens` plus billed vs saved tokens (and dollars), so client-side cost
dashboards see the savings ([docs/usage-accounting.md](docs/usage-accounting.md)).

**Spend ledger**: `GET /v1/usage` shows each team's billed and saved dollars
per model and hour, and `--tenant-daily-dollars` caps backend spend per UTC day
while cache answers stay free: at 70% repeats a $0.02 cap answers 27x more
requests ([docs](docs/usage-accounting.md#spend-ledger-and-daily-dollar-caps)).

Docker: `docker build -t softmaxx . && docker run -p 8080:8080 -e SOFTMAXX_UPSTREAM=http://host:8000/v1 softmaxx`

**Try it in 30 seconds**, no GPU or server needed: `softmaxx-demo` sends a
support-bot workload through an in-process gateway and prints what it saved
(80% of 200 requests never reach the model; hits answer 17x faster). The full
stack with Prometheus is one command:
`docker compose -f examples/docker-compose.yml up --build`. See
[docs/quickstart.md](docs/quickstart.md).

## Results

All numbers come from an analytical cost model (simulated 7B model on one
A100-class GPU at $2/hour), not real hardware; they compare policies against
each other. `util %` is GPU busy time; `busy $/1M tok` is the cost if you only
paid while the GPU computes, which is what a policy saves once you right-size
the fleet.

### Independent requests

`softmaxx-bench --seed 5`: 1,000 requests at 4 req/s, 8 shared 1K-token
system prompts.

```
                  policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
-------------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
                  static | 317.16 |    130,085.25 |    235,672.70 |         14.57 |      237.75 |        0.00 |     1.75 | 100.00 |          1.75
              continuous | 610.75 |        193.24 |        626.12 |         33.82 |       21.16 |        0.00 |     0.91 | 100.00 |          0.91
          continuous+lru | 616.12 |         54.48 |        307.63 |         15.82 |        8.42 |       60.27 |     0.90 |  99.93 |          0.90
continuous+lru+posterior | 616.12 |         54.48 |        307.63 |         15.82 |        8.42 |       60.27 |     0.90 |  99.93 |          0.90
```

- Continuous batching roughly halves cost per token versus static batching and
  removes the queueing collapse (static TTFT grows to minutes at this load).
- An LRU prefix cache holding just 4 of the 8 system prompts cuts median TTFT
  3.5x and p99 end-to-end latency 2.5x.

### Multi-turn chat sessions

`softmaxx-bench --workload sessions --rate 1 --seed 0`: 300 sessions
(about 1,300 turns), each turn's prompt is the full conversation so far.

```
                  policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
-------------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
                  static | 240.52 |    198,101.40 |    408,124.88 |         17.13 |      412.00 |        0.00 |     2.31 |  99.89 |          2.31
              continuous | 447.83 |     27,105.65 |     58,075.14 |        130.28 |      100.94 |        0.00 |     1.24 |  99.30 |          1.23
          continuous+lru | 447.94 |        312.97 |      6,531.14 |         69.04 |       38.44 |       39.27 |     1.24 |  88.43 |          1.10
continuous+lru+posterior | 447.94 |        312.97 |      6,531.14 |         69.04 |       38.44 |       39.27 |     1.24 |  88.43 |          1.10
        continuous+radix | 448.42 |        102.08 |        624.99 |         24.58 |       17.46 |       64.54 |     1.24 |  87.69 |          1.09
    continuous+blockhash | 448.42 |        102.05 |        637.17 |         24.69 |       16.91 |       64.48 |     1.24 |  87.69 |          1.09
```

- A whole-prefix LRU cache only reuses the system prompt. The radix-tree cache
  also reuses each session's earlier turns: cache hits rise from 39% to 64% of
  prompt tokens, p99 TTFT falls 10x (6.5 s to 0.62 s) and p99 end-to-end latency
  falls 2.2x with the same GPU.
- The vLLM-style block-hash cache (16-token blocks) and the radix tree end up
  within 2% of each other on every metric. Getting there took one fix: the
  radix tree originally evicted a whole leaf (often an entire conversation
  branch) at once and was ~8% worse on p99 TTFT; it now trims only the needed
  tokens from a leaf's tail.
- GPU busy time drops only about 12%: at these lengths decode, not prefill,
  dominates compute, so prefix caching mainly buys latency, not throughput.

### Posterior admission with one-off traffic

`softmaxx-bench --requests 2000 --rate 4 --prefixes 16 --one-off-frac 0.5 --seed 5`:
half the requests carry a unique prompt that is never reused (think batch jobs
with per-item prompts), mixed with chat traffic on 16 shared system prompts.

```
                  policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
-------------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
                  static | 328.55 |    231,690.84 |    448,560.63 |         14.56 |      449.96 |        0.00 |     1.69 | 100.00 |          1.69
              continuous | 624.26 |        197.72 |      1,484.02 |         35.74 |       24.02 |        0.00 |     0.89 | 100.00 |          0.89
          continuous+lru | 624.99 |        167.31 |        689.78 |         29.31 |       20.38 |       11.00 |     0.89 | 100.00 |          0.89
continuous+lru+posterior | 625.57 |        154.74 |        586.54 |         25.00 |       16.07 |       21.14 |     0.89 |  99.98 |          0.89
```

- Plain LRU caches every one-off prompt, which evicts the hot shared prefixes.
- `PosteriorAdmissionCache` learns a Beta posterior on reuse probability per
  traffic category and per prefix, and only admits prefixes likely to come back
  within 30 s. Cache hits nearly double (11% to 21% of prompt tokens), p99 TTFT
  drops 15% and p99 end-to-end latency drops 21%, with the same cache size.

### Longest-prefix-match scheduling under overload

`softmaxx-bench --requests 2000 --rate 5 --prefixes 32 --zipf 0.8 --prefix-len 2048 --cache-tokens 8192 --max-batch 32 --seed 1`: 32 shared 2K-token prefixes with a mild skew, a cache that holds 4
of them, and more traffic than FCFS can serve.

```
                  policy |  tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | E2E p99 (s) | cache hit % | $/1M tok | util % | busy $/1M tok
-------------------------+--------+---------------+---------------+---------------+-------------+-------------+----------+--------+--------------
                  static | 216.91 |    482,019.39 |    969,772.00 |         18.63 |      971.81 |        0.00 |     2.56 | 100.00 |          2.56
              continuous | 401.06 |    166,984.76 |    339,144.10 |         77.78 |      349.83 |        0.00 |     1.39 | 100.00 |          1.39
          continuous+lru | 467.52 |    110,501.21 |    233,759.93 |         67.06 |      243.28 |       23.41 |     1.19 | 100.00 |          1.19
                 lpm+lru | 718.57 |      8,570.86 |     28,577.30 |         42.69 |       38.05 |       72.33 |     0.77 | 100.00 |          0.77
continuous+lru+posterior | 467.52 |    110,501.21 |    233,759.93 |         67.06 |      243.28 |       23.41 |     1.19 | 100.00 |          1.19
```

- FCFS admits requests in arrival order, so the cache churns through all 32
  prefixes and only 23% of prompt tokens hit. Admitting queued requests whose
  prefix is already cached first (`LongestPrefixBatcher`, as in SGLang) raises
  hits to 72%, which frees enough GPU time for **54% more throughput** (468 to
  719 tok/s), **35% lower cost per token** and **8x lower p99 TTFT**.
- The starvation bound matters: with `--max-wait 5` the queue delay exceeds the
  bound, nearly every request counts as starving, and the policy degrades to
  FCFS (24% hits). It must be set above the expected queueing delay.
- Below saturation the gain is smaller (at 3 req/s: p99 TTFT 9.0 s to 4.1 s),
  and on chat sessions it is neutral, because turns of one session arrive
  seconds apart and rarely sit in the queue together.

### GPU memory pressure

`softmaxx-bench --requests 1500 --rate 4 --kv-capacity N --seed 3`, where N
is GPU KV memory in tokens (paged in 16-token blocks, recompute preemption):

| KV memory (tokens) | continuous: TTFT p50 / p99 | lpm+lru: TTFT p50 / p99 |
|---|---|---|
| 200,000 | 189 ms / 780 ms | 51 ms / 335 ms |
| 50,000 | 239 ms / 2,619 ms | 51 ms / 335 ms |
| 25,000 | 13,745 ms / 28,041 ms | 53 ms / 474 ms |

Without a prefix cache, every request recomputes its prompt and holds the
engine longer, so a smaller memory budget forces queueing and preemption and
TTFT collapses. With prefix caching, requests finish fast enough that the same
memory is never the bottleneck. In this model the prefix cache is a separate
memory pool; sharing one pool between cached prefixes and running requests is
a follow-up.

### Chunked prefill: trading first-token latency for smooth decoding

300 short chats (6 req/s) mixed with twenty 8K-token document prompts
(`tests/test_chunked_prefill.py::mixed_workload`). "Stall p99" is the p99 over
requests of the longest pause between two output tokens.

| scheduler | stall p99 (ms) | TPOT p50 (ms) | TTFT p50 (ms) | TTFT p99 (ms) | tok/s |
|---|---|---|---|---|---|
| continuous (no chunking) | 1,066 | 21.0 | 52 | 2,093 | 838 |
| chunked, 2048 tokens | 284 | 20.9 | 53 | 2,402 | 838 |
| chunked, 512 tokens | 87 | 24.5 | 242 | 3,335 | 838 |
| chunked, 256 tokens | 56 | 29.9 | 1,169 | 4,614 | 836 |
| chunked, 2048, shortest first | 277 | 22.1 | 52 | 1,911 | 838 |
| chunked, 512, shortest first | 88 | 25.7 | 83 | 3,033 | 838 |
| chunked, 256, shortest first | 56 | 32.8 | 64 | 4,512 | 837 |

- Without chunking, every 8K-token prompt freezes all streaming responses for
  about a second. 512-token chunks cut the worst stall 12x.
- With first-come-first-served chunks, the cost is time to first token: short
  prompts wait behind a long prompt's chunks (median TTFT 52 ms to 1.2 s at 256).
- Spending the chunk budget on the prompt with the least prefill left
  (`chunk_order="shortest"`) removes most of that cost: 256-token chunks keep
  the 19x smaller stall with a median TTFT of 64 ms. Long documents absorb the
  delay instead, which is where it hurts least.

### Noisy neighbours: tenant-fair caching

A quiet tenant (1 req/s on 2 hot 1K-token system prompts) shares a 4K-token
prefix cache with a noisy tenant sending 3 req/s of one-off prompts
(`tests/test_tenant_cache.py`).

| cache | quiet tenant hit % | quiet TTFT p50 | quiet TTFT p99 |
|---|---|---|---|
| shared LRU | 40.1% | 148 ms | 577 ms |
| `TenantFairCache` | 86.5% | 49 ms | 419 ms |

With one shared LRU the noisy tenant's flood evicts the quiet tenant's prompts,
so the quiet tenant pays for someone else's traffic. Giving each tenant a fair
share and charging evictions to whoever is over it (PrefixShield's
admission-responsibility idea) restores the quiet tenant's hit rate, while
spare capacity stays usable when only one tenant is active.

### Replaying a real production trace

`python benchmarks/bailian_replay.py --requests 3000 --time-scale 3`: the first
3,000 requests of Alibaba's anonymised Qwen Bailian chat trace (traceA, from
the USENIX ATC '25 "KVCache Cache in the Wild" release), slowed 3x to fit one
simulated replica, with a 200K-token prefix cache.

| policy | cache hit % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p99 (s) | GPU busy (s) |
|---|---|---|---|---|---|
| continuous, no cache | 0.0 | 161 | 2,267 | 52.8 | 2,524 |
| continuous + radix | 20.3 | 98 | 2,117 | 44.4 | 2,517 |
| continuous + block-hash | 20.3 | 99 | 2,118 | 44.4 | 2,517 |
| radix + posterior admission | 25.0 | 91 | 2,073 | 42.1 | 2,516 |
| LPM + radix | 20.4 | 97 | 2,141 | 44.4 | 2,517 |

- Real chat traffic reuses far less than the synthetic workloads: a 200K-token
  cache serves 20% of prompt tokens, and a 1M-token cache 40% (TTFT p50 161 ms
  to 72 ms, E2E p99 52.8 s to 36.7 s).
- **Posterior admission works on real traffic.** Learning, per session and
  request type, whether a conversation is likely to continue within 5 minutes,
  and caching only those, raises hits from 20.3% to 25.0% with the same memory
  while inserting only 42% of prompts. Most sessions in the trace are single
  turns whose prompts would otherwise push out live conversations.
- Radix tree and block-hash caches are indistinguishable here, because the
  trace's prefix sharing happens on 16-token block boundaries.
- GPU busy time barely moves: in this trace outputs average ~400 tokens, so
  decode dominates and prefix caching buys latency, not GPU hours. The
  bigger cost lever for this workload is batching and decode efficiency.

### Offloading the prefix cache to CPU memory

300 chat sessions with 1K-token system prompts at 1 session/s, radix caches:

| prefix cache | cache hit % | TTFT p50 (ms) | TTFT p99 (ms) | E2E p99 (s) |
|---|---|---|---|---|
| GPU only, 8K tokens | 50.1 | 179 | 1,868 | 28.5 |
| GPU 8K + DRAM 256K (`TwoTierCache`) | 93.7 | 55 | 167 | 8.5 |
| GPU 264K (ideal, not affordable) | 93.8 | 34 | 106 | 6.9 |

Host DRAM is cheap and large. Copying KV back over PCIe (~20 us per token)
costs about a fifth of recomputing it, so a DRAM tier recovers nearly all of
the hit rate of an unaffordably large GPU cache and cuts p99 TTFT 11x versus
GPU-only, paying only the copy time.

## Layout

| Module | What it does |
| --- | --- |
| `workload.py` | Poisson requests and multi-turn token-level chat sessions |
| `costmodel.py` | Prefill and decode step time, $ per GPU-hour |
| `schedulers.py` | Static, continuous, chunked-prefill and longest-prefix-match batching |
| `simulator.py` | Discrete-event engine loop |
| `cache/` | Prefix caches (LRU, LFU, radix, block-hash, tenant-fair, GPU+DRAM tiers) and Bayesian admission |
| `metrics.py` | TTFT, TPOT, latency percentiles, throughput, $ per 1M tokens |
| `cli.py` | `softmaxx-bench` comparison table |
| `calibrate.py` | `softmaxx-calibrate`: fit cost-model constants to `vllm bench serve` runs ([guide](docs/calibration.md)) |
| `loadgen.py` | `softmaxx-loadgen`: streaming TTFT/TPOT benchmark of any live OpenAI-compatible endpoint ([guide](docs/live-endpoint.md)) |
| `compare.py` | `softmaxx-compare`: a real model server with and without the gateway ([guide](docs/gpu-benchmark.md)) |
| `estimate.py` | `softmaxx-estimate`: what the gateway would have saved on your own request log ([guide](docs/estimate.md)) |
| `requestlog.py` | Reads that log: plain bodies, OpenAI batch files, LiteLLM, Helicone |
| `traces.py` | Loader for the Qwen Bailian production traces |
| `plots.py` | Dependency-free SVG charts rebuilt from `docs/results/` tables (`benchmarks/make_figures.py`) |
| `entrypoints.py` | Console-command wrappers: `--version` and the missing-extra hint |
| `gateway/` | FastAPI gateway: backends, response cache, coalescing, metrics |

## Status

Release candidate for 1.0. [CHANGELOG.md](CHANGELOG.md) lists what is in it and its
known limits; [ROADMAP.md](ROADMAP.md) has what is next.

## License

MIT

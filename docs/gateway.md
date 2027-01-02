# The gateway, feature by feature

Unless a number here is marked as measured on real models, it comes from a stand-in model:
the gateway's own code ran, and the model's speed, price and quality were assumed.
[Every result and its kind](results/README.md).

`softmaxx-gateway` is a drop-in OpenAI-compatible endpoint you put in
front of vLLM, SGLang or any OpenAI-style API. Point your client's base URL at
it and it:

- answers repeated deterministic requests (temperature 0) from cache,
- can answer reworded questions ("I lost my card", "My card got lost") from a
  semantic cache that compares them by meaning, with any `/v1/embeddings` server:
  `--semantic-embeddings http://localhost:8001/v1 --semantic-embedding-model NAME`.
  Off by default. On [3,080 real customer questions and a real model](results/semantic-real.md)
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
- shows it all live at `/dashboard` ([guide](dashboard.md)).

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

`softmaxx-gateway --help` shows the flags most people need, `--help-all` every one.

## Overload protection

`--max-concurrency N` caps backend calls in flight and queues the rest in the
gateway, earliest deadline first. Clients set a budget per request with
`X-Softmaxx-Deadline-Ms` (or a default with `--slo-ms`); a request that
cannot get a slot in time, or arrives to a queue longer than `--max-queue`,
gets an OpenAI-style 429 with `Retry-After` instead of a slow timeout. Cache
hits skip the queue. `/stats` and `/metrics` report queue depth, wait time and
shed counts. Under 2x overload this keeps chat turns 100% inside their SLO
versus 4% with FIFO ([results](results/gateway-scheduling.md)).

Batch work runs in the gaps, on at most a quarter of the slots while people are chatting and
on all of them when nobody is. On a real model a batch that took every free slot made chat
wait 7 times as long for its first token ([results](results/batch-overload-real.md)).
`--batch-beside-chat` sets the share. Long documents go one at a time meanwhile: a second batch request
only starts if all their prompts stay within 2,048 tokens together (`--batch-chat-tokens`), because chat
waits while the server reads them ([results](results/batch-overload-real.md#long-documents)). If there are no gaps for 30 seconds it gets one slot, so that batches
finish on a gateway that stays overloaded; `--batch-min-slots` sets how many
([what that costs chat](results/batch-overload.md)).

A model server's own errors reach the client with their status and message, in
streams too ([errors.md](errors.md)). `--upstream-timeout` sets how
long a silent server is given: 600 seconds by default, as long as OpenAI's own client
waits. A plain reply is silent until it is complete, so a shorter limit cuts off long
answers. Lower it if you only stream and want a hung server noticed sooner.

For a gateway that only runs offline jobs, `--profile batch` keeps 128 lines in flight
instead of 16 and waits an hour for each. On a real vLLM that was nearly twice as fast
([results](results/profiles-real.md)). Leave it off where people chat through the same
model server.

For reasoning models, `--reasoning-control openai|vllm|llamacpp|deepseek` lets
Anthropic SDK clients set how much the model reasons
([docs](anthropic-api.md#how-much-the-model-reasons)).

For model servers that cannot read PDFs, `--read-pdfs` sends their text instead
([docs](anthropic-api.md#pdfs-for-servers-that-cannot-read-them)).

## Streaming

`stream: true` requests are served as server-sent events. Cache hits replay as
a chunk stream; misses are relayed from the upstream as they arrive, then
reassembled and offered to the cache, so streaming and plain clients share
entries. `/metrics` adds a time-to-first-token histogram per outcome
([results](results/gateway-streaming.md)). Concurrent identical misses
share one upstream stream: late joiners replay the chunks already sent and then
follow it live ([results](results/gateway-fanout.md)).

## Several model servers

`--upstream http://gpu0:8000/v1,http://gpu1:8000/v1` puts a
replica router in front of them. `--route cache_aware` (the default) sends each
prompt to the replica that already holds its prefix in KV cache and falls back
to least loaded when the fleet is imbalanced; `round_robin` and `least_loaded`
are there for comparison ([measured on real servers](results/routing-real.md),
[simulated](results/gateway-routing.md)). Start vLLM with
`--enable-prompt-tokens-details` and `/stats` shows what each server reused. Try it
without GPUs with `--upstream mock --mock-replicas 4`. A replica that fails
`--fail-threshold` calls in a row is ejected for `--eject-seconds` and failed
calls are retried on another replica (`--max-attempts`); if every try fails
the client gets an OpenAI-style 502 ([results](results/gateway-failover.md)).
`--hedge-quantile 0.95` copies a call that is still running after the p95
latency (scaled by `max_tokens`) to a second replica and keeps the first
answer, capped by `--hedge-budget` ([results](results/gateway-hedging.md)).
For a mixed fleet, `--route cost_slo --replica-prices 3,1,1` sends each call
to the cheapest replica whose learned latency bound meets its deadline
(`X-Softmaxx-Deadline-Ms` or `--slo-ms`) ([results](results/cost-routing.md)).

## Tenants

`--tenant-rps 50 --tenant-tpm 200000` gives each tenant (bearer
key or `X-Softmaxx-Tenant`) a request bucket and a per-minute token
budget; `--api-keys sk-a=alice,sk-b=bob` makes keys mandatory. Only backend
tokens are charged, so cached answers are free. Over-limit requests get a 429
with `Retry-After`, and per-tenant usage is on `/stats` and `/metrics`, which then need
`--metrics-token` or the key of a `--ledger-admins` tenant
([results](results/gateway-tenants.md)).
Without `--api-keys` a client that sends a bearer key and no `X-Softmaxx-Tenant` is called
`key-` and a short hash of the key, so that `/stats`, `/metrics` and the ledger do not show it.
To set limits, a dollar cap or ledger access for it, write either that name or the key itself.
A ledger written before this still has the keys as names; their past spend stays there.
Without `--api-keys` anyone can also make up names, so the gateway keeps the 10,000 tenants seen
last apart and adds the older ones up as `(others)`. The spend ledger keeps every name.
`--cache-scope tenant` keeps each tenant's cached answers private (no
cross-tenant hits or timing probes); `--cache-fair-share` evicts from the
tenant holding the most entries so a flood cannot flush everyone else
([results](results/gateway-cache-share.md)).

## Warm restarts

`--cache-snapshot /data/cache.jsonl` restores the response
cache (and the admission policy's learned priors) at startup, saves it every
`--snapshot-interval` seconds and on shutdown, so a deploy does not send every
hot prompt back to the GPUs (2.6x fewer backend calls and 6x lower p99 right
after a restart; [results](results/gateway-restart.md)). The semantic
cache is saved alongside, and so are the Responses API's stored conversations ([docs](responses-api.md#across-restarts)).
What the model cascade learned about its small model is kept too, so a server
that goes silent during a deploy does not hold requests until the timeout
([results](results/cascade-restart.md)).
Saves run off the event loop: writing 63 MB of caches delays open streams by
about 3 ms at p99 instead of over 500 ms ([results](results/snapshot-pause.md)).

## Several gateways

Behind a load balancer each gateway remembers only its own answers, so the same question is
paid for once per gateway. Give them a Redis or Valkey to share them
(`pip install 'redis>=5.2.1'`, or the `shared` extra; the Docker image has it):

    softmaxx-gateway --upstream http://gpu:8000/v1 --shared-cache redis://cache:6379/0

Four gateways then answer as much without the model as one does, 80% instead of 67% in our
test with a stand-in model ([results](results/shared-cache.md)). If Redis is down they go on
with their own memory.

- **Share only between gateways with the same model servers and settings.** An answer is
  found by the request alone, so two gateways whose `"model": "chat"` are different models
  would serve each other's answers. Give each group its own database number (`/0`, `/1`).
- Answers, prompts' hashes and tenant names (with `--cache-scope tenant`) are in that Redis.
  Keep it private and give it a password; put the address in `SOFTMAXX_SHARED_CACHE` to
  keep that out of the process list.
- Set `maxmemory` and `maxmemory-policy allkeys-lru` on it. Without a policy a full Redis
  takes no new answers. `--max-entries` and `--admission-threshold` are about each
  gateway's own memory.
- `Cache-Control: no-cache` replaces the shared answer, but a gateway that already has the
  old one in memory keeps it until it expires.
- Only answers to chat, messages, responses and completions are shared. Each gateway still
  has its own semantic, embedding and rerank caches, stored `/v1/responses` conversations,
  batches, rate limits and spend caps: with four gateways a tenant can use up to four times
  its limit, and `previous_response_id` needs a load balancer that keeps a client on one
  gateway.

## Zero-downtime deploys

On SIGTERM `/readyz` turns 503 while the gateway keeps
serving for `--drain-delay` seconds, then open streams get `--drain-timeout`
seconds before the snapshot is saved. A rolling restart of two gateways under
load drops 0 requests instead of 40 ([results, Kubernetes settings](results/rolling-restart.md)).

## Per-request freshness

Clients send `Cache-Control: no-cache`, `no-store` or
`max-age=N` (and `X-Softmaxx-TTL: N` to shorten an answer's life), and
hits carry an `Age` header. Freshness-sensitive callers can share a long-TTL
cache safely: max-age on 20% of traffic keeps 80% hits with no stale answers,
where a short global TTL drops to 52% ([results](results/cache-freshness.md)).

## Model cascade

`--cascade-small URL` puts a cheap model in front of
`--upstream` for requests with `"model": "auto"` whose answers can be checked. A
request with a JSON schema or tools is tried on the small model, and goes on to the
large one if the reply does not match the schema
([results](results/cascade-formats.md)). A Beta posterior per
`X-Softmaxx-Category` learns where the small attempt is worth its price, so hopeless
categories go straight to the large model. **Free text goes to the large model**,
because nothing can tell a bad small answer: how sure the small model is
[hardly beat random routing with two real models](results/cascade-real.md), and asking
it twice pays only if it costs less than about a sixth as much. If you
have graded your own small model and want it anyway, set `--cascade-min-logprob` by the
`small_logprob` percentiles in `/stats`; replies less sure than that go on to the large
model. With that bar, add `--cascade-stream-commit 16`
so streamed requests relay the small model live once its first 16 tokens look
confident instead of waiting for the whole reply
([results](results/cascade-streaming.md)). If the
small server is down or refuses a request, the large model answers; if it goes silent
for twice its usual reply time (`--cascade-patience`), the large model is started
beside it and the first good answer wins. A small model that got slower for good is
dropped once it needs over 3 times as long as the large one usually does
(`--cascade-max-slowdown`), also when it slows down little by little
or the large one gets faster
([results](results/cascade-outage.md)).

## Other APIs, usage and spend

**LangChain, LlamaIndex and the Vercel AI SDK**: a complete program for each, and the
settings they need for the cache to work ([clients.md](clients.md)).

**Anthropic clients too**: `POST /v1/messages` serves the Anthropic Messages API
(tools, images, streaming events) by translating to chat completions, so both
SDKs share one cache, one scheduler and one set of tenant keys. Message Batches
run in the idle capacity that live chat leaves
([anthropic-api.md](anthropic-api.md)).

**OpenAI Responses API**: `POST /v1/responses` works on any chat-completions
upstream, with streaming events, function tools and stored conversations
(`previous_response_id`), on the same shared cache
([responses-api.md](responses-api.md)).

**Raw prompts**: `POST /v1/completions` serves code autocomplete, base models and
evaluation tools with the same cache and scheduler. Each prompt of a list is cached
on its own ([completions-api.md](completions-api.md)).

**Sound**: recordings count by the second in quotes and routing, and spoken
answers are cached only while the client can still reply to them
([audio.md](audio.md)).

**Video**: clips count by length and frame size in quotes and routing, and a
conversation about a clip stays on the replica that has watched it
([video.md](video.md)).

**Honest usage**: replies served from cache report their prompt as
`cached_tokens` plus billed vs saved tokens (and dollars), so client-side cost
dashboards see the savings ([usage-accounting.md](usage-accounting.md)).

**Spend ledger**: `GET /v1/usage` shows each team's billed and saved dollars
per model and hour, and `--tenant-daily-dollars` caps backend spend per UTC day
while cache answers stay free: at 70% repeats a $0.02 cap answers 27x more
requests ([docs](usage-accounting.md#spend-ledger-and-daily-dollar-caps)).

## Docker

`docker build -t softmaxx . && docker run -p 8080:8080 -e SOFTMAXX_UPSTREAM=http://host:8000/v1 softmaxx`

The image does not run as root (user 10001) and works on a read-only disk. It can write
only to `/data`, which is also its working directory: mount a volume there and add
`softmaxx-gateway --host 0.0.0.0 --cache-snapshot cache.jsonl` to keep the cache across
restarts. A folder of your own mounted there has to be writable for that user.

## Try it in 30 seconds

No GPU or server needed: `softmaxx-demo` sends a
support-bot workload through a local gateway and prints what it saved
(79% of 200 requests never reach the model). The full
stack with Prometheus is one command:
`docker compose -f examples/docker-compose.yml up --build`. See
[quickstart.md](quickstart.md).

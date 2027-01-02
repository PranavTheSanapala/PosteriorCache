# Every result, and what kind it is

Four kinds, from most to least like your own servers:

- **Real model**: the gateway in front of real model servers, or replaying answers real
  models gave.
- **Production trace**: the simulator, on requests real users sent. The GPU is a formula.
- **Stand-in model**: the gateway's own code ran, with a stand-in for the model or none at
  all, often in virtual time. The model's speed, price and quality are assumed.
- **Simulated**: the simulator, on made-up requests. It compares policies, not hardware.

Results that went against us are listed like the others.

## Real model

Small Qwen3 models on CPUs. No GPU yet ([how to run one](../gpu-benchmark.md)).

| Result | What came out |
|---|---|
| [The gateway in front of vLLM](real-model.md) | At 60% repeats 1.45x requests per second and first token 40% sooner; with none, no clear change |
| [Routing over two vLLM servers](routing-real.md) | Prompt tokens reused 44% to 70%, 47% more requests per second; nothing if every server can cache every prompt |
| [The semantic cache on real questions](semantic-real.md) | By meaning it saves 12% of calls with 2.8% of the served answers wrong, or 36% with 4.4%; by spelling 4.5% with 4.5% |
| [Batch jobs and the timeout](profiles-real.md) | 128 lines in flight instead of 16: 1.9x the speed. With the old 120 s timeout, 56 of 128 long answers were lost |
| [Batches next to live chat](batch-overload-real.md) | At half load a batch of long prompts made the gateway refuse 42% of chat; 9% since batches keep to a quarter of the slots, at half the batch speed. With 1,500-word documents 30% was refused, and 16% since they run one at a time. Under overload a batch's one slot of 8 costs chat about 14 points |
| [The model cascade](cascade-real.md) | 2 to 4 points better than random routing at a 10x price gap, mostly worse at 3x: the small model does not know when it is wrong |

## Production trace

| Result | What came out |
|---|---|
| [Alibaba's Qwen chat trace](../simulator.md#replaying-a-real-production-trace) | Admission by session lifts prefix-cache hits from 20.3% to 25.0% with the same memory. GPU busy time barely moves |

## Stand-in model

| Result | What came out |
|---|---|
| [Gateway load test](../../README.md#gateway-load-test) | Admission by reuse: 30% fewer model calls than no cache, 12% fewer than LRU |
| [Streaming through the cache](gateway-streaming.md) | 2.6x requests per second, 63% fewer model calls on FAQ traffic |
| [Bursts of identical streams](gateway-fanout.md) | 16 streams share one model call; 3.1x requests per second |
| [Joining a call that is still queued](queued-joins.md) | Chat in its deadline 36% to 100%, in the best case for it |
| [Deadline scheduling at 2x overload](gateway-scheduling.md) | Chat in its deadline 4% to 100% |
| [Batch work in the gaps of chat](batch-priority.md) | Server busy 22% to 84% with 99.9% of chat in its deadline |
| [Batch API next to live chat](batch-api.md) | Chat 100% in its deadline, against 26-47% with a client-side loop |
| [Batches while overloaded](batch-overload.md) | 440 lines done instead of 16 in 15 minutes, for 4.7 points less chat served |
| [Batches across restarts](batch-restart.md) | 2,032 model calls instead of 5,040 over three restarts |
| [Routing over four replicas](gateway-routing.md) | Prompt work halved, 35% more requests per second; [real servers](routing-real.md) agree on the direction |
| [Failover when a replica hangs](gateway-failover.md) | Success 87.5% to 100% |
| [An hour of failing servers and impatient clients](soak.md) | 270,293 requests: none stuck, mixed up or left over. Memory still rose about 5 MB an hour. With tenants, cascade, semantic cache and PDFs on, 101,766 in half an hour, also clean, and 28 MB an hour, nearly half of it a table that was still filling. Once every table is full a plain gateway levels off; with the semantic cache on it kept rising, not by a leak but by holes its vectors left in the heap: 11.8 MB an hour at 100 requests a second, 0.0 since they are kept together. It found nine bugs first |
| [Hedged requests](gateway-hedging.md) | p99 slowdown 10x to 2.6x for 3.4% more calls |
| [Price against deadline over a mixed fleet](cost-routing.md) | 19 to 50% cheaper than least-loaded with 98.8% or more in their deadline |
| [Rate limits and a noisy tenant](gateway-tenants.md) | The quiet tenant's median wait 2.2 s to 41 ms |
| [One cache for many tenants](gateway-cache-share.md) | Fair eviction lifts quiet tenants' hits 54% to 80%; private caches cost 12 to 14 points |
| [One cache for several gateways](shared-cache.md) | Four gateways with a shared Redis call the model 39% less than four without, as little as one gateway does; a hit from Redis takes 0.3 ms longer |
| [Embedding cache](embedding-cache.md) | Caching each text: 5.4x less model work. Caching whole requests: 0.6% |
| [Rerank cache](rerank-cache.md) | 17% of the model work, against 37% for whole requests; 86% when 4 of 5 queries are new |
| [Freshness per request](cache-freshness.md) | 80% hits and no stale answers, against 52% with a short lifetime for all |
| [Abandoned streams](orphan-streams.md) | Cancelling them saves 18% of generated chunks and costs 1.8 points of hits; keeping likely repeats gets both, only if traffic is tagged |
| [Restart with a warm cache](gateway-restart.md) | 2.6x fewer model calls right after a restart |
| [Rolling restarts](rolling-restart.md) | 0 failed requests instead of 40, if the drain outlasts the load balancer's probe |
| [Saving caches without stalling streams](snapshot-pause.md) | p99 token delay during a save 730 ms to 3 ms |
| [Keeping daily caps through a crash](ledger-journal.md) | Saving spend every few seconds: with a month of history, tokens at worst 5.5 ms late instead of 1,074 ms |
| [Keeping the spend ledger small](ledger-history.md) | After a year, 3.5 s of a restart instead of 24 s |
| [The cascade if the small model knew when it is wrong](model-cascade.md) | 42% of the large model's cost at full quality. [Real models do not know](cascade-real.md), and most of it disappears |
| [Streaming through the cascade](cascade-streaming.md) | First token in 23 ms instead of 251 ms at 99.9% quality, on the same assumption |
| [Checking the small model's JSON](cascade-formats.md) | Every JSON answer matches its schema, for 39% of the cost at a 10x price gap |
| [The cascade when its small server is down](cascade-outage.md) | 100% answered; median 2 s instead of a 120 s timeout |
| [The cascade across a restart](cascade-restart.md) | Remembering usual reply times: median 2 s instead of 122 s if the small server is silent |
| [A learned threshold for the semantic cache](verified-semantic-cache.md) | **Withdrawn.** Looked good on made-up questions, served nothing on real ones |
| [A judge model for that threshold](semantic-judges.md) | **Withdrawn** with it |

## Simulated

[The simulator's own tables](../simulator.md) and [a report with figures](../report.md) cover
more than these.

| Result | What came out |
|---|---|
| [Eviction policies](policy-sweep.md) | LFU beats LRU on independent requests; admission helps LRU most |
| [Eviction by expected reuse](posterior-eviction.md) | As good as LFU while popularity is stable, better when it drifts (42.6% against 30.3%) |
| [Policies on chat sessions](session-policy-sweep.md) | Admission by session: hits 48% to 60%. LFU, best above, loses 23 points to LRU here |
| [Shortest job first and deadlines](sjf-slo-scheduling.md) | Ordering by cached prefix: 94 to 95% in their deadline, against 72% first come first served |
| [Separate prefill and decode servers](pd-disaggregation.md) | 1.6x goodput in overload; no better below it |
| [Autoscaling over a day](autoscaling.md) | 23% fewer GPU-hours; needs forecasting once a cold start takes 120 s |
| [Speculative decoding](speculative-decoding.md) | 2x at batch 1, a loss past a batch of about 64 with short prompts |
| [Draft length learned per batch](adaptive-speculation.md) | Matches or beats the best fixed length at every load, by 2% under overload |
| [Draft length per request](per-request-speculation.md) | Median time per token 14% lower under load, but creative requests 35% slower and no more throughput |

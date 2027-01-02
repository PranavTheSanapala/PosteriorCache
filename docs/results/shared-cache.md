# One cache for several gateways

One gateway is one process, so a busy service runs several behind a load balancer. Each
used to remember only the answers it had fetched itself, and the same question was paid
for once per gateway. `--shared-cache redis://host:6379/0` lets them share.

**Stand-in model.** The gateways are real `softmaxx-gateway` processes and the Redis is a
real one (7.0.15), all on one 4-core machine. The questions are made up: 4,000 requests at
temperature 0 over 2,000 questions, Zipf-skewed (s = 1.1), sent to the gateways in turn.
Mean of three seeds, with the range.

| Gateways | Cache | Model calls | Answered without the model |
|---|---|---|---|
| 1 | own | 786 (777-801) | 80.3% |
| 2 | own | 1,045 (1,029-1,068) | 73.9% |
| 2 | shared | 791 (781-806) | 80.2% |
| 4 | own | 1,313 (1,295-1,326) | 67.2% |
| 4 | shared | 796 (783-808) | 80.1% |

Four gateways that share do as well as one, and call the model 39% less than four that do
not. How much that is for you depends on how often your questions repeat: with no repeats
it is nothing, and with a few questions asked all day each gateway soon knows them anyway.

The few calls left over one gateway's 786 are questions that reached two gateways at the
same moment. Joining a call that is under way still works only inside one gateway.

## What it costs

One question at a time, 500 of them, timed at the client:

| Hit | Median | p99 |
|---|---|---|
| from Redis | 1.16 ms | 2.05 ms |
| from the gateway's memory | 0.86 ms | 1.77 ms |

So about 0.3 ms with Redis on the same machine; over a network, add its round trip. Each
answer comes from Redis once per gateway and from memory after that. A request that hits
nothing pays the same trip before it goes to the model.

## When Redis fails

Killed half way through a run over four gateways: 4,000 of 4,000 requests answered, with
1,075 model calls instead of about 800. A gateway waits for Redis at most half a second,
then leaves it alone for five seconds and lets one request try again. `/stats`, `/metrics`
(`softmaxx_shared_cache_up`) and the dashboard say when it is out.

## Run it

`python benchmarks/shared_cache.py` (needs `redis-server`; about two minutes).

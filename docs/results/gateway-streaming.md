# Streaming through the gateway

Most chat clients send `stream: true`, so a cache that only serves plain JSON
misses most real traffic. The gateway now speaks server-sent events end to end:

- **Hits replay as a stream.** A cached response is split into word-sized
  `chat.completion.chunk` deltas plus a final usage chunk.
- **Misses are relayed and reassembled.** Upstream chunks are forwarded as they
  arrive; `StreamAccumulator` rebuilds the complete response, and only a stream
  that reached a `finish_reason` is offered to the cache. `stream` is not part of
  the cache key, so streaming and non-streaming clients share entries. Fields
  that only some servers send, such as `reasoning_content`, are kept both ways.
- **Scheduling still works.** The scheduler slot is taken before the first byte,
  so overload is still a clean 429, and it is held until the stream ends.
- **TTFT is measured.** `/metrics` exports `posteriorcache_ttft_seconds` per
  outcome and `posteriorcache_streams_total{state="started|aborted"}`.

## Benchmark

`python benchmarks/gateway_stream.py` (about 10 s) starts the real gateway with
uvicorn and a mock backend paced by the cost model, then drives it with
`posteriorcache-loadgen`'s streaming client, the same code used against vLLM.
240 requests at temperature 0, drawn Zipf(1.1) from 80 shared-prefix prompts
(58 distinct ones occur), 16 concurrent clients, 8 upstream slots.

| policy | backend calls | hit rate | p50 TTFT | p99 TTFT | mean E2E | req/s | failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| no cache | 240 | 0% | 893 | 984 | 1336 | 11.7 | 0 |
| LRU response cache | 82 | 66% | 136 | 994 | 498 | 30.3 | 0 |
| posterior admission (p>=0.3) | 82 | 66% | 98 | 1004 | 471 | 31.1 | 0 |

Latencies are simulated milliseconds (wall time divided by the mock's 0.25 time
scale); p50 TTFT for the cached runs moves by about ±40 ms between runs because
HTTP overhead is a visible share of a hit's time.

## Takeaways

- Streaming clients now get the cache: **2.6x throughput, 7x lower median TTFT
  and 63% fewer GPU calls** on this skewed mix, with zero failed streams.
- p99 TTFT is unchanged: the tail is first-time prompts, which still pay prefill.
  Prefix caching upstream, not the response cache, is what moves that tail.
- Posterior admission matches LRU here because the cache never fills; it pays
  off under memory pressure (see [policy sweep](policy-sweep.md)).
- 82 backend calls for 58 distinct prompts: 24 calls were concurrent duplicate
  misses. Streamed requests are not coalesced yet; fanning one upstream stream
  out to every identical waiter is the next fix.

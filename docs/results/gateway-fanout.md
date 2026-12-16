# Stream fan-out for concurrent identical misses

`python benchmarks/gateway_fanout.py` (~15 s). The real gateway (uvicorn, mock
backend paced by the 7B cost model, 8 upstream slots) is driven by
`posteriorcache-loadgen`'s streaming client at concurrency 32. Traffic is 12
temperature-0 prompts, each sent as a burst of 16 identical `stream: true`
requests, the shape of a trending question, a shared agent template or a
client retry storm. Latencies are in simulated milliseconds.

| policy | backend calls | hits | coalesced | p50 TTFT | p99 TTFT | mean E2E | req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| no cache | 192 | 0 | 0 | 2209 | 2473 | 2562 | 11.6 |
| response cache | 192 | 0 | 0 | 2209 | 2407 | 2547 | 11.7 |
| response cache + stream fan-out | 12 | 0 | 180 | 377 | 525 | 858 | 35.8 |

## Takeaways

- A response cache alone does nothing for a burst: every copy arrives before
  the first answer has finished, so all 192 requests miss and queue for the 8
  upstream slots.
- Fanning one upstream stream out to every identical waiter cuts backend calls
  16x (192 to 12), p50 TTFT 5.9x and raises throughput 3.1x. Waiters that join
  late replay the chunks already sent, then follow the live stream, so they
  see the same first token time as the leader plus their own queueing.
- Coalescing works across modes: a plain request joining a streamed miss gets
  the reassembled response, and a streamed request joining a plain in-flight
  call gets its result replayed as chunks.
- The upstream stream belongs to the gateway, not to the first client: if
  that client disconnects, the other waiters keep receiving and the finished
  response is still cached. A failed or truncated stream is not cached, and
  every waiter sees the error.

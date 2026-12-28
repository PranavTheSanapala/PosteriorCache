# Cache-aware routing across replicas

`python benchmarks/gateway_routing.py` (~15 s). The real gateway (uvicorn) sits
in front of 4 mock replicas paced by the 7B cost model. Each replica serves at
most 4 requests at once and keeps its own LRU KV prefix cache of 1500
64-character blocks, room for about 5 of the 16 system prompts. Traffic is 320
unique streamed prompts at concurrency 24, each a ~3000-word system prompt (one
of 16, the RAG / agent-template shape) plus a 64-word question, so the
gateway's response cache never hits and only routing changes the outcome.
Latencies are in simulated milliseconds.

| routing | prefill tokens | prefix reuse | requests per replica | p50 TTFT | p99 TTFT | req/s |
|---|---:|---:|---|---:|---:|---:|
| round_robin | 1,358,979 | 23% | 80/80/80/80 | 909 | 1730 | 19.1 |
| least_loaded | 1,257,011 | 28% | 79/80/84/77 | 888 | 1645 | 20.6 |
| cache_aware | 640,515 | 64% | 77/82/78/83 | 581 | 1249 | 25.7 |

## Takeaways

- Prompt-blind balancing wastes the fleet's KV memory: every replica sees all
  16 prefixes, so each LRU cache thrashes and only about a quarter of prompt
  tokens are reused.
- `cache_aware` partitions prefixes across replicas, so each replica's cache
  holds the prompts it actually gets: reuse 23% to 64%, prefill work cut in
  half, p50 TTFT 36% lower, p99 28% lower and 35% more requests per second on
  the same hardware.
- Load stays even (77 to 83 requests per replica) because the router falls
  back to least loaded when a prefix is new or the in-flight gap passes the
  balance thresholds, so a hot prefix cannot pile onto one replica.
- The router's view of each replica's cache is approximate (it records what
  it sent, with its own LRU bound), the same trade-off the SGLang router makes
  to avoid querying servers on the request path.

Measured again on two real vLLM servers: [routing-real.md](routing-real.md).

Run it yourself against real servers with
`softmaxx-gateway --upstream http://gpu0:8000/v1,http://gpu1:8000/v1 --route cache_aware`;
`/stats` and `/metrics` show affinity vs. balanced routes and per-replica counts.

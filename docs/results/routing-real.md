# Cache-aware routing over two real servers

Two vLLM 0.19.1 servers with Qwen3-0.6B behind one gateway, measured on Dec 28, 2026.
Every prompt is new, so the gateway's own cache answers nothing. Each starts with one of
12 system prompts of about 1,050 tokens, together more than one server's prefix cache
holds (8,192 tokens) and less than two do. The servers say how much of each prompt they
had cached; nothing here is our estimate.

| routing | prompt tokens reused | TTFT p50 (ms) | TTFT p99 (ms) | req/s |
| --- | --- | --- | --- | --- |
| round_robin | 44% (43% to 48%) | 1,877 (1,825 to 1,990) | 5,301 (5,168 to 5,902) | 1.33 (1.28 to 1.39) |
| least_loaded | 46% (43% to 51%) | 2,075 (1,868 to 2,272) | 5,361 (5,110 to 5,647) | 1.36 (1.32 to 1.56) |
| cache_aware | 70% (65% to 72%) | 1,158 (484 to 1,312) | 5,804 (4,045 to 5,819) | 1.96 (1.73 to 2.04) |

Median of three rounds of 60 requests, 6 at a time, and the lowest and highest round.

## What this shows

- **Sending a prompt where its start is already cached raises reuse from 44% to 70%** of
  prompt tokens, and requests per second by about 47% over round robin. The slowest
  cache-aware round beat the fastest round of either other policy on both.
- The median time to first token fell by 38%. The 99th percentile did not improve,
  probably because it is set by the first request for each system prompt, which nobody
  has cached yet.
- The [simulated comparison](gateway-routing.md) promised more reuse gained (23% to 64%)
  and less throughput (+35%). It has four servers and a tighter cache, so the two are not
  the same experiment, but the direction holds on real servers.

## When it does not matter

With 4 system prompts, everything fits in each server's cache, and any policy finds it:

| routing | prompt tokens reused | TTFT p50 (ms) | TTFT p99 (ms) | req/s |
| --- | --- | --- | --- | --- |
| round_robin | 81% (80% to 81%) | 491 (458 to 503) | 5,295 (4,837 to 5,598) | 2.45 (2.27 to 2.54) |
| least_loaded | 81% (80% to 81%) | 547 (515 to 719) | 5,095 (3,847 to 5,540) | 2.44 (2.36 to 2.58) |
| cache_aware | 82% (82% to 87%) | 541 (435 to 575) | 3,729 (3,698 to 3,968) | 2.52 (2.46 to 2.82) |

Throughput and the median wait are the same within the noise. The 99th percentile is
better than round robin's in every round, which fits reading each system prompt once
instead of once per server; against least loaded the ranges overlap. If your application
has one system prompt, routing will not speed it up.

## The router's own estimate

The router remembers which prompts it sent where. It expected 73% to 76% reuse with 12
system prompts, and the servers reported 65% to 72%: **it is 4 to 8 points too
hopeful**. We have not measured why. Two likely reasons: vLLM reuses whole blocks only
(128 tokens on a CPU), and the router counts a prompt as cached once it is sent, while
the server is still reading it. It picks servers well enough all the same.

`/stats` shows both numbers for each server (`cached_tokens`, `expected_cached_tokens`),
and `/metrics` has `softmaxx_replica_cached_tokens_total`. If the servers' number falls
far below the expected one, their cache is smaller than the traffic needs, or one was
restarted. **vLLM only reports it when started with `--enable-prompt-tokens-details`**.
Even then it leaves the field out for a prompt it had nothing of, so the gateway shows
`null` until the first report.

## Limits

- A 0.6B model with one CPU core per server, about 650 prompt tokens a second. A GPU
  reads prompts far faster and holds a far larger cache. The reuse
  figures depend on the ratio of cache to prompts, the times on the hardware.
- Answers are 8 tokens long, to measure reading prompts. With long answers the same
  savings are a smaller part of the total.
- Two servers, and system prompts that are equally popular.

## All rounds

The servers' answers and vLLM's own `/metrics` counters are two separate reports, and
agree in every round.

12 system prompts:

| round | routing | reuse, reported by the servers | reuse, vLLM's /metrics | reuse the router expected | requests per server | TTFT p50 (ms) | TTFT p99 (ms) | req/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | round_robin | 44% | 44% |  | 30/30 | 1,825 | 5,168 | 1.39 |
| 1 | least_loaded | 51% | 51% |  | 29/31 | 1,868 | 5,361 | 1.56 |
| 1 | cache_aware | 70% | 70% | 75% | 28/32 | 1,158 | 4,045 | 2.04 |
| 2 | least_loaded | 43% | 43% |  | 28/32 | 2,075 | 5,110 | 1.32 |
| 2 | cache_aware | 72% | 72% | 76% | 32/28 | 484 | 5,819 | 1.96 |
| 2 | round_robin | 43% | 43% |  | 30/30 | 1,990 | 5,301 | 1.28 |
| 3 | cache_aware | 65% | 65% | 73% | 29/31 | 1,312 | 5,804 | 1.73 |
| 3 | round_robin | 48% | 48% |  | 30/30 | 1,877 | 5,902 | 1.33 |
| 3 | least_loaded | 46% | 46% |  | 30/30 | 2,272 | 5,647 | 1.36 |

4 system prompts:

| round | routing | reuse, reported by the servers | reuse, vLLM's /metrics | reuse the router expected | requests per server | TTFT p50 (ms) | TTFT p99 (ms) | req/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | round_robin | 80% | 80% |  | 30/30 | 458 | 4,837 | 2.27 |
| 1 | least_loaded | 80% | 80% |  | 30/30 | 719 | 3,847 | 2.36 |
| 1 | cache_aware | 82% | 82% | 86% | 31/29 | 575 | 3,729 | 2.46 |
| 2 | least_loaded | 81% | 81% |  | 30/30 | 547 | 5,540 | 2.44 |
| 2 | cache_aware | 82% | 82% | 86% | 28/32 | 541 | 3,968 | 2.52 |
| 2 | round_robin | 81% | 81% |  | 30/30 | 491 | 5,598 | 2.45 |
| 3 | cache_aware | 87% | 87% | 91% | 32/28 | 435 | 3,698 | 2.82 |
| 3 | round_robin | 81% | 81% |  | 30/30 | 503 | 5,295 | 2.54 |
| 3 | least_loaded | 81% | 81% |  | 30/30 | 515 | 5,095 | 2.58 |

## Run it again

On four cores: one for each server, one for the gateway and the client.

```bash
for i in 0 1; do
  docker run -d --network host --shm-size 2g --cpuset-cpus $i -e VLLM_CPU_OMP_THREADS_BIND=$i \
    -e VLLM_CPU_KVCACHE_SPACE=1 -e VLLM_SERVER_DEV_MODE=1 vllm/vllm-openai-cpu:v0.19.1-x86_64 \
    --model Qwen/Qwen3-0.6B --served-model-name qwen --port 800$i --max-model-len 4096 \
    --max-num-seqs 8 --enforce-eager --enable-prompt-tokens-details --num-gpu-blocks-override 64
done
taskset -c 3 python benchmarks/routing_real.py http://localhost:8000 http://localhost:8001
taskset -c 3 python benchmarks/routing_real.py http://localhost:8000 http://localhost:8001 --prefixes 4
```

`VLLM_SERVER_DEV_MODE` lets the benchmark empty the prefix caches between runs. Do not
use it in production.

# The simulator, and what it says

A pure-Python model of an LLM server (batching, prefix caches, GPU memory, cost) that
needs no GPU. The caching and scheduling policies were compared here first.

**Every number on this page is simulated**, with a formula for a 7B model on one
A100-class GPU at $2 an hour. They compare policies with each other and do not predict
real speeds. One section, [the production trace](#replaying-a-real-production-trace),
replays requests real users sent on that simulated GPU; the others make theirs up. For
measurements see the results marked [real model](results/README.md#real-model). To fit the
formula to your own GPU, see [calibration.md](calibration.md).

`util %` is GPU busy time; `busy $/1M tok` is the cost if you only paid while the GPU
computes, which is what a policy saves once you right-size the fleet. `softmaxx-bench`
now compares more policies than the tables below show.

[More sweeps, with figures](report.md)

![Prefix-cache hit rate by policy](figures/cache-policies.svg)

## Independent requests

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

## Multi-turn chat sessions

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

## Posterior admission with one-off traffic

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

## Longest-prefix-match scheduling under overload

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

## GPU memory pressure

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

## Chunked prefill: trading first-token latency for smooth decoding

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

## Noisy neighbours: tenant-fair caching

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

## Replaying a real production trace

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

## Offloading the prefix cache to CPU memory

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

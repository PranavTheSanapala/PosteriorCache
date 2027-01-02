# Batch priority: offline work in the gaps of interactive traffic

`python benchmarks/batch_priority.py` (under 1 s, virtual time). One
continuous-batching backend with 16 slots decodes at 10 ms/token, 5% slower
per extra call in the batch. Interactive chat arrives Poisson with 32/64/128
output tokens and a 3 s end-to-end SLO. An offline job (evals, bulk
summarisation) keeps 32 requests of 256 tokens outstanding for the whole
5-minute run, the way a batch runner does. Interactive numbers exclude a
20 s warm-up.

| chat req/s | setup | chat in SLO | chat p50 (ms) | chat p99 (ms) | batch jobs done | slot util |
|---|---|---|---|---|---|---|
| 4 | chat only | 100.0% | 736 | 1728 | 0 | 22% |
| 4 | shared FIFO | 0.0% | 10110 | 12336 | 736 | 99% |
| 4 | priority r=0 | 92.3% | 1589 | 3739 | 725 | 99% |
| 4 | priority r=2 | 98.6% | 1120 | 3054 | 702 | 93% |
| 4 | priority r=4 | 99.9% | 1056 | 2560 | 650 | 84% |
| 8 | chat only | 100.0% | 896 | 2176 | 0 | 52% |
| 8 | shared FIFO | 0.0% | 22008 | 25080 | 429 | 100% |
| 8 | priority r=0 | 88.4% | 1831 | 3977 | 377 | 100% |
| 8 | priority r=2 | 94.5% | 1390 | 3668 | 373 | 97% |
| 8 | priority r=4 | 97.9% | 1158 | 3159 | 342 | 91% |

- Chat alone leaves the backend 78% idle at 4 req/s. That idle time is
  what an offline job can use for free.
- Sending the batch job through the same first-come-first-served queue
  (a bare vLLM endpoint) fills the GPU but wrecks chat: every turn waits
  behind ~32 long summaries, p50 latency goes from 0.7 s to 10 s and no
  turn meets its SLO.
- `X-Softmaxx-Priority: batch` puts batch work in its own queue that
  only drains when no chat request waits. With no reserved slots (r=0) a chat
  turn still has to wait for a 256-token batch call to finish, so 8-12% miss.
- Reserving slots that batch work may never take (`--batch-reserve 4`)
  gives an arriving chat turn a free slot at once: 99.9% in SLO at 4 req/s
  while the backend runs at 84% instead of 22%, finishing 88% of the batch
  work FIFO would have. At 8 req/s it keeps 97.9% in SLO for 80%.
- The remaining chat slowdown (p50 736 to 1056 ms) is the bigger decode
  batch, not queueing. A larger reserve trades batch throughput for it.

Use it from any OpenAI client by adding the header to offline requests:

```bash
softmaxx-gateway --max-concurrency 32 --batch-reserve 8 --upstream http://vllm:8000
curl localhost:8080/v1/chat/completions -H 'X-Softmaxx-Priority: batch' -d @job.json
```

The gateway now also limits batch work to a quarter of the slots while people chat, because on
[a real model](batch-overload-real.md) filling the free ones cost chat far more than here. The table
above was made without that limit. While chat waits all the time, batch requests get [one slot after 30 s](batch-overload.md).

Batch requests get no default deadline (`--slo-ms` applies to interactive
traffic only), are not shed unless `--max-batch-queue` is set, and with
`--route cost_slo` go to the cheapest replica since they carry no deadline.
`/metrics` exports `softmaxx_priority_requests_total`,
`softmaxx_batch_active` and `softmaxx_batch_queue_depth`.

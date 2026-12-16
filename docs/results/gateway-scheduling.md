# Deadline scheduling in the live gateway

`python benchmarks/gateway_overload.py` (about 12 s). The mock backend has 4
slots and a FIFO queue, like one GPU server. Traffic is 70% interactive chat
(100-token prompt, 32 output tokens, 4 s deadline) and 30% batch
summarisation (2,000-token prompt, 256 output tokens, 60 s deadline), sent
with `temperature > 0` so nothing is served from cache. Each request carries
its budget in `X-PosteriorCache-Deadline-Ms`; "in SLO" means the end-to-end
latency met it. Latencies are the cost model's, scaled by 0.02 to run fast.

| load | policy | interactive in SLO | interactive shed | batch in SLO | batch shed | goodput |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3x | fifo | 16% | 0% | 100% | 0% | 40% |
| 1.3x | edf+shed | 100% | 0% | 100% | 0% | 100% |
| 2.0x | fifo | 4% | 0% | 85% | 0% | 27% |
| 2.0x | edf+shed | 100% | 0% | 72% | 9% | 92% |

- `fifo` is the gateway with no scheduler: requests pile up in the backend's
  own queue, so a 0.3 s chat turn waits behind 2.4 s summaries and misses its
  4 s budget 84% of the time even at 1.3x load.
- `edf+shed` (`--max-concurrency 4`) holds the queue in the gateway, releases
  the earliest deadline first, and sheds a request whose deadline passed
  before it got a slot with a fast 429. Interactive traffic stays at 100%
  in SLO at both loads, and total goodput rises 2.5x (1.3x load) and 3.4x
  (2x load).
- The cost is paid by the loose-deadline class: at 2x load 9% of batch jobs
  are shed instead of finishing late, which is the right trade when the
  client can retry (`Retry-After: 1`).
- This matches the simulator's result for SLO-EDF ([sjf-slo-scheduling.md](sjf-slo-scheduling.md)),
  now enforced in front of a real OpenAI-compatible endpoint. Cache hits
  never enter the queue, so caching and scheduling compound.
- Timing is wall-clock, so the numbers move by a point or two between runs.

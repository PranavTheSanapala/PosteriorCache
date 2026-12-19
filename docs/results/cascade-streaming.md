# Streaming through the model cascade

2000 streamed requests, mix {'faq': 0.4, 'chat': 0.3, 'code': 0.2, 'math': 0.1}, small-model quality {'faq': 0.95, 'chat': 0.75, 'code': 0.3, 'math': 0.05}, small price 20% of large. Posterior cascade unless noted; `commit N` relays the small stream once its first N tokens average a logprob of at least -1.0.

| setup | TTFT p50 ms | TTFT p99 ms | E2E p50 ms | E2E p99 ms | cost | quality | small tried | cut off early |
|---|---|---|---|---|---|---|---|---|
| large only | 27 | 45 | 1205 | 2101 | 100.0% | 100.0% | 0.0% | 0.0% |
| buffered (judge whole reply) | 251 | 474 | 354 | 2502 | 50.5% | 100.0% | 91.4% | 0.0% |
| commit 4 | 16 | 62 | 355 | 2082 | 50.4% | 98.6% | 92.4% | 26.2% |
| commit 8 | 23 | 70 | 360 | 2082 | 50.8% | 99.9% | 91.1% | 25.6% |
| commit 16 | 37 | 84 | 354 | 2101 | 49.1% | 100.0% | 91.6% | 24.1% |
| commit 32 | 65 | 113 | 354 | 2119 | 49.0% | 100.0% | 91.4% | 23.5% |

## Takeaways

- Buffering a small attempt until it can be judged whole makes streamed TTFT *worse* than the large model alone (p50 251 ms vs 27 ms): the client waits for the entire small reply.
- Early commit at 8 tokens restores a first token in 23 ms p50 (11x faster than buffered, on par with the large model) at the same ~50% of large-model cost, and loses 0.1 pts of quality from judging a prefix instead of the whole reply. At 4 tokens the prefix is noisy enough to let 1.4% bad answers through; at 16+ no loss here.
- Hopeless small attempts are cut off after N tokens instead of decoding to the end (about a quarter of requests), which removes the small reply's decode time from escalated requests: E2E p99 2502 ms buffered vs 2082 ms.
- Caveat: logprob noise is synthetic and token-independent. Real early tokens can be less predictive than late ones (see research notes), so N should be tuned on real traffic; `--cascade-stream-commit 16` is a conservative default.

Reproduce: `python benchmarks/cascade_stream.py` (~4 s).

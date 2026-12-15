# Session cache policy sweep

300 multi-turn chat sessions (mean 6 turns, 8.2 s think time, 8 Zipf-popular 512-token system prompts) mixed with one-shot API calls (~1K-token bodies) that never return; radix-tree KV cache. Posterior admission is keyed by session with the traffic class as its prior. Cells: cache hit % of prompt tokens / p99 TTFT (ms).

| chat sessions/s | API % of requests | cache (tokens) | LRU | LFU | Depth-GDS | LRU+posterior | LRU+posterior+shared |
|---|---|---|---|---|---|---|---|
| 0.3 | 0 | 8,192 | 50.3 / 617 | 49.1 / 593 | 50.2 / 599 | 50.3 / 617 | 50.3 / 617 |
| 0.3 | 0 | 32,768 | 92.2 / 96 | 69.2 / 337 | 92.3 / 96 | 92.2 / 96 | 92.2 / 96 |
| 0.3 | 50 | 8,192 | 23.8 / 934 | 24.5 / 935 | 23.8 / 968 | 25.0 / 969 | 27.6 / 940 |
| 0.3 | 50 | 32,768 | 48.1 / 612 | 49.8 / 531 | 47.9 / 581 | 52.4 / 516 | 59.8 / 452 |
| 0.6 | 0 | 8,192 | 41.0 / 778 | 41.1 / 772 | 40.9 / 769 | 41.0 / 778 | 41.0 / 778 |
| 0.6 | 0 | 32,768 | 82.8 / 451 | 69.0 / 383 | 82.0 / 437 | 82.8 / 451 | 82.8 / 451 |
| 0.6 | 50 | 8,192 | 27.0 / 101,035 | 27.1 / 101,597 | 27.0 / 101,485 | 20.1 / 128,669 | 21.1 / 127,237 |
| 0.6 | 50 | 32,768 | 41.6 / 40,487 | 41.6 / 42,363 | 41.4 / 40,955 | 40.7 / 34,432 | 48.6 / 24,760 |

Regenerate: `python benchmarks/session_policy_sweep.py > docs/results/session-policy-sweep.md`
(~30 s; findings below are hand-written, re-add them after regenerating).

## Findings

- **Token-level LFU loses badly once the cache is big enough to matter**: 92.2% to
  69.2% hits on chat-only traffic at 32K tokens. Access counts reward long-lived
  system-prompt branches and old conversations; recency tracks which sessions are
  still live. This repeats the whole-prefix result and Liu et al.'s claim at token
  level.
- **Depth-aware Greedy-Dual stays within ±1 point of LRU**, as in the first sweep.
- **Posterior admission does nothing on chat-only traffic** (every session's
  posterior clears the bar), so it costs nothing when there is nothing to filter.
- **With one-shot API traffic mixed in, admission keyed by session helps, and
  keeping the shared system prompt of rejected turns is what makes it work**:
  48.1% to 59.8% hits and p99 TTFT 612 to 452 ms (-26%) at 32K tokens and moderate
  load; under overload p99 TTFT 40.5 s to 24.8 s (-39%).
- Gating whole turns (system prompt included) is worse than LRU under overload
  (27.0% to 20.1% at 8K): API calls share system prompts with chat, so rejecting
  them also stops those prompts from being cached. At 8K tokens under overload
  even the shared-prefix variant trails LRU (21.1% vs. 27.0%); the cache is too
  small for chat history to survive the 60 s horizon, so admission has no
  history worth protecting.

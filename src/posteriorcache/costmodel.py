"""A simple analytical cost model for one GPU running one LLM replica.

Defaults are rough, order-of-magnitude numbers for a 7B model on a single
A100-class GPU. They are meant for comparing policies, not for predicting
absolute latency; the roadmap includes calibrating them against published
benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    # Prefill is compute bound: time grows roughly linearly with prompt tokens.
    prefill_overhead_s: float = 0.005
    prefill_s_per_token: float = 0.0001
    # Decode is memory bound: a step reads the weights once (fixed cost) plus
    # each sequence's KV cache.
    decode_base_s: float = 0.008  # ~14 GB of fp16 weights at ~2 TB/s
    decode_s_per_seq: float = 0.0001
    decode_s_per_kv_token: float = 0.00000025  # ~0.5 MB of KV per token
    gpu_dollars_per_hour: float = 2.0

    def prefill_time(self, tokens: int) -> float:
        if tokens <= 0:
            return 0.0
        return self.prefill_overhead_s + self.prefill_s_per_token * tokens

    def decode_step_time(self, batch_size: int, kv_tokens: int) -> float:
        if batch_size <= 0:
            return 0.0
        return (
            self.decode_base_s
            + self.decode_s_per_seq * batch_size
            + self.decode_s_per_kv_token * kv_tokens
        )

    def iteration_time(self, prefill_tokens: int, decode_batch: int, kv_tokens: int) -> float:
        """Time for one engine iteration that may mix prefill and decode work."""
        return self.prefill_time(prefill_tokens) + self.decode_step_time(decode_batch, kv_tokens)

    def dollars(self, seconds: float) -> float:
        return self.gpu_dollars_per_hour * seconds / 3600.0

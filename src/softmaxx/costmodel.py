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
    # Attention adds work proportional to each new token's position: a token
    # at position p attends over p earlier tokens. For a 7B model that is
    # ~4 * d_model * n_layers = 0.5 MFLOP per (token, context token) pair,
    # about 3.7e-5 of a token's ~14 GFLOP linear-layer cost.
    prefill_s_per_attn_pair: float = 0.0001 * 3.7e-5
    # Decode is memory bound: a step reads the weights once (fixed cost) plus
    # each sequence's KV cache.
    decode_base_s: float = 0.008  # ~14 GB of fp16 weights at ~2 TB/s
    decode_s_per_seq: float = 0.0001
    decode_s_per_kv_token: float = 0.00000025  # ~0.5 MB of KV per token
    gpu_dollars_per_hour: float = 2.0

    def prefill_time(self, tokens: int, attn_pairs: int = 0) -> float:
        """Prefill time for ``tokens`` new tokens.

        ``attn_pairs`` is the sum of the new tokens' positions, i.e. how many
        (query, earlier key) pairs attention computes; see :func:`attn_pairs`.
        """
        if tokens <= 0:
            return 0.0
        return (
            self.prefill_overhead_s
            + self.prefill_s_per_token * tokens
            + self.prefill_s_per_attn_pair * attn_pairs
        )

    def decode_step_time(self, batch_size: int, kv_tokens: int) -> float:
        if batch_size <= 0:
            return 0.0
        return (
            self.decode_base_s
            + self.decode_s_per_seq * batch_size
            + self.decode_s_per_kv_token * kv_tokens
        )

    def iteration_time(
        self, prefill_tokens: int, decode_batch: int, kv_tokens: int, attn_pairs: int = 0
    ) -> float:
        """Time for one engine iteration that may mix prefill and decode work."""
        return self.prefill_time(prefill_tokens, attn_pairs) + self.decode_step_time(
            decode_batch, kv_tokens
        )

    def dollars(self, seconds: float) -> float:
        return self.gpu_dollars_per_hour * seconds / 3600.0


def attn_pairs(start: int, end: int) -> int:
    """Sum of positions ``start .. end-1``: attention work to prefill them.

    This is why a cache miss deep in a long prompt costs more than a shallow
    one: recomputing tokens at positions 4000-4015 does far more attention than
    positions 0-15.
    """
    if end <= start:
        return 0
    return (start + end - 1) * (end - start) // 2

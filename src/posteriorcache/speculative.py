"""Speculative decoding cost model: draft acceptance rate vs. speedup.

A small draft model proposes ``k`` tokens per sequence; the target model then
verifies all ``k`` (plus one bonus position) in a single forward pass. With a
per-token acceptance rate ``alpha`` (i.i.d., as in Leviathan et al. 2023) the
expected tokens emitted per verify step is ``(1 - alpha**(k+1)) / (1 - alpha)``.

The cost side is what makes this interesting for serving: at small batch the
target's decode step is memory bound, so verifying ``k+1`` tokens costs almost
the same as decoding one. As the batch grows the extra verify tokens turn into
real compute (each costs about a prefill token), and the speedup shrinks and
eventually inverts. That crossover is what goodput-aware systems such as
SmartSpec tune ``k`` against.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .costmodel import CostModel


@dataclass
class SpeculativeDecoding:
    k: int = 4  # draft tokens proposed per step
    alpha: float = 0.7  # per-token acceptance probability
    # Draft step time as a fraction of the target's decode step (e.g. a 0.5B
    # draft for a 7B target reads ~1/14 of the weights).
    draft_cost_ratio: float = 0.08
    seed: int = 0
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.draft_cost_ratio < 0:
            raise ValueError("draft_cost_ratio must be >= 0")
        self._rng = random.Random(self.seed)

    def expected_tokens(self) -> float:
        """Expected tokens emitted per verify step (accepted drafts + bonus)."""
        if self.alpha >= 1.0:
            return float(self.k + 1)
        return (1.0 - self.alpha ** (self.k + 1)) / (1.0 - self.alpha)

    def step_time(self, cost: CostModel, batch_size: int, kv_tokens: int) -> float:
        """One draft-then-verify round for a decode batch."""
        if batch_size <= 0:
            return 0.0
        target = cost.decode_step_time(batch_size, kv_tokens)
        draft = self.k * self.draft_cost_ratio * target
        # Verifying k extra positions per sequence is extra matmul work.
        verify_extra = cost.prefill_s_per_token * batch_size * self.k
        return draft + target + verify_extra

    def speedup(self, cost: CostModel, batch_size: int, kv_tokens: int) -> float:
        """Decode tokens/s with speculation divided by tokens/s without."""
        base = cost.decode_step_time(batch_size, kv_tokens)
        return self.expected_tokens() * base / self.step_time(cost, batch_size, kv_tokens)

    def sample_tokens(self) -> int:
        """Draw how many tokens one sequence emits in one verify step."""
        accepted = 0
        while accepted < self.k and self._rng.random() < self.alpha:
            accepted += 1
        return accepted + 1


def best_k(
    alpha: float,
    cost: CostModel,
    batch_size: int,
    kv_tokens: int,
    draft_cost_ratio: float = 0.08,
    max_k: int = 10,
) -> tuple[int, float]:
    """Pick the draft length with the highest speedup; ``k=0`` means don't speculate."""
    best = (0, 1.0)
    for k in range(1, max_k + 1):
        s = SpeculativeDecoding(k=k, alpha=alpha, draft_cost_ratio=draft_cost_ratio)
        gain = s.speedup(cost, batch_size, kv_tokens)
        if gain > best[1]:
            best = (k, gain)
    return best

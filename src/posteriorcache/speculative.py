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
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .costmodel import CostModel


def expected_tokens(alpha: float, k: int) -> float:
    """Expected tokens per verify step for draft length ``k`` (``k=0``: plain decode)."""
    if k <= 0:
        return 1.0
    if alpha >= 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


class _HasCategory(Protocol):
    category: str


@dataclass
class SpeculativeDecoding:
    k: int = 4  # draft tokens proposed per step
    alpha: float = 0.7  # per-token acceptance probability
    # Draft step time as a fraction of the target's decode step (e.g. a 0.5B
    # draft for a 7B target reads ~1/14 of the weights).
    draft_cost_ratio: float = 0.08
    seed: int = 0
    # Ground-truth acceptance rate per request category (code drafts far better
    # than creative writing); categories not listed use ``alpha``.
    alpha_by_category: dict[str, float] = field(default_factory=dict)
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if any(not 0.0 <= a <= 1.0 for a in self.alpha_by_category.values()):
            raise ValueError("alpha_by_category values must be in [0, 1]")
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.draft_cost_ratio < 0:
            raise ValueError("draft_cost_ratio must be >= 0")
        self._rng = random.Random(self.seed)

    @property
    def max_k(self) -> int:
        """Longest draft this policy can propose (bounds per-step KV growth)."""
        return self.k

    def true_alpha(self, category: str) -> float:
        return self.alpha_by_category.get(category, self.alpha)

    def expected_tokens(self) -> float:
        """Expected tokens emitted per verify step (accepted drafts + bonus)."""
        return expected_tokens(self.alpha, self.k)

    def step_time(
        self, cost: CostModel, batch_size: int, kv_tokens: int, k: int | None = None
    ) -> float:
        """One draft-then-verify round for a decode batch (``k=0``: plain decode)."""
        k = self.k if k is None else k
        if batch_size <= 0:
            return 0.0
        target = cost.decode_step_time(batch_size, kv_tokens)
        if k <= 0:
            return target
        draft = k * self.draft_cost_ratio * target
        # Verifying k extra positions per sequence is extra matmul work.
        verify_extra = cost.prefill_s_per_token * batch_size * k
        return draft + target + verify_extra

    def step_time_ks(
        self, cost: CostModel, batch_size: int, kv_tokens: int, ks: Sequence[int]
    ) -> float:
        """One round where decoding request ``i`` drafts ``ks[i]`` tokens.

        The draft model runs ``max(ks)`` autoregressive steps for the whole
        batch (shorter drafts just stop early), while the target verifies
        ``sum(ks)`` extra positions. Rows of ``batch_size`` beyond ``len(ks)``
        (padding in static batches) verify the longest draft. With equal ``ks``
        this is exactly :meth:`step_time`.
        """
        if batch_size <= 0:
            return 0.0
        target = cost.decode_step_time(batch_size, kv_tokens)
        k_max = max(ks, default=0)
        if k_max <= 0:
            return target
        verify = sum(ks) + max(0, batch_size - len(ks)) * k_max
        return k_max * self.draft_cost_ratio * target + target + cost.prefill_s_per_token * verify

    def choose_k(
        self, cost: CostModel, batch_size: int, kv_tokens: int, batch: Sequence[_HasCategory]
    ) -> int:
        """Draft length for the next decode iteration. Fixed here; see
        :class:`AdaptiveSpeculation` for one that learns it."""
        return self.k

    def choose_ks(
        self, cost: CostModel, batch_size: int, kv_tokens: int, batch: Sequence[_HasCategory]
    ) -> list[int]:
        """Draft length per request in ``batch`` (batch-wide ``choose_k`` by default)."""
        k = self.choose_k(cost, batch_size, kv_tokens, batch)
        return [k] * len(batch)

    def sample_for(self, req: _HasCategory, k: int) -> int:
        """Tokens ``req`` emits in one verify step of draft length ``k`` (1..k+1)."""
        return self.sample_tokens(k=k, alpha=self.true_alpha(req.category))

    def observe(self, req: _HasCategory, k: int, accepted: int) -> None:
        """Feedback hook: ``accepted`` of ``k`` drafts were accepted for ``req``."""

    def speedup(self, cost: CostModel, batch_size: int, kv_tokens: int) -> float:
        """Decode tokens/s with speculation divided by tokens/s without."""
        base = cost.decode_step_time(batch_size, kv_tokens)
        return self.expected_tokens() * base / self.step_time(cost, batch_size, kv_tokens)

    def sample_tokens(self, k: int | None = None, alpha: float | None = None) -> int:
        """Draw how many tokens one sequence emits in one verify step."""
        k = self.k if k is None else k
        alpha = self.alpha if alpha is None else alpha
        accepted = 0
        while accepted < k and self._rng.random() < alpha:
            accepted += 1
        return accepted + 1


@dataclass
class AdaptiveSpeculation(SpeculativeDecoding):
    """Pick the draft length each iteration from a posterior over acceptance.

    Every request category keeps a Beta posterior over its per-token acceptance
    rate. Each verify step is a run of Bernoulli trials that stops at the first
    rejection, so ``accepted`` drafts out of ``k`` add ``accepted`` successes
    and, if ``accepted < k``, one failure (a conjugate update). Before each
    decode iteration the policy evaluates every draft length ``0..max_draft``
    against the *current batch's* category mix and the cost model, and picks
    the one with the most expected tokens per second; ``k=0`` turns
    speculation off, which is what large compute-bound batches want.

    ``policy="oracle"`` uses the true per-category rates instead of the
    posterior (an upper bound); ``decay < 1`` forgets old evidence so the
    posterior can track drifting acceptance.
    """

    max_draft: int = 8
    prior_a: float = 1.0
    prior_b: float = 1.0
    decay: float = 1.0
    policy: str = "posterior"  # or "oracle"
    _post: dict[str, list[float]] = field(init=False, repr=False, compare=False)
    k_hist: dict[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_draft < 1:
            raise ValueError("max_draft must be >= 1")
        if self.prior_a <= 0 or self.prior_b <= 0:
            raise ValueError("Beta prior parameters must be > 0")
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if self.policy not in ("posterior", "oracle"):
            raise ValueError("policy must be 'posterior' or 'oracle'")
        self._post = {}
        self.k_hist = {}

    @property
    def max_k(self) -> int:
        return self.max_draft

    def alpha_estimate(self, category: str) -> float:
        """Posterior mean acceptance rate for ``category``."""
        if self.policy == "oracle":
            return self.true_alpha(category)
        a, b = self._post.get(category, (self.prior_a, self.prior_b))
        return a / (a + b)

    def choose_k(
        self, cost: CostModel, batch_size: int, kv_tokens: int, batch: Sequence[_HasCategory]
    ) -> int:
        mix: dict[str, int] = {}
        for r in batch:
            mix[r.category] = mix.get(r.category, 0) + 1
        alphas = {c: self.alpha_estimate(c) for c in mix}
        best_k_, best_rate = 0, 0.0
        for k in range(self.max_draft + 1):
            tokens = sum(n * expected_tokens(alphas[c], k) for c, n in mix.items())
            rate = tokens / self.step_time(cost, batch_size, kv_tokens, k)
            if rate > best_rate:
                best_k_, best_rate = k, rate
        self.k_hist[best_k_] = self.k_hist.get(best_k_, 0) + 1
        return best_k_

    def observe(self, req: _HasCategory, k: int, accepted: int) -> None:
        if k <= 0:
            return
        post = self._post.setdefault(req.category, [self.prior_a, self.prior_b])
        if self.decay < 1.0:
            # Shrink evidence towards the prior, never below it.
            post[0] = self.prior_a + (post[0] - self.prior_a) * self.decay
            post[1] = self.prior_b + (post[1] - self.prior_b) * self.decay
        post[0] += accepted
        post[1] += 1 if accepted < k else 0


@dataclass
class PerRequestSpeculation(AdaptiveSpeculation):
    """Give every request in the batch its own draft length.

    A batch-wide ``k`` is a compromise: in a code + creative mix, code wants
    long drafts and creative wants none, so one shared ``k`` wastes verify
    compute on creative rows or leaves code tokens on the table. Here each
    request ``i`` gets ``k_i`` (AdaSpec / SpecServe-style), keeping the same
    per-category Beta posteriors as :class:`AdaptiveSpeculation`.

    The batch objective is a ratio, ``sum_i E(alpha_i, k_i)`` tokens over the
    round time, which couples requests only through the verify cost
    (``sum k_i``) and the draft depth (``max k_i``). For each draft depth cap
    ``K`` we solve it with Dinkelbach iteration: given the current rate
    ``lam``, each request independently maximises
    ``E(alpha_i, k) - lam * c_verify * k`` over ``k <= K``; ``lam`` is then
    reset to the achieved rate, which converges in a few rounds. The best cap
    wins. Requests of the same category share a decision, so the cost is
    ``O(max_draft * categories * max_draft)`` per iteration.

    ``max_slowdown`` adds a fairness constraint. Throughput-optimal plans can
    starve low-acceptance rows (k=0 while the round gets longer for everyone
    else's drafts). With ``max_slowdown=s`` a plan is only allowed if every
    category's expected time per token is at most ``(1 + s)`` times what it
    gets under the best batch-wide ``k``; plans that break it are repaired by
    raising the starved categories' ``k`` (more tokens per longer round), and
    the batch-wide plan itself is always a feasible fallback.
    """

    max_iters: int = 8
    max_slowdown: float | None = None
    fairness_repairs: int = field(default=0, init=False, compare=False)
    k_hist_by_category: dict[str, dict[int, int]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        if self.max_slowdown is not None and self.max_slowdown < 0:
            raise ValueError("max_slowdown must be >= 0")
        self.k_hist_by_category = {}

    def choose_k(
        self, cost: CostModel, batch_size: int, kv_tokens: int, batch: Sequence[_HasCategory]
    ) -> int:
        return max(self.choose_ks(cost, batch_size, kv_tokens, batch), default=0)

    def _plan(
        self,
        cost: CostModel,
        batch_size: int,
        kv_tokens: int,
        mix: dict[str, int],
        alphas: dict[str, float],
    ) -> tuple[dict[str, int], float]:
        target = cost.decode_step_time(batch_size, kv_tokens)
        pad = max(0, batch_size - sum(mix.values()))
        c_verify = cost.prefill_s_per_token

        def round_time(plan: dict[str, int]) -> float:
            cap = max(plan.values())
            verify = c_verify * (pad * cap + sum(n * plan[c] for c, n in mix.items()))
            return cap * self.draft_cost_ratio * target + target + verify

        def rate_of(plan: dict[str, int]) -> float:
            tokens = sum(n * expected_tokens(alphas[c], plan[c]) for c, n in mix.items())
            return tokens / round_time(plan)

        candidates: list[dict[str, int]] = []
        for cap in range(1, self.max_draft + 1):
            lam = sum(mix.values()) / target
            plan: dict[str, int] = {}
            for _ in range(self.max_iters):
                plan = {
                    c: max(
                        range(cap + 1),
                        key=lambda k, a=alphas[c]: expected_tokens(a, k) - lam * c_verify * k,
                    )
                    for c in mix
                }
                rate = rate_of(plan)
                if abs(rate - lam) <= 1e-9 * max(rate, 1.0):
                    break
                lam = rate
            if max(plan.values()) == cap:  # else this cap pays for depth nobody uses
                candidates.append(plan)

        uniform = [dict.fromkeys(mix, k) for k in range(self.max_draft + 1)]
        if self.max_slowdown is None:
            best = max([uniform[0], *candidates], key=rate_of)
            return best, rate_of(best)

        # Fairness: compare every category's time/token with the batch-wide plan.
        base = max(uniform, key=rate_of)
        base_time = round_time(base)
        limit = {
            c: (1.0 + self.max_slowdown) * base_time / expected_tokens(alphas[c], base[c])
            for c in mix
        }

        def violators(plan: dict[str, int]) -> list[str]:
            t = round_time(plan)
            return [
                c
                for c in mix
                if t / expected_tokens(alphas[c], plan[c]) > limit[c] * (1 + 1e-12)
            ]

        feasible = [base]
        for plan in candidates:
            bad = violators(plan)
            if bad:
                plan = dict(plan)
                cap = max(plan.values())
                for _ in range(len(mix)):
                    for c in bad:
                        plan[c] = min(
                            range(cap + 1),
                            key=lambda k, c=c: round_time({**plan, c: k})
                            / expected_tokens(alphas[c], k),
                        )
                    bad = violators(plan)
                    if not bad:
                        break
                if bad:
                    continue
                self.fairness_repairs += 1
            feasible.append(plan)
        best = max(feasible, key=rate_of)
        return best, rate_of(best)

    def choose_ks(
        self, cost: CostModel, batch_size: int, kv_tokens: int, batch: Sequence[_HasCategory]
    ) -> list[int]:
        mix: dict[str, int] = {}
        for r in batch:
            mix[r.category] = mix.get(r.category, 0) + 1
        if not mix:
            return []
        alphas = {c: self.alpha_estimate(c) for c in mix}
        plan, _ = self._plan(cost, batch_size, kv_tokens, mix, alphas)
        k_max = max(plan.values())
        self.k_hist[k_max] = self.k_hist.get(k_max, 0) + 1
        for c, k in plan.items():
            h = self.k_hist_by_category.setdefault(c, {})
            h[k] = h.get(k, 0) + mix[c]
        return [plan[r.category] for r in batch]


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

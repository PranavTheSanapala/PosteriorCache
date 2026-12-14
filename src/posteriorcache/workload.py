"""Synthetic request workloads for LLM serving experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Request:
    """One inference request.

    A prompt is modelled as a shared prefix (for example a system prompt that
    many requests reuse) followed by a request-specific suffix.
    """

    id: int
    arrival_time: float
    prefix_id: int
    prefix_len: int
    suffix_len: int
    output_len: int

    # Filled in by the simulator.
    start_time: float | None = field(default=None, compare=False)
    first_token_time: float | None = field(default=None, compare=False)
    finish_time: float | None = field(default=None, compare=False)
    cached_tokens: int = field(default=0, compare=False)
    generated: int = field(default=0, compare=False)

    @property
    def prompt_len(self) -> int:
        return self.prefix_len + self.suffix_len

    @property
    def done(self) -> bool:
        return self.generated >= self.output_len


def _clamped_lognormal(rng: random.Random, mean: float, sigma: float, lo: int, hi: int) -> int:
    """Sample a positive integer whose median is roughly ``mean``."""
    import math

    value = rng.lognormvariate(math.log(mean), sigma)
    return max(lo, min(hi, int(round(value))))


def poisson_workload(
    n_requests: int,
    rate: float,
    *,
    n_prefixes: int = 8,
    zipf_s: float = 1.1,
    prefix_len: int = 512,
    suffix_mean: float = 128,
    output_mean: float = 128,
    max_len: int = 4096,
    seed: int = 0,
) -> list[Request]:
    """Generate requests with Poisson arrivals and Zipf-distributed shared prefixes.

    Args:
        n_requests: number of requests to generate.
        rate: mean arrival rate in requests per second.
        n_prefixes: number of distinct shared prefixes (system prompts).
        zipf_s: Zipf skew; larger values concentrate traffic on a few prefixes.
        prefix_len: tokens in each shared prefix.
        suffix_mean: median request-specific prompt tokens.
        output_mean: median generated tokens.
        max_len: cap for sampled suffix and output lengths.
        seed: RNG seed for reproducibility.
    """
    if n_requests < 0:
        raise ValueError("n_requests must be non-negative")
    if rate <= 0:
        raise ValueError("rate must be positive")
    if n_prefixes < 1:
        raise ValueError("n_prefixes must be at least 1")

    rng = random.Random(seed)
    weights = [1.0 / (k ** zipf_s) for k in range(1, n_prefixes + 1)]
    prefix_ids = list(range(n_prefixes))

    t = 0.0
    requests = []
    for i in range(n_requests):
        t += rng.expovariate(rate)
        requests.append(
            Request(
                id=i,
                arrival_time=t,
                prefix_id=rng.choices(prefix_ids, weights=weights)[0],
                prefix_len=prefix_len,
                suffix_len=_clamped_lognormal(rng, suffix_mean, 0.6, 1, max_len),
                output_len=_clamped_lognormal(rng, output_mean, 0.6, 1, max_len),
            )
        )
    return requests

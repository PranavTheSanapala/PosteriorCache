"""Synthetic request workloads for LLM serving experiments."""

from __future__ import annotations

import copy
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
    #: Optional token ids. ``prompt_tokens`` has ``prompt_len`` entries and
    #: ``output_tokens`` has ``output_len``; token-aware caches (radix tree,
    #: block hashes) use them to find partial prefix matches.
    prompt_tokens: tuple[int, ...] | None = field(default=None, repr=False)
    output_tokens: tuple[int, ...] | None = field(default=None, repr=False)
    #: Groups the turns of one multi-turn conversation.
    session_id: int | None = None
    #: Traffic class (e.g. "chat", "batch-api"); reuse behaviour differs by
    #: class, which workload-aware cache policies learn.
    category: str = "default"
    #: Customer / API key the request belongs to, for multi-tenant fairness.
    tenant: str = "default"

    # Filled in by the simulator.
    start_time: float | None = field(default=None, compare=False)
    first_token_time: float | None = field(default=None, compare=False)
    finish_time: float | None = field(default=None, compare=False)
    cached_tokens: int = field(default=0, compare=False)
    generated: int = field(default=0, compare=False)
    preemptions: int = field(default=0, compare=False)
    last_token_time: float | None = field(default=None, compare=False)
    #: Longest gap between two consecutive output tokens (a decode stall).
    max_itl: float = field(default=0.0, compare=False)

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
    one_off_frac: float = 0.0,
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
        one_off_frac: fraction of requests whose prefix is unique and never
            reused (category "one-off", e.g. batch jobs with per-item prompts);
            the rest share Zipf-popular prefixes (category "shared"). Caching
            one-off prefixes only pollutes the cache.
        seed: RNG seed for reproducibility.
    """
    if n_requests < 0:
        raise ValueError("n_requests must be non-negative")
    if rate <= 0:
        raise ValueError("rate must be positive")
    if n_prefixes < 1:
        raise ValueError("n_prefixes must be at least 1")
    if not 0.0 <= one_off_frac <= 1.0:
        raise ValueError("one_off_frac must be in [0, 1]")

    rng = random.Random(seed)
    weights = [1.0 / (k ** zipf_s) for k in range(1, n_prefixes + 1)]
    prefix_ids = list(range(n_prefixes))

    t = 0.0
    requests = []
    next_unique = n_prefixes
    for i in range(n_requests):
        t += rng.expovariate(rate)
        # Only draw the extra random number when needed, so workloads with
        # one_off_frac=0 are identical to earlier versions.
        if one_off_frac and rng.random() < one_off_frac:
            prefix_id, category = next_unique, "one-off"
            next_unique += 1
        else:
            prefix_id, category = rng.choices(prefix_ids, weights=weights)[0], "shared"
        requests.append(
            Request(
                id=i,
                arrival_time=t,
                prefix_id=prefix_id,
                prefix_len=prefix_len,
                suffix_len=_clamped_lognormal(rng, suffix_mean, 0.6, 1, max_len),
                output_len=_clamped_lognormal(rng, output_mean, 0.6, 1, max_len),
                category=category,
            )
        )
    return requests


def session_workload(
    n_sessions: int,
    session_rate: float,
    *,
    turns_mean: float = 4,
    think_time_mean: float = 8.2,
    n_system_prompts: int = 8,
    zipf_s: float = 1.1,
    system_len: int = 512,
    user_mean: float = 64,
    output_mean: float = 128,
    max_len: int = 2048,
    vocab: int = 32_000,
    seed: int = 0,
) -> list[Request]:
    """Generate multi-turn chat sessions with real token ids.

    Each session starts with a shared system prompt (Zipf-popular across
    sessions), then alternates user turns and model replies. Every turn's
    prompt is the full append-only history, so a later turn shares its whole
    earlier conversation as a prefix: the pattern radix-tree caches exploit.
    Turn gaps default to an 8.2 s mean think time, the median intra-session gap
    reported by Liu et al., "When Fancy Eviction Fails" (arXiv 2609.28870).

    Arrivals are open-loop: a turn's arrival does not wait for the previous
    reply to finish.
    """
    if n_sessions < 0:
        raise ValueError("n_sessions must be non-negative")
    if session_rate <= 0:
        raise ValueError("session_rate must be positive")

    rng = random.Random(seed)
    sys_rng = random.Random(seed + 1)
    system_prompts = [
        tuple(sys_rng.randrange(vocab) for _ in range(system_len))
        for _ in range(n_system_prompts)
    ]
    weights = [1.0 / (k ** zipf_s) for k in range(1, n_system_prompts + 1)]

    requests: list[Request] = []
    t = 0.0
    for sid in range(n_sessions):
        t += rng.expovariate(session_rate)
        pid = rng.choices(range(n_system_prompts), weights=weights)[0]
        history: tuple[int, ...] = system_prompts[pid]
        turn_time = t
        n_turns = max(1, int(round(rng.expovariate(1 / turns_mean))))
        for _ in range(n_turns):
            user = tuple(
                rng.randrange(vocab)
                for _ in range(_clamped_lognormal(rng, user_mean, 0.6, 1, max_len))
            )
            prompt = history + user
            out_len = _clamped_lognormal(rng, output_mean, 0.6, 1, max_len)
            output = tuple(rng.randrange(vocab) for _ in range(out_len))
            requests.append(
                Request(
                    id=0,
                    arrival_time=turn_time,
                    prefix_id=pid,
                    prefix_len=system_len,
                    suffix_len=len(prompt) - system_len,
                    output_len=out_len,
                    prompt_tokens=prompt,
                    output_tokens=output,
                    session_id=sid,
                )
            )
            history = prompt + output
            turn_time += rng.expovariate(1 / think_time_mean)

    requests.sort(key=lambda r: r.arrival_time)
    for i, r in enumerate(requests):
        r.id = i
    return requests


def merge_tenants(workloads: dict[str, list[Request]]) -> list[Request]:
    """Label each workload with its tenant and interleave them by arrival time.

    Prefix ids are offset per tenant so tenants never share a prefix (as with
    per-customer system prompts).
    """
    merged: list[Request] = []
    offset = 0
    for tenant, reqs in workloads.items():
        top = 0
        for r in reqs:
            r = copy.copy(r)
            r.tenant = tenant
            r.prefix_id += offset
            top = max(top, r.prefix_id + 1)
            merged.append(r)
        offset = top
    merged.sort(key=lambda r: r.arrival_time)
    for i, r in enumerate(merged):
        r.id = i
    return merged

"""Discrete-event simulator of an iteration-based LLM serving engine."""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .costmodel import CostModel, attn_pairs
from .schedulers import Scheduler
from .speculative import SpeculativeDecoding
from .workload import Request


class PrefixCache(Protocol):
    def lookup(self, request: Request, now: float) -> int:
        """Return how many prompt tokens are already cached for ``request``."""
        ...

    def insert(self, request: Request, now: float) -> None:
        """Offer the request's prefix to the cache after its prefill."""
        ...


@dataclass
class EngineStats:
    """Engine-side counters filled in by :func:`simulate`."""

    busy_s: float = 0.0
    iterations: int = 0
    prefill_tokens: int = 0
    preemptions: int = 0
    peak_kv_tokens: int = 0
    spec_steps: int = 0  # per-sequence speculative verify steps
    spec_tokens: int = 0  # tokens those steps emitted

    @property
    def mean_accepted_len(self) -> float:
        return self.spec_tokens / self.spec_steps if self.spec_steps else 0.0


def _release(cache: PrefixCache | None, request: Request, now: float) -> None:
    """Tell a cache that supports it that ``request`` finished decoding."""
    release = getattr(cache, "release", None)
    if release is not None:
        release(request, now)


def simulate(
    requests: Sequence[Request],
    scheduler: Scheduler,
    cost: CostModel | None = None,
    cache: PrefixCache | None = None,
    stats: EngineStats | None = None,
    kv_capacity_tokens: int | None = None,
    block_size: int = 16,
    speculative: SpeculativeDecoding | None = None,
) -> list[Request]:
    """Run the workload through one engine replica and return completed copies.

    Each loop iteration models one forward pass: newly admitted requests are
    prefilled (minus any cached prefix tokens) and emit their first token,
    while already-running requests each decode one token.

    With ``kv_capacity_tokens`` set, running requests' KV cache must fit in
    GPU memory, allocated in ``block_size``-token pages (PagedAttention).
    Requests that do not fit wait in the queue; when decoding growth overflows
    memory, the most recently admitted requests are preempted and later
    recomputed from scratch (vLLM's recompute mode). Prefix-cache capacity is
    modelled as a separate pool.

    With ``speculative`` set, each decode iteration is a draft-then-verify
    round: the policy picks a draft length per decoding request
    (:meth:`SpeculativeDecoding.choose_ks`; fixed, batch-wide and learned by
    :class:`AdaptiveSpeculation`, or per request with
    :class:`PerRequestSpeculation`), the round costs ``step_time_ks``, each
    decoding request emits a sampled 1..k_i+1 tokens instead of one, and the
    acceptance outcome is fed back through ``observe``.
    """
    if kv_capacity_tokens is not None and kv_capacity_tokens < block_size:
        raise ValueError("kv_capacity_tokens must hold at least one block")

    def blocks(r: Request, extra: int) -> int:
        return -(-(r.prompt_len + r.generated + extra) // block_size)

    # Tokens a decoding request can add per iteration (KV growth bound).
    grow = 1 if speculative is None else speculative.max_k + 1

    cost = cost or CostModel()
    reqs = sorted((copy.copy(r) for r in requests), key=lambda r: r.arrival_time)

    queue: deque[Request] = deque()
    running: list[Request] = []
    # Chunked prefill (Sarathi-style): admitted requests whose prompt is only
    # partly computed, and how many context tokens each has done so far.
    chunk_tokens = getattr(scheduler, "chunk_tokens", None)
    prefilling: list[Request] = []
    progress: dict[int, int] = {}
    t = 0.0
    i = 0
    n = len(reqs)

    while i < n or queue or running or prefilling:
        while i < n and reqs[i].arrival_time <= t:
            queue.append(reqs[i])
            i += 1
        if not queue and not running and not prefilling:
            t = reqs[i].arrival_time
            continue

        if hasattr(scheduler, "now"):
            scheduler.now = t  # time-aware schedulers (e.g. starvation bounds)
        if kv_capacity_tokens is not None:
            capacity = kv_capacity_tokens // block_size
            # Every running request grows by one token this step; preempt the
            # newest arrivals in the batch until the rest fit.
            used = sum(blocks(r, grow) for r in running if not r.done)
            used += sum(blocks(r, 1) for r in prefilling)
            while used > capacity and len(running) > 1:
                victim = running.pop()
                if victim.done:
                    continue
                used -= blocks(victim, grow)
                victim.preemptions += 1
                queue.appendleft(victim)
                if stats is not None:
                    stats.preemptions += 1

        admitted = scheduler.admit(queue, running + prefilling)

        if kv_capacity_tokens is not None:
            fits: list[Request] = []
            for k, r in enumerate(admitted):
                need = blocks(r, 1)
                if used + need > capacity:
                    if not running and not prefilling and not fits:
                        raise ValueError(f"request {r.id} needs more KV memory than exists")
                    for back in reversed(admitted[k:]):
                        queue.appendleft(back)
                    break
                used += need
                fits.append(r)
            admitted = fits
            if stats is not None:
                stats.peak_kv_tokens = max(stats.peak_kv_tokens, used * block_size)

        prefill_tokens = 0
        pairs = 0
        load_s = 0.0
        resumed = set()
        for r in admitted:
            if r.start_time is None:
                r.start_time = t
            if r.generated:
                resumed.add(r.id)  # preempted earlier: recompute prompt + output so far
            # At least one prompt token must be computed to produce logits.
            r.cached_tokens = (
                min(cache.lookup(r, t), r.prompt_len - 1) if cache is not None else 0
            )
            load = getattr(cache, "load_seconds", None)
            if load is not None:
                load_s += load(r)  # e.g. copying KV back from a CPU tier
            context = r.prompt_len + r.generated
            if chunk_tokens:
                progress[r.id] = r.cached_tokens
                prefilling.append(r)
            else:
                prefill_tokens += context - r.cached_tokens
                pairs += attn_pairs(r.cached_tokens, context)

        if chunk_tokens:
            # Spend this iteration's prefill budget on prompts in admission
            # order; only fully prefilled requests emit a first token.
            budget = chunk_tokens
            ready: list[Request] = []
            if getattr(scheduler, "chunk_order", "fifo") == "shortest":
                # Shortest remaining prefill first: short prompts finish
                # their prefill in one iteration instead of queueing behind
                # a long document's chunks.
                prefilling.sort(key=lambda r: r.prompt_len + r.generated - progress[r.id])
            for r in prefilling:
                if budget <= 0:
                    break
                done_tokens = progress[r.id]
                take = min(r.prompt_len + r.generated - done_tokens, budget)
                prefill_tokens += take
                pairs += attn_pairs(done_tokens, done_tokens + take)
                progress[r.id] = done_tokens + take
                budget -= take
                if progress[r.id] == r.prompt_len + r.generated:
                    ready.append(r)
            ready_ids = {r.id for r in ready}
            prefilling = [r for r in prefilling if r.id not in ready_ids]
            admitted = ready

        decoding = [r for r in running if not r.done]
        batch = len(running) if scheduler.pads_batch else len(decoding)
        kv_tokens = sum(r.prompt_len + r.generated for r in running)
        spec_ks: list[int] = []
        if speculative is not None and decoding:
            spec_ks = speculative.choose_ks(cost, batch, kv_tokens, decoding)
            decode_s = speculative.step_time_ks(cost, batch, kv_tokens, spec_ks)
        else:
            decode_s = cost.decode_step_time(batch, kv_tokens)
        dt = cost.prefill_time(prefill_tokens, pairs) + decode_s + load_s
        if dt <= 0:
            raise RuntimeError("engine made no progress; scheduler admitted nothing")
        t += dt
        if stats is not None:
            stats.busy_s += dt
            stats.iterations += 1
            stats.prefill_tokens += prefill_tokens

        for j, r in enumerate(decoding):
            if speculative is not None:
                spec_k = spec_ks[j]
                drawn = speculative.sample_for(r, spec_k)
                speculative.observe(r, spec_k, drawn - 1)
                emitted = min(drawn, r.output_len - r.generated)
                if stats is not None:
                    stats.spec_steps += 1
                    stats.spec_tokens += emitted
            else:
                emitted = 1
            r.generated += emitted
            if r.last_token_time is not None:
                r.max_itl = max(r.max_itl, t - r.last_token_time)
            r.last_token_time = t
            if r.done:
                r.finish_time = t
                _release(cache, r, t)
        for r in admitted:
            r.generated += 1
            r.last_token_time = t
            if r.id not in resumed:
                r.first_token_time = t
                if cache is not None:
                    cache.insert(r, t)
            if r.done:
                r.finish_time = t
                _release(cache, r, t)

        running = running + admitted
        if scheduler.pads_batch:
            if all(r.done for r in running):
                running = []
        else:
            running = [r for r in running if not r.done]

    return reqs

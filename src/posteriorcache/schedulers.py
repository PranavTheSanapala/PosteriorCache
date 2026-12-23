"""Batching policies that decide which waiting requests join the running batch."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Protocol

from .workload import Request


class Scheduler(Protocol):
    #: If True, finished sequences keep occupying their batch slot (and decode
    #: compute) until the whole batch finishes, as in naive static batching.
    pads_batch: bool

    def admit(self, queue: deque[Request], running: Sequence[Request]) -> list[Request]:
        """Pop and return requests from ``queue`` to start this iteration."""
        ...


class StaticBatcher:
    """Request-level batching: a new batch starts only when the last one is done."""

    pads_batch = True

    def __init__(self, max_batch: int = 16):
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        self.max_batch = max_batch

    def admit(self, queue, running):
        if running:
            return []
        return [queue.popleft() for _ in range(min(self.max_batch, len(queue)))]


class ContinuousBatcher:
    """Iteration-level batching (Orca / vLLM style).

    Free slots are refilled every iteration, and a prefill token budget limits
    how much prefill work can stall the decoding requests in one step.
    """

    pads_batch = False

    def __init__(self, max_batch: int = 64, max_prefill_tokens: int = 4096):
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        self.max_batch = max_batch
        self.max_prefill_tokens = max_prefill_tokens

    def admit(self, queue, running):
        admitted: list[Request] = []
        budget = self.max_prefill_tokens
        while queue and len(running) + len(admitted) < self.max_batch:
            nxt = queue[0]
            # Always admit at least one request so long prompts cannot starve.
            if admitted and nxt.prompt_len > budget:
                break
            budget -= nxt.prompt_len
            admitted.append(queue.popleft())
        return admitted


class ChunkedPrefillBatcher(ContinuousBatcher):
    """Continuous batching with chunked prefill (Sarathi-Serve style).

    Long prompts are split into ``chunk_tokens``-sized pieces spread across
    iterations, so one 8K-token prompt cannot stall every decoding request for
    a whole prefill. This bounds time-per-output-token for running requests at
    the cost of a slightly later first token for the long prompt.
    """

    def __init__(self, max_batch: int = 64, chunk_tokens: int = 512, chunk_order: str = "fifo"):
        """``chunk_order``: "fifo" spends each iteration's chunk budget in
        admission order; "shortest" serves the prompts with the least prefill
        left first, so short prompts are not stuck behind a long document."""
        if chunk_tokens < 1:
            raise ValueError("chunk_tokens must be at least 1")
        if chunk_order not in ("fifo", "shortest"):
            raise ValueError("chunk_order must be 'fifo' or 'shortest'")
        super().__init__(max_batch=max_batch, max_prefill_tokens=chunk_tokens)
        self.chunk_tokens = chunk_tokens
        self.chunk_order = chunk_order

    def admit(self, queue, running):
        admitted: list[Request] = []
        while queue and len(running) + len(admitted) < self.max_batch:
            admitted.append(queue.popleft())
        return admitted


def cached_prefix_len(cache, request: Request) -> int:
    """Tokens of ``request`` the cache holds, without touching cache state."""
    if cache is None:
        return 0
    match = getattr(cache, "match_prefix", None)
    if match is not None and request.prompt_tokens is not None:
        return match(request.prompt_tokens)
    inner = getattr(cache, "inner", None)  # admission wrappers
    if inner is not None:
        return cached_prefix_len(inner, request)
    try:
        return request.prefix_len if request.prefix_id in cache else 0
    except TypeError:
        return 0


class LongestPrefixBatcher(ContinuousBatcher):
    """Continuous batching that admits requests with the longest cached prefix first.

    FCFS interleaves unrelated prompts, so a prefix can be evicted just before
    the next request that needs it is admitted. Admitting cache hits first
    (SGLang's longest-prefix-match policy) serves them while they are still
    resident. A request that has waited longer than ``max_wait_s`` jumps the
    line, bounding the starvation of cold prompts.
    """

    def __init__(
        self, cache, max_batch: int = 64, max_prefill_tokens: int = 4096, max_wait_s: float = 2.0
    ):
        super().__init__(max_batch, max_prefill_tokens)
        self.cache = cache
        self.max_wait_s = max_wait_s
        self.now = 0.0

    def admit(self, queue, running):
        if len(queue) > 1:
            def priority(r: Request):
                if self.now - r.arrival_time > self.max_wait_s:
                    return (0, 0, r.arrival_time)  # starving: strict FCFS
                return (1, -cached_prefix_len(self.cache, r), r.arrival_time)

            ordered = sorted(queue, key=priority)
            queue.clear()
            queue.extend(ordered)
        return super().admit(queue, running)


class OutputLengthPredictor:
    """Predicts a request's output length before it runs.

    ``mode="oracle"`` returns the true length (an upper bound on what any
    predictor can achieve). ``mode="category"`` learns a per-category running
    mean of finished requests, a cheap stand-in for the learned rankers used in
    production (e.g. Fu et al., 2024), falling back to ``prior`` until a
    category has been seen.
    """

    def __init__(self, mode: str = "category", prior: float = 128.0):
        if mode not in ("oracle", "category"):
            raise ValueError("mode must be 'oracle' or 'category'")
        self.mode = mode
        self.prior = prior
        self._sum: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def observe(self, request: Request) -> None:
        cat = request.category
        self._sum[cat] = self._sum.get(cat, 0.0) + request.output_len
        self._count[cat] = self._count.get(cat, 0) + 1

    def predict(self, request: Request) -> float:
        if self.mode == "oracle":
            return float(request.output_len)
        n = self._count.get(request.category, 0)
        return self._sum[request.category] / n if n else self.prior


class ShortestJobFirstBatcher(ContinuousBatcher):
    """Continuous batching that admits the request with the least work first.

    Work is the predicted output length (each token is one decode iteration)
    plus the uncached prompt tokens scaled by ``prefill_tokens_per_step``, the
    prefill tokens that cost about as much as one decode step. SJF minimises
    mean latency under load; ``max_wait_s`` ages starving long jobs back to
    FCFS so they cannot wait forever.
    """

    def __init__(
        self,
        max_batch: int = 64,
        max_prefill_tokens: int = 4096,
        predictor: OutputLengthPredictor | None = None,
        cache=None,
        prefill_tokens_per_step: float = 256.0,
        max_wait_s: float = 5.0,
    ):
        super().__init__(max_batch, max_prefill_tokens)
        self.predictor = predictor or OutputLengthPredictor()
        self.cache = cache
        self.prefill_tokens_per_step = prefill_tokens_per_step
        self.max_wait_s = max_wait_s
        self.now = 0.0
        self._watching: dict[int, Request] = {}

    def _learn(self, running: Sequence[Request]) -> None:
        # Finished requests leave the batch between iterations, so learn from
        # the ones we admitted earlier that are now done.
        for rid, r in list(self._watching.items()):
            if r.done:
                self.predictor.observe(r)
                del self._watching[rid]

    def job_size(self, r: Request) -> float:
        uncached = r.prompt_len - cached_prefix_len(self.cache, r)
        return self.predictor.predict(r) + uncached / self.prefill_tokens_per_step

    def admit(self, queue, running):
        self._learn(running)
        if len(queue) > 1:
            def priority(r: Request):
                if self.now - r.arrival_time > self.max_wait_s:
                    return (0, r.arrival_time)
                return (1, self.job_size(r), r.arrival_time)

            ordered = sorted(queue, key=priority)
            queue.clear()
            queue.extend(ordered)
        admitted = super().admit(queue, running)
        for r in admitted:
            self._watching[r.id] = r
        return admitted


class SLOAwareBatcher(ContinuousBatcher):
    """Earliest-deadline-first admission against a time-to-first-token SLO.

    Each request's deadline is ``arrival + ttft_slo_s`` (per category via
    ``category_slo_s``, e.g. a tight SLO for interactive chat and a loose one
    for batch API traffic). Under overload, plain EDF spends capacity on
    requests that have already missed their deadline and then misses the
    rest too. With ``drop_late=True`` hopeless requests are deferred behind
    every request that can still make it, which maximises goodput: the
    fraction of requests served within their SLO.
    """

    def __init__(
        self,
        max_batch: int = 64,
        max_prefill_tokens: int = 4096,
        ttft_slo_s: float = 1.0,
        category_slo_s: dict[str, float] | None = None,
        drop_late: bool = True,
    ):
        super().__init__(max_batch, max_prefill_tokens)
        self.ttft_slo_s = ttft_slo_s
        self.category_slo_s = dict(category_slo_s or {})
        self.drop_late = drop_late
        self.now = 0.0

    def deadline(self, r: Request) -> float:
        return r.arrival_time + self.category_slo_s.get(r.category, self.ttft_slo_s)

    def admit(self, queue, running):
        if len(queue) > 1:
            def priority(r: Request):
                d = self.deadline(r)
                late = self.drop_late and d < self.now and r.preemptions == 0
                return (late, d, r.arrival_time)

            ordered = sorted(queue, key=priority)
            queue.clear()
            queue.extend(ordered)
        return super().admit(queue, running)

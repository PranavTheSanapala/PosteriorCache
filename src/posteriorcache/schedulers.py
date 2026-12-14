"""Batching policies that decide which waiting requests join the running batch."""

from __future__ import annotations

from collections import deque
from typing import Protocol, Sequence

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

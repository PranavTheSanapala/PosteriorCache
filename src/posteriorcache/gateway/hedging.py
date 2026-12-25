"""Hedged requests: cut tail latency by racing a slow call against a copy.

From "The Tail at Scale" (Dean and Barroso, CACM 2013): send a request to one
replica; if it has not answered by the time most requests would have (a high
quantile of recent latency), send the same request to a second replica and
keep whichever answers first. Since only the slowest few percent of requests
get a copy, the extra load is small, but a straggler (GC pause, noisy
neighbour, a replica stuck behind a long prefill) no longer sets the tail.

``HedgePolicy`` holds the two decisions the router needs:

* ``delay(size)``: how long to wait before hedging. It is the ``quantile`` of
  a sliding window of recent latencies. With ``normalize`` the window holds
  seconds per unit of request size (the router passes ``max_tokens``), so a
  long generation is not hedged just for being long: the delay scales with the
  request. Before ``min_samples`` latencies are seen it returns ``None`` (no
  hedging on a cold start).
* ``allow()``: a budget so hedges never exceed ``budget`` times the number of
  requests (plus ``burst``). When the fleet is overloaded every call is slow,
  hedging would only add load, and the budget stops it.

A hedge that loses is cancelled. Its elapsed time is still recorded, as a
lower bound on its latency, so the window does not only learn from winners.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable


def usual_time(samples: Iterable[float], quantile: float) -> float:
    """The ``quantile`` of some latencies (at least one)."""
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]


class HedgePolicy:
    def __init__(
        self,
        quantile: float = 0.95,
        window: int = 512,
        min_samples: int = 20,
        budget: float = 0.05,
        burst: int = 2,
        normalize: bool = True,
        min_delay_s: float = 0.0,
    ):
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        if budget < 0 or window < 1 or min_samples < 1:
            raise ValueError("budget must be >= 0 and window, min_samples >= 1")
        self.quantile = quantile
        self.budget = budget
        self.burst = burst
        self.normalize = normalize
        self.min_samples = min_samples
        self.min_delay_s = min_delay_s
        self._samples: deque[float] = deque(maxlen=window)
        self.requests = 0
        self.hedges = 0
        self.hedge_wins = 0
        self.denied = 0

    def _unit(self, size: float) -> float:
        return max(1.0, float(size)) if self.normalize else 1.0

    def observe(self, latency_s: float, size: float = 1.0) -> None:
        self._samples.append(latency_s / self._unit(size))

    def samples(self) -> list[float]:
        """The latencies in the window, oldest first (per unit of size)."""
        return list(self._samples)

    def restore(self, samples: list[float]) -> None:
        """Put back what :meth:`samples` returned earlier, as older than
        everything observed since."""
        self._samples = deque([*samples, *self._samples], maxlen=self._samples.maxlen)

    def delay(self, size: float = 1.0) -> float | None:
        """Seconds to wait before hedging a request of ``size``, or None
        while there are too few samples."""
        if len(self._samples) < self.min_samples:
            return None
        usual = usual_time(self._samples, self.quantile)
        return max(self.min_delay_s, usual * self._unit(size))

    def allow(self) -> bool:
        """Spend one hedge from the budget if there is one left."""
        if self.hedges < self.budget * self.requests + self.burst:
            self.hedges += 1
            return True
        self.denied += 1
        return False

    def stats(self) -> dict:
        return {
            "quantile": self.quantile,
            "budget": self.budget,
            "requests": self.requests,
            "hedges": self.hedges,
            "hedge_wins": self.hedge_wins,
            "denied": self.denied,
            "samples": len(self._samples),
            "delay_per_unit_s": self.delay(1.0),
        }

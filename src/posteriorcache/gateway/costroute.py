"""Cost-aware, deadline-aware routing over heterogeneous replicas.

Real fleets mix hardware: an H100 pool that is fast and dear next to an older
or spot pool that is slow and cheap, or a hosted API priced per token next to
self-hosted servers. Least-loaded routing ignores price; always-cheapest
routing blows the latency SLO as soon as the cheap pool queues up.

The ``cost_slo`` router policy sends each request to the *cheapest replica
predicted to finish before the request's deadline*, and to the fastest
predicted replica when none can. Its predictions come from one
:class:`LatencyModel` per replica, learned online from the calls it routes.

Latency model: a replica's seconds per output token grows with its load, so
each model fits ``latency / max_tokens = a + b * in_flight`` (``in_flight`` is
the replica's concurrent calls when the request was sent) by least squares
over exponentially decayed sums, which tracks drift such as a replica
slowing down or a pool being scaled. Until a replica has ``min_samples``
observations its prediction is ``None`` and the router treats it as feasible,
so new or recovered replicas get explored instead of starved.

The request's deadline comes from :data:`current_deadline`, an absolute time
on the router's clock that the gateway app sets per request from the
``X-PosteriorCache-Deadline-Ms`` header (or its default SLO).
"""

from __future__ import annotations

from contextvars import ContextVar

current_deadline: ContextVar[float | None] = ContextVar(
    "posteriorcache_deadline", default=None
)


class LatencyModel:
    """Online fit of ``seconds per token = a + b * load`` with decay."""

    def __init__(self, decay: float = 0.98, min_samples: int = 5):
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.decay = decay
        self.min_samples = min_samples
        self.n = 0  # raw observation count, for the min_samples gate
        self._w = self._sx = self._sy = self._sxx = self._sxy = 0.0

    def observe(self, seconds: float, tokens: int, load: int) -> None:
        if tokens <= 0 or seconds < 0:
            return
        d = self.decay
        y, x = seconds / tokens, float(load)
        self._w = d * self._w + 1.0
        self._sx = d * self._sx + x
        self._sy = d * self._sy + y
        self._sxx = d * self._sxx + x * x
        self._sxy = d * self._sxy + x * y
        self.n += 1

    def coefficients(self) -> tuple[float, float] | None:
        """``(a, b)``, or ``None`` before ``min_samples`` observations. With
        too little spread in load the slope is unidentifiable, so ``b`` is 0
        and ``a`` is the mean; a negative fitted slope is clipped to 0, since
        a replica never gets faster by being busier."""
        if self.n < self.min_samples or self._w <= 0:
            return None
        mx, my = self._sx / self._w, self._sy / self._w
        var = self._sxx / self._w - mx * mx
        if var < 1e-9:
            return my, 0.0
        b = max(0.0, (self._sxy / self._w - mx * my) / var)
        return max(0.0, my - b * mx), b

    def predict(self, tokens: int, load: int) -> float | None:
        """Predicted seconds for a ``tokens``-token call sent at ``load``."""
        coef = self.coefficients()
        if coef is None:
            return None
        a, b = coef
        return max(1, tokens) * (a + b * load)

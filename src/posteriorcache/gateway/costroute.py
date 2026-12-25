"""Cost-aware, deadline-aware routing over heterogeneous replicas.

Real fleets mix hardware: an H100 pool that is fast and dear next to an older
or spot pool that is slow and cheap, or a hosted API priced per token next to
self-hosted servers. Least-loaded routing ignores price; always-cheapest
routing blows the latency SLO as soon as the cheap pool queues up.

The ``cost_slo`` router policy sends each request to the *cheapest replica
predicted to finish before the request's deadline*, and to the fastest
predicted replica when none can. Its predictions come from one
:class:`LatencyModel` per replica, learned online from the calls it routes.

Latency model: a continuous-batching server gets slower per token as its
batch grows, and past its batch limit calls also queue behind the work
ahead, so each model fits ``latency = a*max_tokens + b*max_tokens*calls +
c*load`` (``load`` is the output tokens in flight on the replica when the
request was sent; ``calls`` is, by default, the mean number of other calls
the request actually shared the replica with over its lifetime, which the
router measures, because the count at send time misses calls that join
later and biases the fit towards a slow idle term) by least squares over
exponentially decayed sums, which tracks drift such as a replica
slowing down or a pool being scaled. Until a replica has ``min_samples``
observations its prediction is ``None`` and the router treats it as feasible,
so new or recovered replicas get explored instead of starved; with
``explore_s`` the router also sends one probe to a replica whose model has
not been fed for that long, so a pessimistic fit cannot starve it. A fixed
safety margin would be wrong for some replica, so the router compares the
deadline with a learned bound instead: the prediction times a quantile of
that replica's recent actual/predicted ratios (split-conformal style).

Batch externality: on a continuous-batching replica a new call slows every
call already in its batch (the ``b*max_tokens*calls`` term), a cost the
newcomer's own prediction does not see. Greedy routing therefore fills cheap
replicas to the edge of the deadline and then pushes the calls already there
past theirs. With ``delay_price`` the router charges each candidate the
seconds of delay it would add to in-flight calls (``b`` times each call's
estimated remaining tokens, see :meth:`LatencyModel.slowdown`), and with
``protect_inflight`` it refuses a replica where that delay would push an
in-flight call that is still on time past its deadline.

The request's deadline comes from :data:`current_deadline`, an absolute time
on the router's clock that the gateway app sets per request from the
``X-PosteriorCache-Deadline-Ms`` header (or its default SLO).
"""

from __future__ import annotations

from collections import deque
from contextvars import ContextVar

from ..calibrate import _solve

current_deadline: ContextVar[float | None] = ContextVar(
    "posteriorcache_deadline", default=None
)


class LatencyModel:
    """Online fit of ``seconds = a*tokens + b*tokens*calls + c*load`` with decay.

    ``tokens`` is the call's own ``max_tokens``; ``calls`` and ``load`` are
    the replica's calls and output tokens already in flight when it was sent.
    ``a`` is the idle seconds per token, ``b`` how much each concurrent call
    slows every token (a bigger decode batch takes longer per step) and ``c``
    the wait per token of work queued ahead. All three are kept non-negative.
    """

    FEATURES = 3

    def __init__(self, decay: float = 0.98, min_samples: int = 5, window: int = 200):
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.decay = decay
        self.min_samples = min_samples
        self.ratios: deque[float] = deque(maxlen=window)  # actual / predicted
        self.n = 0  # raw observation count, for the min_samples gate
        k = self.FEATURES
        self._g = [[0.0] * k for _ in range(k)]  # decayed X^T X
        self._h = [0.0] * k  # decayed X^T y
        self._coef: list[float] | None = None

    @staticmethod
    def _x(tokens: int, calls: int, load: float) -> list[float]:
        t = float(max(1, tokens))
        return [t, t * calls, float(load)]

    def observe(self, seconds: float, tokens: int, calls: int, load: float) -> None:
        if tokens <= 0 or seconds < 0:
            return
        pred = self.predict(tokens, calls, load)
        if pred is not None and pred > 0:
            self.ratios.append(seconds / pred)
        d, x = self.decay, self._x(tokens, calls, load)
        for i, xi in enumerate(x):
            self._h[i] = d * self._h[i] + xi * seconds
            row = self._g[i]
            for j, xj in enumerate(x):
                row[j] = d * row[j] + xi * xj
        self.n += 1
        self._coef = None

    def coefficients(self) -> list[float] | None:
        """``[a, b, c]``, or ``None`` before ``min_samples`` observations.

        Normal equations on unit-scaled features with an active set: a
        feature with a negative coefficient (a replica never gets faster by
        being busier), or one that never varied, is dropped and the rest
        refitted."""
        if self.n < self.min_samples:
            return None
        if self._coef is not None:
            return self._coef
        k = self.FEATURES
        scale = [self._g[i][i] ** 0.5 for i in range(k)]
        active = [i for i in range(k) if scale[i] > 1e-12]
        coef = [0.0] * k
        while active:
            g = [[self._g[i][j] / (scale[i] * scale[j]) for j in active] for i in active]
            h = [self._h[i] / scale[i] for i in active]
            try:
                sol = _solve(g, h)
            except ValueError:
                active.pop()  # collinear: drop the last (most derived) feature
                continue
            coef = [0.0] * k
            for idx, i in enumerate(active):
                coef[i] = sol[idx] / scale[i]
            worst = min(active, key=lambda i: coef[i])
            if coef[worst] >= 0:
                break
            active.remove(worst)
            coef = [0.0] * k
        self._coef = coef
        return coef

    def predict(self, tokens: int, calls: int, load: float) -> float | None:
        """Predicted seconds for a ``tokens``-token call sent while ``calls``
        calls holding ``load`` output tokens are in flight."""
        coef = self.coefficients()
        if coef is None:
            return None
        return sum(c * x for c, x in zip(coef, self._x(tokens, calls, load), strict=True))

    def slowdown(self, remaining_tokens: float) -> float:
        """Seconds one extra concurrent call adds to a call with
        ``remaining_tokens`` tokens still to generate: the fitted batch
        slowdown ``b`` per token times the tokens left (0 before the model
        has ``min_samples`` observations or if no slowdown was measured)."""
        coef = self.coefficients()
        if coef is None:
            return 0.0
        return coef[1] * max(0.0, remaining_tokens)

    def bound(self, tokens: int, calls: int, load: float, quantile: float) -> float | None:
        """A latency the call stays under with about ``quantile`` probability:
        the point prediction times the ``quantile`` of past actual/predicted
        ratios (split-conformal style, so the margin is learned per replica
        instead of a fixed headroom). Until ``min_samples`` ratios exist the
        point prediction is returned as is."""
        pred = self.predict(tokens, calls, load)
        if pred is None or len(self.ratios) < self.min_samples:
            return pred
        ordered = sorted(self.ratios)
        k = min(len(ordered) - 1, int(quantile * len(ordered)))
        return pred * max(ordered[k], 0.0)

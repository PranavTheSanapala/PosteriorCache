"""Replica autoscaling under time-varying load.

LLM traffic is diurnal and bursty, so a fleet sized for the peak sits mostly
idle and one sized for the mean misses its latency SLO at the peak. An
autoscaler adds and removes engine replicas as load moves, but a new replica
is not free: it pays a cold start (loading tens of GB of weights onto the GPU
and warming the engine) during which it costs money and serves nothing.
ServerlessLLM and BlitzScale attack exactly that cold start.

This module replays a request trace through a fleet whose size a
:class:`ScalingPolicy` changes every control interval:

* new replicas become routable ``cold_start_s`` after launch (billed from
  launch);
* removed replicas stop taking new requests and drain what they hold (billed
  until their last request finishes);
* arrivals are routed round-robin over ready replicas. If none is ready the
  request waits for the first replica that becomes ready.

Each replica runs the ordinary single-engine :func:`simulate` on the requests
routed to it, so batching, caching and scheduling behave as elsewhere.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from .costmodel import CostModel
from .metrics import percentile, slo_attainment
from .schedulers import ContinuousBatcher, Scheduler
from .simulator import simulate
from .workload import Request, poisson_workload

RateFn = Callable[[float], float]


def diurnal_rate(base: float, peak: float, period_s: float) -> RateFn:
    """Raised-cosine load curve: ``base`` req/s at t=0, ``peak`` at period/2."""
    if peak < base or base < 0:
        raise ValueError("need 0 <= base <= peak")

    def rate(t: float) -> float:
        return base + (peak - base) * (1 - math.cos(2 * math.pi * t / period_s)) / 2

    return rate


def nonhomogeneous_workload(
    rate_fn: RateFn, duration_s: float, peak_rate: float, seed: int = 0, **kwargs
) -> list[Request]:
    """Poisson arrivals with time-varying rate, by thinning (Lewis-Shedler).

    Draws a homogeneous stream at ``peak_rate`` (which must bound ``rate_fn``)
    and keeps each arrival at time t with probability rate_fn(t) / peak_rate.
    Extra keyword arguments go to :func:`poisson_workload`.
    """
    if peak_rate <= 0:
        raise ValueError("peak_rate must be positive")
    n = int(peak_rate * duration_s * 1.2) + 50
    candidates = poisson_workload(n, peak_rate, seed=seed, **kwargs)
    rng = random.Random(seed + 1)
    kept: list[Request] = []
    for r in candidates:
        if r.arrival_time >= duration_s:
            break
        if rng.random() * peak_rate < rate_fn(r.arrival_time):
            kept.append(replace(r, id=len(kept)))
    return kept


class ScalingPolicy(Protocol):
    def desired(self, now: float, observed_rate: float, current: int) -> int:
        """Replica count wanted at ``now`` given the recent arrival rate."""


@dataclass
class StaticPolicy:
    """Fixed fleet: the provision-for-peak (or for-mean) baseline."""

    replicas: int

    def desired(self, now: float, observed_rate: float, current: int) -> int:
        return self.replicas


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, n))


@dataclass
class ReactivePolicy:
    """Target-utilization scaling on the observed arrival rate (HPA-style).

    ``replica_rate`` is the req/s one replica sustains within SLO. Scale-up is
    immediate; scale-down waits until the lower target has held for
    ``scale_down_cooldown_s`` to avoid flapping.
    """

    replica_rate: float
    target_util: float = 0.8
    min_replicas: int = 1
    max_replicas: int = 64
    scale_down_cooldown_s: float = 60.0
    _below_since: float | None = field(default=None, init=False, repr=False)

    def target(self, rate: float) -> int:
        n = math.ceil(rate / (self.replica_rate * self.target_util))
        return _clamp(n, self.min_replicas, self.max_replicas)

    def desired(self, now: float, observed_rate: float, current: int) -> int:
        want = self.target(observed_rate)
        if want >= current:
            self._below_since = None
            return want
        if self._below_since is None:
            self._below_since = now
        if now - self._below_since >= self.scale_down_cooldown_s:
            return want
        return current


@dataclass
class PredictivePolicy(ReactivePolicy):
    """Scales on a load forecast ``lookahead_s`` ahead (e.g. the cold start).

    ``forecast`` maps time to expected req/s; with the true rate function this
    is the oracle upper bound on what forecasting can buy.
    """

    forecast: RateFn = lambda t: 0.0
    lookahead_s: float = 30.0

    def desired(self, now: float, observed_rate: float, current: int) -> int:
        steps = 4
        rate = max(
            self.forecast(now + self.lookahead_s * i / steps) for i in range(steps + 1)
        )
        return super().desired(now, rate, current)


@dataclass
class _Replica:
    launched_at: float
    ready_at: float
    stopped_at: float | None = None
    requests: list[Request] = field(default_factory=list)


@dataclass
class AutoscaleResult:
    policy: str
    requests: list[Request]
    replica_seconds: float
    dollars: float
    dollars_per_million_tokens: float
    ttft_p50_s: float
    ttft_p99_s: float
    peak_replicas: int
    #: (time, replicas launched and not stopped, replicas ready) per tick.
    timeline: list[tuple[float, int, int]]

    @property
    def replica_hours(self) -> float:
        return self.replica_seconds / 3600

    def slo_attainment(self, ttft_slo_s: float, tpot_slo_s: float | None = None) -> float:
        return slo_attainment(self.requests, ttft_slo_s, tpot_slo_s)


def simulate_autoscaled(
    requests: Sequence[Request],
    policy: ScalingPolicy,
    cost: CostModel | None = None,
    *,
    interval_s: float = 10.0,
    window_s: float = 30.0,
    cold_start_s: float = 30.0,
    initial_replicas: int = 1,
    make_scheduler: Callable[[], Scheduler] = ContinuousBatcher,
    name: str | None = None,
) -> AutoscaleResult:
    """Replay ``requests`` through a fleet resized by ``policy`` every tick."""
    if initial_replicas < 1:
        raise ValueError("need at least one initial replica")
    cost = cost or CostModel()
    ordered = sorted(requests, key=lambda r: r.arrival_time)
    if not ordered:
        raise ValueError("no requests")
    horizon = ordered[-1].arrival_time
    arrivals_at = [r.arrival_time for r in ordered]
    fleet = [_Replica(0.0, 0.0) for _ in range(initial_replicas)]
    timeline: list[tuple[float, int, int]] = []
    rr = 0
    i = 0
    t = 0.0
    while i < len(ordered):
        lo = max(0.0, t - window_s)
        seen = i - bisect.bisect_left(arrivals_at, lo, 0, i)
        rate = seen / (t - lo) if t > lo else 0.0
        live = [p for p in fleet if p.stopped_at is None]
        want = max(1, policy.desired(t, rate, len(live)))
        if want > len(live):
            fleet += [_Replica(t, t + cold_start_s) for _ in range(want - len(live))]
        elif want < len(live):
            # Cancel replicas still starting first, then the newest warm ones.
            victims = sorted(live, key=lambda p: (p.ready_at <= t, -p.launched_at))
            for p in victims[: len(live) - want]:
                p.stopped_at = t
        live = [p for p in fleet if p.stopped_at is None]
        timeline.append((t, len(live), sum(p.ready_at <= t for p in live)))
        end = t + interval_s
        while i < len(ordered) and ordered[i].arrival_time < end:
            r = ordered[i]
            ready = [p for p in live if p.ready_at <= r.arrival_time]
            if ready:
                target = ready[rr % len(ready)]
                rr += 1
            else:
                target = min(live, key=lambda p: p.ready_at)
            target.requests.append(r)
            i += 1
        t = end

    out: list[Request] = []
    replica_s = 0.0
    for p in fleet:
        last = p.stopped_at if p.stopped_at is not None else horizon
        if p.requests:
            # A request routed to a starting replica waits for it to be ready.
            shifted = [
                replace(r, arrival_time=max(r.arrival_time, p.ready_at))
                for r in p.requests
            ]
            arrivals = {r.id: r.arrival_time for r in p.requests}
            done = simulate(shifted, make_scheduler(), cost)
            for r in done:
                r.arrival_time = arrivals[r.id]
            out += done
            last = max(last, max(r.finish_time for r in done if r.finish_time))
        replica_s += max(0.0, last - p.launched_at)
    out.sort(key=lambda r: r.id)

    ttft = [r.first_token_time - r.arrival_time for r in out if r.first_token_time]
    tokens = sum(r.output_len for r in out if r.finish_time is not None)
    dollars = cost.dollars(replica_s)
    return AutoscaleResult(
        policy=name or type(policy).__name__,
        requests=out,
        replica_seconds=replica_s,
        dollars=dollars,
        dollars_per_million_tokens=dollars / tokens * 1e6 if tokens else math.nan,
        ttft_p50_s=percentile(ttft, 50),
        ttft_p99_s=percentile(ttft, 99),
        peak_replicas=max(n for _, n, _ in timeline),
        timeline=timeline,
    )

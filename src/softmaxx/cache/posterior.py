"""Bayesian (posterior-driven) cache admission, the core idea of Softmaxx.

A prefix is worth caching only if it is likely to be requested again before it
would be evicted. We estimate that probability online with a Beta-Bernoulli
model:

* Each time a key (a prefix) is seen, that is a trial. If the same key comes
  back within ``horizon`` seconds the trial is a success, otherwise a failure.
* Every traffic category ("chat", "batch-api", ...) has its own Beta posterior
  over the reuse probability, so a never-seen key borrows strength from its
  category (an empirical-Bayes prior). This is the workload-aware idea from
  Wang et al., "KVCache Cache in the Wild" (USENIX ATC 2025).
* A key's own history then updates that prior: posterior
  ``Beta(m * p_cat + s_key, m * (1 - p_cat) + f_key)``, with prior strength ``m``.

:class:`PosteriorAdmissionCache` wraps any cache and only inserts a prefix when
the posterior mean (or a Thompson sample) clears a threshold.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from ..recent import RecentDict
from ..workload import Request


@dataclass
class BetaPosterior:
    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def update(self, success: bool) -> None:
        if success:
            self.alpha += 1
        else:
            self.beta += 1

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)


class ReuseModel:
    """Online estimate of P(key is reused within ``horizon`` seconds).

    ``max_keys`` limits how many keys have a history of their own. Past it, the
    one not heard of for longest is judged by its category again, like a new one.
    Without it the model grows with every key it ever sees. ``max_categories``
    does the same for categories, whose names may come from clients.
    """

    def __init__(self, horizon: float = 60.0, prior_strength: float = 4.0, max_keys: int | None = None,
                 max_categories: int | None = None):
        if horizon <= 0 or prior_strength <= 0:
            raise ValueError("horizon and prior_strength must be positive")
        self.horizon = horizon
        self.prior_strength = prior_strength
        self.max_keys = max_keys
        self.categories: RecentDict[str, BetaPosterior] = RecentDict(max_categories)
        self._keys: dict[Hashable, list[int]] = {}  # key -> [successes, failures]
        self._open: dict[Hashable, tuple[float, str]] = {}  # key -> (seen at, category)
        self._expiry: deque[tuple[float, Hashable]] = deque()
        # category -> [sum of reuse gaps, count]
        self._gaps: RecentDict[str, list[float]] = RecentDict(max_categories)

    @property
    def records(self) -> int:
        """How many keys have a history of their own, at most ``max_keys``."""
        return len(self._keys)

    def observe(self, key: Hashable, category: str, now: float) -> None:
        """Record that ``key`` was requested at time ``now``."""
        self._expire(now)
        opened = self._open.get(key)
        if opened is not None:
            gap = now - opened[0]
            success = gap <= self.horizon
            if success:
                stats = self._gaps.use(opened[1], lambda: [0.0, 0])
                stats[0] += gap
                stats[1] += 1
            self._close(key, opened[1], success=success)
        self._open[key] = (now, category)
        self._expiry.append((now, key))

    def probability(self, key: Hashable, category: str) -> BetaPosterior:
        """Posterior over the reuse probability of ``key``."""
        cat = self.categories.get(category, BetaPosterior())
        s, f = self._keys.get(key, (0, 0))
        m = self.prior_strength
        return BetaPosterior(m * cat.mean + s, m * (1 - cat.mean) + f)

    def mean_gap(self, category: str) -> float:
        """Mean observed reuse gap (seconds) of ``category``'s successful reuses.

        Defaults to half the horizon until the category has a reuse on record.
        """
        stats = self._gaps.get(category)
        if not stats or stats[1] == 0:
            return self.horizon / 2
        return max(stats[0] / stats[1], 1e-6)

    def _expire(self, now: float) -> None:
        while self._expiry and now - self._expiry[0][0] > self.horizon:
            seen, key = self._expiry.popleft()
            opened = self._open.get(key)
            if opened is not None and opened[0] == seen:
                del self._open[key]
                self._close(key, opened[1], success=False)

    def _close(self, key: Hashable, category: str, success: bool) -> None:
        self.categories.use(category, BetaPosterior).update(success)
        counts = self._keys.pop(key, None) or [0, 0]
        counts[0 if success else 1] += 1
        self._keys[key] = counts  # last, so the first is the one to forget
        if self.max_keys is not None and len(self._keys) > self.max_keys:
            del self._keys[next(iter(self._keys))]


def prefix_key(request: Request) -> Hashable:
    return request.prefix_id


class PosteriorAdmissionCache:
    """Wraps a prefix cache and admits only prefixes likely to be reused."""

    def __init__(
        self,
        inner,
        *,
        threshold: float = 0.5,
        horizon: float = 60.0,
        prior_strength: float = 4.0,
        thompson: bool = False,
        key: Callable[[Request], Hashable] = prefix_key,
        seed: int = 0,
        keep_shared_prefix: bool = False,
    ):
        """
        Args:
            keep_shared_prefix: when a request is rejected, still cache its
                shared prefix (``prompt_tokens[:prefix_len]``, e.g. the system
                prompt) in token-level inner caches; only the private tail is
                gated. Without it, rejecting one-shot traffic also stops the
                system prompts it shares with other traffic from being cached.
        """
        self.keep_shared_prefix = keep_shared_prefix
        self.inner = inner
        self.threshold = threshold
        self.thompson = thompson
        self.key = key
        self.model = ReuseModel(horizon, prior_strength)
        self.rng = random.Random(seed)
        self.admitted = 0
        self.rejected = 0
        self._rejected_ids: set[int] = set()

    def lookup(self, request: Request, now: float) -> int:
        self.model.observe(self.key(request), request.category, now)
        return self.inner.lookup(request, now)

    def insert(self, request: Request, now: float) -> None:
        posterior = self.model.probability(self.key(request), request.category)
        p = posterior.sample(self.rng) if self.thompson else posterior.mean
        if p >= self.threshold:
            self.admitted += 1
            self.inner.insert(request, now)
        else:
            self.rejected += 1
            self._rejected_ids.add(request.id)
            insert_tokens = getattr(self.inner, "insert_tokens", None)
            if (
                self.keep_shared_prefix
                and insert_tokens is not None
                and request.prompt_tokens is not None
                and request.prefix_len > 0
            ):
                insert_tokens(request.prompt_tokens[: request.prefix_len], now)

    def release(self, request: Request, now: float) -> None:
        if request.id in self._rejected_ids:
            # Not admitted: don't let the inner cache store this turn's history
            # (prompt + reply) on release either.
            self._rejected_ids.discard(request.id)
            return
        release = getattr(self.inner, "release", None)
        if release is not None:
            release(request, now)

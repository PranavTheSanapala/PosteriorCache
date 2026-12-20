"""Verified semantic caching: learn when a near-duplicate is safe to serve.

A fixed cosine threshold is the weak spot of semantic caches. Set it low and
"convert 5 km to miles" answers "convert 5 miles to km"; set it high and
harmless paraphrases miss. The right cut-off differs by traffic type, so no
single number is correct (vCache, arXiv:2502.03771).

``VerifiedThreshold`` learns the cut-off online, per category and per
similarity bin, from labels the gateway gets for free:

* A candidate the posterior is not yet sure about is treated as a miss. The
  backend answers anyway, and the gateway compares that answer with the
  cached one: equivalent means the bin would have been a correct hit.
* A small ``audit_rate`` of confident candidates is also sent upstream and
  labelled the same way, so a bin that turns bad is noticed.

Correctness grows with similarity, so the decision for a candidate in bin b
pools the labels of every bin at or above b: that is the error rate a
threshold at b would actually have. A Beta posterior over those pooled
labels must have its lower credible bound above ``1 - max_error``, and bin b
itself must have at least ``min_bin_labels`` labels with an empirical error
no worse than ``bin_slack * max_error`` (so a bad bin is never carried by
good bins above it). The user picks an error budget, not a threshold.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from .backends import ChatResponse

_WORD = re.compile(r"\w+")

Judge = Callable[[ChatResponse, ChatResponse], bool]


def response_text(response: ChatResponse) -> str:
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def text_equivalent(min_jaccard: float = 0.8) -> Judge:
    """Default judge: two answers agree when their word sets overlap by at
    least ``min_jaccard``. Swap in an embedding or LLM judge for prose."""

    def judge(a: ChatResponse, b: ChatResponse) -> bool:
        wa = set(_WORD.findall(response_text(a).lower()))
        wb = set(_WORD.findall(response_text(b).lower()))
        if not wa and not wb:
            return True
        return len(wa & wb) / len(wa | wb) >= min_jaccard

    return judge


@dataclass
class BinStats:
    correct: float = 0.0
    wrong: float = 0.0

    def lower_bound(self, z: float, prior: tuple[float, float]) -> float:
        a, b = prior[0] + self.correct, prior[1] + self.wrong
        mean = a / (a + b)
        var = a * b / ((a + b) ** 2 * (a + b + 1))
        return mean - z * math.sqrt(var)


class VerifiedThreshold:
    """Decide serve / verify for a semantic candidate at similarity ``sim``.

    ``min_sim`` is the lowest similarity ever considered; [min_sim, 1] is cut
    into bins of ``bin_width``. ``z`` sets the credible bound (1.645 is a
    one-sided 95% bound under a normal approximation). ``prior`` is the Beta
    prior on P(correct); the default (1, 1) is uniform, so nothing is served
    until a bin has evidence.
    """

    def __init__(
        self,
        max_error: float = 0.02,
        min_sim: float = 0.7,
        bin_width: float = 0.02,
        z: float = 1.645,
        audit_rate: float = 0.02,
        prior: tuple[float, float] = (1.0, 1.0),
        min_bin_labels: int = 5,
        bin_slack: float = 4.0,
        judge: Judge | None = None,
        rng: random.Random | None = None,
    ):
        if not 0 < max_error < 1:
            raise ValueError("max_error must be in (0, 1)")
        if not 0 <= min_sim < 1:
            raise ValueError("min_sim must be in [0, 1)")
        self.max_error = max_error
        self.min_sim = min_sim
        self.bin_width = bin_width
        self.z = z
        self.audit_rate = audit_rate
        self.prior = prior
        self.min_bin_labels = min_bin_labels
        self.bin_slack = bin_slack
        self.judge = judge or text_equivalent()
        self.rng = rng or random.Random(0)
        self.bins: dict[tuple[str, int], BinStats] = {}
        self.decisions = {"serve": 0, "verify": 0, "audit": 0}
        self.labels = {"correct": 0, "wrong": 0}

    def bin_of(self, sim: float) -> int:
        # The epsilon keeps a similarity a few ulps below a bin edge (e.g. a
        # cosine of 0.9999999999999996 for identical texts) in that edge's bin,
        # so binning does not depend on float summation order.
        eps = 1e-9
        top = int((1.0 - self.min_sim) / self.bin_width + eps)
        return min(top, max(0, int((sim - self.min_sim) / self.bin_width + eps)))

    def confident(self, category: str, sim: float) -> bool:
        return self._bin_ok(category, self.bin_of(sim))

    def _bin_ok(self, category: str, b: int) -> bool:
        own = self.bins.get((category, b))
        if own is None or own.correct + own.wrong < self.min_bin_labels:
            return False
        if own.wrong > self.bin_slack * self.max_error * (own.correct + own.wrong):
            return False
        pooled = BinStats()
        for (c, j), s in self.bins.items():
            if c == category and j >= b:
                pooled.correct += s.correct
                pooled.wrong += s.wrong
        return pooled.lower_bound(self.z, self.prior) >= 1.0 - self.max_error

    def decide(self, category: str, sim: float) -> str:
        """"serve" (answer from cache), "verify" (not sure yet: go upstream
        and label) or "audit" (confident, but spot-checked upstream)."""
        if self.confident(category, sim):
            decision = "audit" if self.rng.random() < self.audit_rate else "serve"
        else:
            decision = "verify"
        self.decisions[decision] += 1
        return decision

    def observe(self, category: str, sim: float, cached: ChatResponse, fresh: ChatResponse) -> bool:
        """Label a candidate with the backend's fresh answer."""
        ok = self.judge(cached, fresh)
        stats = self.bins.setdefault((category, self.bin_of(sim)), BinStats())
        if ok:
            stats.correct += 1
        else:
            stats.wrong += 1
        self.labels["correct" if ok else "wrong"] += 1
        return ok

    def thresholds(self) -> dict[str, float | None]:
        """Lowest similarity each category currently serves (None: none)."""
        out: dict[str, float | None] = {}
        for cat in sorted({c for c, _ in self.bins}):
            served = [b for (c, b) in self.bins if c == cat and self._bin_ok(cat, b)]
            out[cat] = round(self.min_sim + min(served) * self.bin_width, 4) if served else None
        return out

    def state_dict(self) -> dict:
        """Learned evidence as plain JSON: the bin grid and per-bin labels.

        Settings (error budget, z, audit rate) are not included: they come
        from the gateway's configuration at startup, so a restart can tighten
        the budget and still reuse every label."""
        return {
            "min_sim": self.min_sim,
            "bin_width": self.bin_width,
            "bins": [[c, b, s.correct, s.wrong] for (c, b), s in sorted(self.bins.items())],
        }

    def load_state(self, state: dict, weight: float = 1.0) -> int:
        """Add labels saved by :meth:`state_dict`, each counted ``weight``
        times (below 1 discounts old evidence, for example after a model
        upgrade). Labels already learned are kept. A different bin grid is
        rejected: its bins would mean other similarities. Returns the number
        of bins restored."""
        if not 0 <= weight <= 1:
            raise ValueError("weight must be in [0, 1]")
        if (
            not math.isclose(float(state["min_sim"]), self.min_sim)
            or not math.isclose(float(state["bin_width"]), self.bin_width)
        ):
            raise ValueError(
                f"verifier state uses bins from {state['min_sim']} by {state['bin_width']},"
                f" not {self.min_sim} by {self.bin_width}"
            )
        restored = 0
        for category, b, correct, wrong in state["bins"]:
            if weight == 0:
                break
            stats = self.bins.setdefault((str(category), int(b)), BinStats())
            stats.correct += weight * float(correct)
            stats.wrong += weight * float(wrong)
            restored += 1
        return restored

    def stats(self) -> dict:
        return {
            "max_error": self.max_error,
            "decisions": dict(self.decisions),
            "labels": dict(self.labels),
            "thresholds": self.thresholds(),
        }

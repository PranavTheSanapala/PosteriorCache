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

from .audio import message_text
from .backends import ChatResponse

_WORD = re.compile(r"\w+")

Judge = Callable[[ChatResponse, ChatResponse], bool]


def response_text(response: ChatResponse) -> str:
    try:
        return message_text(response["choices"][0]["message"])
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """Numbers in ``text``, normalised ("1,000.50" and "1000.5" match)."""
    out = set()
    for raw in _NUMBER.findall(text):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        out.add(f"{value:.6g}")
    return out


def numbers_agree(a: str, b: str) -> bool:
    """True when the numbers of one answer are a subset of the other's.

    Answers often restate the question's numbers ("5 km is 3.11 miles" vs
    "That's 3.11 miles"), so a subset is enough; two different results
    ("3.11 miles" vs "9.32 miles") are not."""
    na, nb = numbers_in(a), numbers_in(b)
    return na <= nb or nb <= na


def text_equivalent(min_jaccard: float = 0.8, numbers: bool = False) -> Judge:
    """Word-set judge: two answers agree when their word sets overlap by at
    least ``min_jaccard`` (and, with ``numbers``, their numbers agree).

    Fine when the backend answers deterministically; with sampling,
    rewordings of one answer fall under the cut-off, so see
    :class:`IdfJudge` for prose."""

    def judge(a: ChatResponse, b: ChatResponse) -> bool:
        ta, tb = response_text(a), response_text(b)
        if numbers and not numbers_agree(ta, tb):
            return False
        wa = set(_WORD.findall(ta.lower()))
        wb = set(_WORD.findall(tb.lower()))
        if not wa and not wb:
            return True
        return len(wa & wb) / len(wa | wb) >= min_jaccard

    judge.name = "jaccard"  # type: ignore[attr-defined]
    return judge


def embedding_equivalent(
    embed: Callable[[str], dict[int, float]] | None = None,
    min_cosine: float = 0.8,
    numbers: bool = True,
) -> Judge:
    """Two answers agree when their embeddings have cosine >= ``min_cosine``
    and their numbers agree. ``embed`` is any text -> sparse unit vector
    function (the semantic cache's embedder protocol); the default is the
    dependency-free character n-gram embedder."""
    from .semantic import NgramEmbedder, cosine

    embed = embed or NgramEmbedder()

    def judge(a: ChatResponse, b: ChatResponse) -> bool:
        ta, tb = response_text(a), response_text(b)
        if numbers and not numbers_agree(ta, tb):
            return False
        if not ta.strip() and not tb.strip():
            return True
        return cosine(embed(ta), embed(tb)) >= min_cosine

    judge.name = "embedding"  # type: ignore[attr-defined]
    return judge


class IdfJudge:
    """Judge answers by the words that carry their meaning.

    Answers to related prompts share boilerplate ("Open Settings, then ...")
    and differ in a few words ("password" vs "email"), so plain word or
    n-gram overlap calls different answers equivalent and rewordings of one
    answer different. ``IdfJudge`` learns document frequencies online from
    every distinct answer it sees and compares TF-IDF vectors: boilerplate
    shared by most answers weighs little, distinctive words weigh a lot.
    Numbers must also agree (``numbers``). Until ``min_docs`` answers have
    been seen it falls back to exact text equality, so early labels are
    conservative rather than wrong. ``max_docs`` bounds the dedup set.
    """

    name = "idf"

    def __init__(
        self,
        min_cosine: float = 0.6,
        numbers: bool = True,
        min_docs: int = 20,
        max_docs: int = 100_000,
    ):
        if not 0 < min_cosine <= 1:
            raise ValueError("min_cosine must be in (0, 1]")
        self.min_cosine = min_cosine
        self.numbers = numbers
        self.min_docs = min_docs
        self.max_docs = max_docs
        self.df: dict[str, int] = {}
        self.docs = 0
        self._seen: dict[int, None] = {}

    def _words(self, text: str) -> set[str]:
        return set(_WORD.findall(text.lower()))

    def learn(self, text: str) -> None:
        key = hash(text)
        if key in self._seen:
            return
        self._seen[key] = None
        if len(self._seen) > self.max_docs:
            self._seen.pop(next(iter(self._seen)))
        self.docs += 1
        for w in self._words(text):
            self.df[w] = self.df.get(w, 0) + 1

    def idf(self, word: str) -> float:
        return math.log((1 + self.docs) / (1 + self.df.get(word, 0))) + 1.0

    def similarity(self, a: str, b: str) -> float:
        wa, wb = self._words(a), self._words(b)
        if not wa and not wb:
            return 1.0
        weight = {w: self.idf(w) ** 2 for w in wa | wb}
        dot = math.fsum(weight[w] for w in wa & wb)
        na = math.sqrt(math.fsum(weight[w] for w in wa))
        nb = math.sqrt(math.fsum(weight[w] for w in wb))
        return dot / (na * nb) if na and nb else 0.0

    def __call__(self, a: ChatResponse, b: ChatResponse) -> bool:
        ta, tb = response_text(a), response_text(b)
        self.learn(ta)
        self.learn(tb)
        if self.numbers and not numbers_agree(ta, tb):
            return False
        if self.docs < self.min_docs:
            return ta.strip() == tb.strip()
        return self.similarity(ta, tb) >= self.min_cosine


_STOPWORD_TEXT = (
    "a an the i im me my mine you your we our it its this that these those to of in on"
    " for and or but is are was be been do does did how can could would should what whats"
    " which way want need please hi hello hey thanks thank with into from by at as"
    " about many much some any so just get"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


class AnchoredJudge:
    """Judge with the prompts: do the answers treat what differs between
    the two prompts the same way?

    The words that tell the cached prompt from the new one (their symmetric
    difference, minus stopwords) are the anchors. "reset my password" vs
    "change my password" has anchors {reset, change}; a cached answer that
    says "reset" and a fresh one that says "change" disagree. A rewording
    ("how can I reset my password please") has no anchor that either answer
    mentions, so any rewording of the fresh answer agrees: sampling noise is
    not a wrong hit. Numbers must also agree (see :func:`numbers_agree`).

    The verifier passes the prompts when the judge has ``uses_prompts``.
    Called without them, it falls back to ``fallback`` (word-set Jaccard by
    default). This is the verifier's default judge.
    """

    name = "anchored"
    uses_prompts = True

    def __init__(self, fallback: Judge | None = None, stopwords: frozenset[str] = _STOPWORDS):
        self.fallback = fallback or text_equivalent()
        self.stopwords = stopwords

    def anchors(self, prompt_a: str, prompt_b: str) -> set[str]:
        wa = set(_WORD.findall(prompt_a.lower()))
        wb = set(_WORD.findall(prompt_b.lower()))
        return {w for w in wa ^ wb if w not in self.stopwords}

    def __call__(
        self, a: ChatResponse, b: ChatResponse, prompts: tuple[str, str] | None = None
    ) -> bool:
        if prompts is None:
            return self.fallback(a, b)
        ta, tb = response_text(a), response_text(b)
        if not numbers_agree(ta, tb):
            return False
        words_a = set(_WORD.findall(ta.lower()))
        words_b = set(_WORD.findall(tb.lower()))
        return all((w in words_a) == (w in words_b) for w in self.anchors(*prompts))


JUDGES = ("jaccard", "embedding", "idf", "anchored")


def make_judge(name: str, min_sim: float | None = None) -> Judge:
    """Build a judge by name (see ``JUDGES``); ``min_sim`` overrides its
    cut-off (Jaccard, cosine or TF-IDF cosine; for "anchored", the cut-off
    of its Jaccard fallback)."""
    if name == "jaccard":
        return text_equivalent(min_sim if min_sim is not None else 0.8)
    if name == "embedding":
        return embedding_equivalent(min_cosine=min_sim if min_sim is not None else 0.8)
    if name == "idf":
        return IdfJudge(min_cosine=min_sim if min_sim is not None else 0.6)
    if name == "anchored":
        return AnchoredJudge(text_equivalent(min_sim if min_sim is not None else 0.8))
    raise ValueError(f"unknown judge {name!r}; choose from {', '.join(JUDGES)}")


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
        self.judge = judge or AnchoredJudge()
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

    def observe(
        self,
        category: str,
        sim: float,
        cached: ChatResponse,
        fresh: ChatResponse,
        prompts: tuple[str, str] | None = None,
    ) -> bool:
        """Label a candidate with the backend's fresh answer. ``prompts`` is
        (cached prompt, new prompt), passed to judges with ``uses_prompts``."""
        if prompts is not None and getattr(self.judge, "uses_prompts", False):
            ok = self.judge(cached, fresh, prompts)  # type: ignore[call-arg]
        else:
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
            "judge": getattr(self.judge, "name", type(self.judge).__name__),
            "decisions": dict(self.decisions),
            "labels": dict(self.labels),
            "thresholds": self.thresholds(),
        }

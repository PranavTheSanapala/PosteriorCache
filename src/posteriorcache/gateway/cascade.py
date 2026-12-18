"""Model cascade: answer with a cheap model first, escalate to a strong one.

FrugalGPT-style cascades send every request to a small model and escalate to
a large one when the small answer looks unreliable. That wastes a small call
(and its latency) on every request the small model was never going to handle.
:class:`CascadeBackend` keeps a Beta posterior per request category over "the
small model's answer is accepted" and only tries the small model when that is
expected to be cheaper::

    try small  iff  c_small + (1 - p) * c_large < c_large  iff  p > c_small / c_large

where ``p`` is a Thompson sample from the category's posterior, so categories
that look hopeless are still re-tested now and then. Acceptance is judged on
the small reply itself: it must finish normally, be non-empty and, when the
backend returns token logprobs, have a mean logprob above a threshold.

The request category comes from the gateway's ``X-PosteriorCache-Category``
header via :data:`current_category`, which the app sets per request.
"""

from __future__ import annotations

import random
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

from .backends import Backend, ChatRequest, ChatResponse

current_category: ContextVar[str] = ContextVar("posteriorcache_category", default="default")

CASCADE_POLICIES = ("posterior", "cascade", "large", "small")


def mean_logprob(response: ChatResponse) -> float | None:
    """Mean token logprob of the first choice, or None if not returned."""
    choices = response.get("choices") or [{}]
    content = (choices[0].get("logprobs") or {}).get("content") or []
    values = [t["logprob"] for t in content if isinstance(t, dict) and "logprob" in t]
    return sum(values) / len(values) if values else None


def default_accept(response: ChatResponse, min_logprob: float = -1.0) -> bool:
    """Accept a small-model reply that stopped normally, said something and,
    if logprobs came back, was confident on average."""
    choices = response.get("choices") or []
    if not choices:
        return False
    choice = choices[0]
    if choice.get("finish_reason") not in (None, "stop"):
        return False
    if not ((choice.get("message") or {}).get("content") or "").strip():
        return False
    lp = mean_logprob(response)
    return lp is None or lp >= min_logprob


@dataclass
class _Posterior:
    a: float
    b: float

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)


class CascadeBackend:
    """Route between a small and a large backend.

    Requests whose ``model`` is ``alias`` (or every request when ``alias`` is
    None) go through the cascade; a request naming ``small_model`` goes to the
    small backend, any other model to the large one unchanged.

    ``cost_ratio`` is the small model's price per token over the large one's.
    ``policy`` is ``posterior`` (the decision above), ``cascade`` (always try
    small first), ``large`` or ``small`` (one model only, for baselines).
    """

    def __init__(
        self,
        small: Backend,
        large: Backend,
        small_model: str | None = None,
        large_model: str | None = None,
        alias: str | None = "auto",
        cost_ratio: float = 0.1,
        policy: str = "posterior",
        min_logprob: float = -1.0,
        accept: Callable[[ChatResponse], bool] | None = None,
        prior: tuple[float, float] = (1.0, 1.0),
        decay: float = 1.0,
        seed: int | None = 0,
    ):
        if policy not in CASCADE_POLICIES:
            raise ValueError(f"policy must be one of {CASCADE_POLICIES}, not {policy!r}")
        if not 0 < cost_ratio < 1:
            raise ValueError("cost_ratio must be between 0 and 1")
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        self.small, self.large = small, large
        self.small_model, self.large_model = small_model, large_model
        self.alias = alias
        self.cost_ratio = cost_ratio
        self.policy = policy
        self.accept = accept or (lambda r: default_accept(r, min_logprob))
        self.prior = prior
        self.decay = decay
        self.rng = random.Random(seed)
        self.posteriors: dict[str, _Posterior] = {}
        self.counts = {
            "requests": 0,
            "passthrough": 0,
            "small_tried": 0,
            "small_accepted": 0,
            "escalated": 0,
            "direct_large": 0,
        }
        self.small_tokens = 0
        self.large_tokens = 0

    # -- decision -------------------------------------------------------
    def _posterior(self, category: str) -> _Posterior:
        if category not in self.posteriors:
            self.posteriors[category] = _Posterior(*self.prior)
        return self.posteriors[category]

    def should_try_small(self, category: str) -> bool:
        if self.policy == "large":
            return False
        if self.policy in ("cascade", "small"):
            return True
        post = self._posterior(category)
        return self.rng.betavariate(post.a, post.b) > self.cost_ratio

    def observe(self, category: str, accepted: bool) -> None:
        post = self._posterior(category)
        pa, pb = self.prior
        post.a = pa + self.decay * (post.a - pa) + accepted
        post.b = pb + self.decay * (post.b - pb) + (not accepted)

    # -- routing --------------------------------------------------------
    def _with_model(self, body: ChatRequest, model: str | None, logprobs: bool = False) -> dict:
        out = dict(body)
        if model is not None:
            out["model"] = model
        if logprobs:
            out.setdefault("logprobs", True)
        return out

    def _cascaded(self, body: ChatRequest) -> bool:
        if self.alias is None or body.get("model") == self.alias:
            return True
        self.counts["passthrough"] += 1
        return False

    def _pick_direct(self, body: ChatRequest) -> Backend:
        named_small = self.small_model is not None and body.get("model") == self.small_model
        return self.small if named_small else self.large

    @staticmethod
    def _tokens(response: ChatResponse) -> int:
        return int((response.get("usage") or {}).get("total_tokens") or 0)

    async def _try_small(self, body: ChatRequest, category: str) -> ChatResponse | None:
        """Ask the small model; return its reply if accepted, else None."""
        self.counts["small_tried"] += 1
        reply = await self.small.complete(self._with_model(body, self.small_model, logprobs=True))
        self.small_tokens += self._tokens(reply)
        ok = self.policy == "small" or self.accept(reply)
        self.observe(category, ok)
        if ok:
            self.counts["small_accepted"] += 1
            if not body.get("logprobs"):
                for choice in reply.get("choices") or []:
                    choice.pop("logprobs", None)
            return reply
        self.counts["escalated"] += 1
        return None

    async def complete(self, body: ChatRequest) -> ChatResponse:
        self.counts["requests"] += 1
        if not self._cascaded(body):
            backend = self._pick_direct(body)
            reply = await backend.complete(body)
            if backend is self.large:
                self.large_tokens += self._tokens(reply)
            else:
                self.small_tokens += self._tokens(reply)
            return reply
        category = current_category.get()
        if self.should_try_small(category):
            reply = await self._try_small(body, category)
            if reply is not None:
                return reply
        else:
            self.counts["direct_large"] += 1
        reply = await self.large.complete(self._with_model(body, self.large_model))
        self.large_tokens += self._tokens(reply)
        return reply

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Streams cannot be judged before they are sent, so a small attempt
        is made as a plain call and replayed as chunks if accepted; otherwise
        the large model's stream is relayed."""
        from .streaming import response_to_chunks

        self.counts["requests"] += 1
        if not self._cascaded(body):
            async for chunk in self._pick_direct(body).stream(body):
                yield chunk
            return
        category = current_category.get()
        if self.should_try_small(category):
            plain = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
            reply = await self._try_small(plain, category)
            if reply is not None:
                for chunk in response_to_chunks(reply):
                    yield chunk
                return
        else:
            self.counts["direct_large"] += 1
        async for chunk in self.large.stream(self._with_model(body, self.large_model)):
            yield chunk

    # -- reporting ------------------------------------------------------
    def relative_cost(self) -> float:
        """Token spend in large-model units (small tokens x cost_ratio)."""
        return self.large_tokens + self.cost_ratio * self.small_tokens

    def cascade_stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "cost_ratio": self.cost_ratio,
            **self.counts,
            "small_tokens": self.small_tokens,
            "large_tokens": self.large_tokens,
            "relative_cost": round(self.relative_cost(), 1),
            "acceptance": {c: round(p.mean, 4) for c, p in sorted(self.posteriors.items())},
        }

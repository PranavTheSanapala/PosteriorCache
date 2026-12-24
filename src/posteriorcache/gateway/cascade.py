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

Confidence says nothing about format, so a request with a ``response_format``
or tools also has its small reply checked against the schema (see
:mod:`.formats`). Such requests have their own posteriors, ``faq:json`` and
``faq:tools`` beside ``faq``: a model that chats well but cannot keep to a
schema stops being asked for JSON, and is still asked to chat.

Streams: by default (``stream_commit_tokens=0``) a small attempt for a
streamed request is made as a plain call and replayed only once accepted, so
the client's first token waits for the whole small reply. With
``stream_commit_tokens=N`` the small reply is streamed with logprobs and held
back only until N tokens have been seen: if their mean logprob clears the bar
the buffer is flushed and the rest is relayed live (the cascade has committed
to the small model), otherwise the small stream is cut off and the large
model's stream is relayed. Confident answers then reach the client after
about N tokens instead of the full reply, and hopeless ones stop wasting
small-model decode time after N tokens. JSON and tool calls can only be checked
once complete, so they are held back to the end; an unsure start, or one that
cannot be JSON, still cuts them off early.

A small model that cannot answer never costs the client its answer. When its
server refuses the request (a prompt too long for it, an option it does not
know) the large model gets it, and if that one accepts, the category's
posterior counts a rejection. When the server itself is in trouble (no
connection, timeout, 5xx, 429, or a status that would hit every request, such
as a wrong key or model name) the large model answers too, but the posterior
learns nothing: an outage says nothing about answer quality. After
``fail_threshold`` such failures in a row the small model is left alone for
``pause_s`` seconds, then one request at a time tests it until one gets
through. Only a small stream that breaks after it was committed still fails,
because the client has already seen part of it.

A server that accepts a request and then says nothing would hold it for the
whole timeout. So once the small model has kept a request waiting ``patience``
times as long as it usually does (its 95th percentile for that category), the
large model is started beside it and the first acceptable answer wins. If that
is the large model's, the small call is dropped and counts as a server failure,
which is how a silent server gets paused long before its first timeout.

The request category comes from the gateway's ``X-PosteriorCache-Category``
header via :data:`current_category`, which the app sets per request.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .backends import (
    Backend,
    ChatRequest,
    ChatResponse,
    approx_tokens,
    list_models,
    prompt_text,
)
from .errors import log_failure
from .formats import cannot_be_json, format_problem, wanted_format
from .hedging import HedgePolicy

current_category: ContextVar[str] = ContextVar("posteriorcache_category", default="default")

CASCADE_POLICIES = ("posterior", "cascade", "large", "small")


def mean_logprob(response: ChatResponse) -> float | None:
    """Mean token logprob of the first choice, or None if not returned."""
    choices = response.get("choices") or [{}]
    content = (choices[0].get("logprobs") or {}).get("content") or []
    values = [t["logprob"] for t in content if isinstance(t, dict) and "logprob" in t]
    return sum(values) / len(values) if values else None


def default_accept(response: ChatResponse, min_logprob: float = -1.0) -> bool:
    """Accept a small-model reply that stopped normally, said something or
    called a tool and, if logprobs came back, was confident on average."""
    choices = response.get("choices") or []
    if not choices:
        return False
    choice = choices[0]
    message = choice.get("message") or {}
    calls_tools = bool(message.get("tool_calls"))
    if choice.get("finish_reason") not in (None, "stop", *(["tool_calls"] if calls_tools else [])):
        return False
    if not calls_tools and not (message.get("content") or "").strip():
        return False
    lp = mean_logprob(response)
    return lp is None or lp >= min_logprob


def is_refusal(exc: BaseException) -> bool:
    """True when a model server turned down this one request, rather than
    being down, overloaded or misconfigured for all of them."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status is not None and 400 <= status < 500 and status not in _SERVER_WIDE


# 4xx statuses that are not about the request: the gateway's credentials, an
# unknown model or path, a timeout, a rate limit.
_SERVER_WIDE = (401, 403, 404, 407, 408, 429)

# Small replies to see before judging one of them overdue.
PATIENCE_SAMPLES = 20


class _SmallRefused(Exception):
    """The small model's server refused the request; ask the large one."""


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

    ``check_formats=False`` skips the schema checks, for a small model whose
    server already enforces schemas: JSON then streams as early as text does.

    ``fail_threshold`` consecutive server failures pause the small model for
    ``pause_s`` seconds (``clock`` tells the time). The ``small`` policy has no
    large model to fall back on, so there errors reach the client.

    ``patience`` starts the large model beside a small one that has been silent
    for that many times its usual wait, and for at least ``min_patience_s``
    (0 = never: wait for the small model's timeout). What is usual is learned,
    so nothing is started early before ``PATIENCE_SAMPLES`` replies were seen.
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
        stream_commit_tokens: int = 0,
        check_formats: bool = True,
        fail_threshold: int = 3,
        pause_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        patience: float = 2.0,
        min_patience_s: float = 0.25,
    ):
        if policy not in CASCADE_POLICIES:
            raise ValueError(f"policy must be one of {CASCADE_POLICIES}, not {policy!r}")
        if not 0 < cost_ratio < 1:
            raise ValueError("cost_ratio must be between 0 and 1")
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        if stream_commit_tokens < 0:
            raise ValueError("stream_commit_tokens must be >= 0")
        if fail_threshold < 1 or pause_s < 0:
            raise ValueError("fail_threshold must be >= 1 and pause_s >= 0")
        if patience != 0 and not patience >= 1:
            raise ValueError("patience must be 0 (off) or >= 1")
        self.patience, self.min_patience_s = patience, min_patience_s
        # How long the small model keeps requests waiting, by (what for,
        # category), and by (what for, None) for categories still unknown.
        self._waits: dict[tuple[str, str | None], HedgePolicy] = {}
        self.fail_threshold, self.pause_s, self.clock = fail_threshold, pause_s, clock
        self.small_faults = 0  # server failures since the small model last replied
        self.paused_until = 0.0
        self.stream_commit_tokens = stream_commit_tokens
        self.check_formats = check_formats
        self.min_logprob = min_logprob
        self.small, self.large = small, large
        self.small_model, self.large_model = small_model, large_model
        self.alias = alias
        if hasattr(large, "embed") or hasattr(small, "embed"):
            self.embed = self._embed  # only advertised when a tier serves embeddings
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
            "format_rejected": 0,
            "direct_large": 0,
            "small_refused": 0,
            "small_failed": 0,
            "small_paused": 0,
            "small_overtaken": 0,
            "large_early": 0,
            "stream_committed": 0,
            "stream_aborted": 0,
            "embed_small": 0,
            "embed_large": 0,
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

    def _wants_small(self, category: str) -> bool:
        """Whether this request starts at the small model: its category is
        worth a try and the server is not paused."""
        if self.should_try_small(category):
            if self._small_available():
                return True
            self.counts["small_paused"] += 1
        self.counts["direct_large"] += 1
        return False

    # -- small model health ---------------------------------------------
    @property
    def small_healthy(self) -> bool:
        return self.small_faults < self.fail_threshold

    def _small_available(self) -> bool:
        if self.policy == "small" or self.small_healthy:
            return True
        now = self.clock()
        if now < self.paused_until:
            return False
        # This request tests the server; the others keep away meanwhile.
        self.paused_until = now + self.pause_s
        return True

    def _small_error(self, exc: Exception) -> bool:
        """Note a failed small call; True if it was only this request that
        the server refused."""
        if is_refusal(exc):
            self.small_faults = 0  # the server is up
            self.counts["small_refused"] += 1
            return True
        log_failure("cascade: small model failed", exc)
        self.counts["small_failed"] += 1
        self._small_fault()
        return False

    def _small_fault(self) -> None:
        self.small_faults += 1
        if not self.small_healthy:
            self.paused_until = self.clock() + self.pause_s

    # -- patience with a silent small model -----------------------------
    def _note_wait(self, wait_for: str, category: str, seconds: float) -> None:
        for key in ((wait_for, category), (wait_for, None)):
            if key not in self._waits:
                self._waits[key] = HedgePolicy(
                    quantile=0.95, min_samples=PATIENCE_SAMPLES, normalize=False
                )
            self._waits[key].observe(seconds)

    def _patience_s(self, wait_for: str, category: str) -> float | None:
        """Seconds to wait for the small model before also asking the large
        one, or None to wait for as long as it takes."""
        if self.patience == 0 or self.policy == "small":
            return None
        for key in ((wait_for, category), (wait_for, None)):
            usual = self._waits[key].delay() if key in self._waits else None
            if usual is not None:
                return max(self.min_patience_s, self.patience * usual)
        return None

    async def _first_answer(
        self,
        wait_for: str,
        category: str,
        small: Callable[[], Awaitable[Any]],
        large: Callable[[], Awaitable[Any]],
    ) -> tuple[bool, Any]:
        """Get an answer, or the start of one, from the model that should give
        it: ``(True, small's)`` or ``(False, large's)``. ``small`` returns None
        when its reply is not good enough. The call not used is cancelled."""
        if not self._wants_small(category):
            return False, await large()
        started = asyncio.get_running_loop().time()
        small_task = asyncio.ensure_future(small())
        large_task: asyncio.Future | None = None
        try:
            await asyncio.wait({small_task}, timeout=self._patience_s(wait_for, category))
            if not small_task.done():
                self.counts["large_early"] += 1
                large_task = asyncio.ensure_future(large())
                await asyncio.wait({small_task, large_task}, return_when=asyncio.FIRST_COMPLETED)
                if not small_task.done() and large_task.exception() is None:
                    self.counts["small_overtaken"] += 1
                    self.counts["escalated"] += 1
                    self._small_fault()
                    # A lower bound on the wait. Without it a small model that
                    # got slower for good would be judged by its past forever.
                    waited = asyncio.get_running_loop().time() - started
                    self._note_wait(wait_for, category, waited)
                    return False, large_task.result()
                await asyncio.wait({small_task})  # if the large one failed, it may still answer
            refused = False
            try:
                answer = small_task.result()
            except _SmallRefused:
                refused, answer = True, None
            if answer is not None:
                return True, answer
            answer = await (large_task if large_task is not None else large())
            if refused:  # by the small model only, so the request itself was fine
                self.observe(category, False)
            return False, answer
        finally:
            tasks = [t for t in (small_task, large_task) if t is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # -- routing --------------------------------------------------------
    async def models(self) -> list[str]:
        """The cascade alias, then the small and large models (their own
        listings when no model name is pinned; a tier that is down is left out)."""
        ids = [self.alias] if self.alias is not None else []
        for name, backend in ((self.small_model, self.small), (self.large_model, self.large)):
            if name is not None:
                ids.append(name)
                continue
            try:
                ids += await list_models(backend)
            except Exception as exc:  # one tier down must not hide the other
                log_failure("cascade: could not list models", exc)
        return list(dict.fromkeys(ids))

    async def _embed(self, body: dict) -> dict:
        """Embeddings are not cascaded: a request naming the small model goes
        to the small tier, anything else to the large tier (whichever serves
        embeddings if only one does). The cascade alias is not an embedding
        model, so it is replaced by the chosen tier's pinned model."""
        named_small = self.small_model is not None and body.get("model") == self.small_model
        to_small = (named_small or not hasattr(self.large, "embed")) and hasattr(self.small, "embed")
        backend, pinned = (self.small, self.small_model) if to_small else (self.large, self.large_model)
        self.counts["embed_small" if to_small else "embed_large"] += 1
        if self.alias is not None and body.get("model") == self.alias:
            body = self._with_model(body, pinned)
        return await backend.embed(body)  # type: ignore[attr-defined]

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

    def _category(self, body: ChatRequest) -> str:
        """The posterior a request belongs to: its category and its format."""
        category = current_category.get()
        if wanted_format(body):
            return f"{category}:json"
        return f"{category}:tools" if body.get("tools") else category

    def _accepts(self, body: ChatRequest, reply: ChatResponse) -> bool:
        if self.policy == "small":
            return True
        if not self.accept(reply):
            return False
        if self.check_formats and format_problem(body, reply):
            self.counts["format_rejected"] += 1
            return False
        return True

    async def _try_small(self, body: ChatRequest, category: str) -> ChatResponse | None:
        """Ask the small model; return its reply if accepted, else None.
        Raises :class:`_SmallRefused` if its server refused the request."""
        self.counts["small_tried"] += 1
        started = asyncio.get_running_loop().time()
        try:
            reply = await self.small.complete(self._with_model(body, self.small_model, logprobs=True))
        except asyncio.CancelledError:
            self.small_tokens += approx_tokens(prompt_text(body))  # all that is known of its cost
            raise
        except Exception as exc:
            if self.policy == "small":
                raise
            self.counts["escalated"] += 1
            if self._small_error(exc):
                raise _SmallRefused from exc
            return None
        self.small_faults = 0
        self._note_wait("reply", category, asyncio.get_running_loop().time() - started)
        self.small_tokens += self._tokens(reply)
        ok = self._accepts(body, reply)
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
        category = self._category(body)

        async def large() -> ChatResponse:
            try:
                reply = await self.large.complete(self._with_model(body, self.large_model))
            except asyncio.CancelledError:
                self.large_tokens += approx_tokens(prompt_text(body))  # as for the small one
                raise
            self.large_tokens += self._tokens(reply)
            return reply

        _, reply = await self._first_answer(
            "reply", category, lambda: self._try_small(body, category), large
        )
        return reply

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Relay a streamed request through the cascade (see module docs for
        buffered vs early-commit small attempts)."""
        from .streaming import response_to_chunks

        self.counts["requests"] += 1
        if not self._cascaded(body):
            async for chunk in self._relay(self._pick_direct(body), body):
                yield chunk
            return
        category = self._category(body)
        large = self._relay(self.large, self._with_model(body, self.large_model))
        early = self.stream_commit_tokens > 0
        if early:
            small = self._stream_small(body, category)
            attempt = lambda: anext(small, None)
        else:
            plain = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
            attempt = lambda: self._try_small(plain, category)
        try:
            by_small, first = await self._first_answer(
                "commit" if early else "reply", category, attempt, lambda: anext(large, None)
            )
            if by_small and not early:
                for chunk in response_to_chunks(first):
                    yield chunk
                return
            if first is not None:
                yield first
            async for chunk in small if by_small else large:
                yield chunk
        finally:
            await large.aclose()
            if early:
                await small.aclose()

    async def _relay(self, backend: Backend, body: ChatRequest) -> AsyncIterator[dict]:
        """Relay a backend stream, billing its tokens to the right tier."""
        usage: dict = {}
        generated = 0
        try:
            async for chunk in backend.stream(body):
                usage = chunk.get("usage") or usage
                generated += sum(
                    any(v for k, v in (c.get("delta") or {}).items() if k != "role")
                    for c in chunk.get("choices") or []
                )
                yield chunk
        finally:
            tokens = int(usage.get("total_tokens") or 0) or (
                approx_tokens(prompt_text(body)) + generated
            )
            if backend is self.large:
                self.large_tokens += tokens
            else:
                self.small_tokens += tokens

    def _prefix_ok(self, logprobs: list[dict]) -> bool:
        values = [t["logprob"] for t in logprobs if isinstance(t, dict) and "logprob" in t]
        return not values or sum(values) / len(values) >= self.min_logprob

    async def _stream_small(self, body: ChatRequest, category: str) -> AsyncIterator[dict]:
        """Stream the small model, holding chunks back until
        ``stream_commit_tokens`` logprobs have been seen, or to the end when the
        reply's format has to be checked. Yields nothing if the attempt is
        rejected or fails (the caller then escalates); a failure after the
        first yield is raised. Raises :class:`_SmallRefused` like
        :meth:`_try_small`."""
        from .streaming import StreamAccumulator

        self.counts["small_tried"] += 1
        want_lp = bool(body.get("logprobs"))
        acc = StreamAccumulator()
        held: list[dict] = []
        decided: bool | None = None  # None until committed or rejected
        checking = self.check_formats and self.policy != "small"
        sure = False  # the first tokens were confident
        # The first character of the text allows JSON. With tools the text may
        # be a remark before a call, so it rules nothing out.
        may_be_json = bool(body.get("tools"))
        json_only = checking and wanted_format(body) is not None
        failure: Exception | None = None
        started = asyncio.get_running_loop().time()
        source = self.small.stream(self._with_model(body, self.small_model, logprobs=True))
        try:
            async for chunk in source:
                acc.add(chunk)
                out = chunk if want_lp else _strip_logprobs(chunk)
                if decided:
                    yield out
                    continue
                held.append(out)
                if json_only and not may_be_json:
                    may_be_json = bool("".join(acc.parts).strip())
                    if cannot_be_json("".join(acc.parts)):
                        self.counts["format_rejected"] += 1
                        decided = False
                        break
                if not sure and len(acc.logprobs) >= self.stream_commit_tokens:
                    sure = self.policy == "small" or self._prefix_ok(acc.logprobs)
                    if not sure:
                        decided = False
                        break
                if sure and not json_only and not (checking and acc.tool_calls):
                    decided = True
                    self.counts["stream_committed"] += 1
                    self._note_wait("commit", category, asyncio.get_running_loop().time() - started)
                    for c in held:
                        yield c
                    held.clear()
        except Exception as exc:
            failure = exc
            if self.policy == "small":
                raise
        else:
            if not decided:
                self._note_wait("commit", category, asyncio.get_running_loop().time() - started)
            if decided is None:  # short reply: finished before the commit point
                decided = self._accepts(body, acc.response())
                if decided:
                    for c in held:
                        yield c
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                await aclose()
            # Also when the client or the large model cut this short.
            seen = (acc.usage or {}).get("total_tokens") or (
                approx_tokens(prompt_text(body)) + max(len(acc.logprobs), len(acc.parts))
            )
            if failure is None or acc.chunks:  # a call that never started cost nothing
                self.small_tokens += int(seen)
        if failure is None:
            self.small_faults = 0
        if failure is not None:
            refused = self._small_error(failure)
            if decided:  # the client has seen part of the answer
                raise failure
            self.counts["escalated"] += 1
            if refused:
                raise _SmallRefused from failure
            return
        self.observe(category, bool(decided))
        if decided:
            self.counts["small_accepted"] += 1
        else:
            self.counts["escalated"] += 1
            if not acc.complete:
                self.counts["stream_aborted"] += 1

    # -- reporting ------------------------------------------------------
    def relative_cost(self) -> float:
        """Token spend in large-model units (small tokens x cost_ratio)."""
        return self.large_tokens + self.cost_ratio * self.small_tokens

    def _patience_by_category(self) -> dict[str, dict[str, float]]:
        """Seconds until the large model is started, once known."""
        out: dict[str, dict[str, float]] = {}
        for wait_for, category in self._waits:
            seconds = self._patience_s(wait_for, category) if category is not None else None
            if seconds is not None:
                out.setdefault(wait_for, {})[category] = round(seconds, 3)
        return out

    def cascade_stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "cost_ratio": self.cost_ratio,
            **self.counts,
            "small_tokens": self.small_tokens,
            "large_tokens": self.large_tokens,
            "check_formats": self.check_formats,
            "small_healthy": self.small_healthy,
            "patience": self.patience,
            "patience_s": self._patience_by_category(),
            "stream_commit_tokens": self.stream_commit_tokens,
            "relative_cost": round(self.relative_cost(), 1),
            "acceptance": {c: round(p.mean, 4) for c, p in sorted(self.posteriors.items())},
        }


def _strip_logprobs(chunk: dict[str, Any]) -> dict[str, Any]:
    """Drop logprobs the client did not ask for from a streamed chunk."""
    choices = chunk.get("choices") or []
    if not any("logprobs" in c for c in choices):
        return chunk
    return {**chunk, "choices": [{k: v for k, v in c.items() if k != "logprobs"} for c in choices]}

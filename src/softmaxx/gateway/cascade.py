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
the small reply itself, so only a request whose reply can be checked is tried on
the small model. One with a ``response_format`` or tools has its small reply checked
against the schema (see :mod:`.formats`). Free text goes straight to the large
model, unless ``min_logprob`` says how high the mean token logprob of a small reply
has to be to keep it. That is off by default because it is a weak sign: on real
models it hardly beat choosing a model at random (docs/results/cascade-real.md).
With it, JSON has to clear the bar too.
Any reply must finish normally and be non-empty.

Requests with a format requests have their own posteriors, ``faq:json`` and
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

A request for several answers (``n`` > 1) goes to the client from the small model
only if every answer passes these checks; streamed, each needs its N tokens.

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

All that a dropped call says about the usual wait is that it was longer, and in
an outage not even that. So these waits are set aside until the small model is
heard from again. If it was never paused they were stragglers and count; if it
was down they are forgotten, or patience would grow with every request the
outage held up. A server that got slower for good looks the same as a silent one
from here, so when a second call in a row is overtaken, one is left running for
a while: a late reply shows the server is slow, not silent, and all the waits
count.

Patience that has caught up with a slower server would let it keep every request
waiting, however quick the large model is. So the small model never gets more
than ``max_slowdown`` times as long as the large one usually takes to get as far
in the same category. One that needs longer is paused like a silent one, also
when it still answers before the large model that was started at the limit. The
requests that test it from then on ask both models at once, so they do not wait
for it, and it is used again once it replies within the limit.

That limit takes some of the large model's times, which nobody would see in a
category where the small one answers everything. There a small share of the
requests (``time_large``) is also sent to the large model once the small one's
answer was good, only to time it, until its usual time is known. The client does
not wait for that call and never sees its reply. A few more follow as those times
get old (``refresh_large_s``), so that the limit tightens when the large model
gets faster. (When it gets slower the small one is dropped too early, and then the
large one's answers show it.)

What the cascade learned (acceptance per category, usual waits) can be saved
and loaded (:meth:`CascadeBackend.save`), so a restarted gateway does not pay
for hopeless small calls again and is not helpless against a silent server until
it has seen enough replies. It is evidence about one small model judged one way:
loading skips what was learned about another model or with another bar. Whether
the server is up is not saved, since that may have changed.

The request category comes from the gateway's ``X-Softmaxx-Category``
header via :data:`current_category`, which the app sets per request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..recent import RecentDict
from .audio import message_text
from .backends import (
    Backend,
    ChatRequest,
    ChatResponse,
    answer_count,
    list_models,
    prompt_tokens,
)
from .errors import log_failure
from .formats import cannot_be_json, format_problem, wanted_format
from .hedging import HedgePolicy, usual_time
from .snapshot_file import Snapshot, write_snapshot

if TYPE_CHECKING:
    from .streaming import StreamedAnswer

log = logging.getLogger(__name__)

current_category: ContextVar[str] = ContextVar("softmaxx_category", default="default")

CASCADE_POLICIES = ("posterior", "cascade", "large", "small")


def _choice_logprob(choice: dict[str, Any]) -> float | None:
    content = (choice.get("logprobs") or {}).get("content") or []
    # the first token of an echoed prompt has none
    values = [t["logprob"] for t in content if isinstance(t, dict) and t.get("logprob") is not None]
    return sum(values) / len(values) if values else None


def mean_logprob(response: ChatResponse) -> float | None:
    """Mean token logprob of the reply, or None if not returned. With several
    answers (``n`` > 1), that of the least confident one."""
    means = [_choice_logprob(c) for c in response.get("choices") or []]
    return min((m for m in means if m is not None), default=None)


def default_accept(response: ChatResponse, min_logprob: float | None = None) -> bool:
    """Accept a small-model reply that stopped normally, said something or
    called a tool and, with ``min_logprob`` and if logprobs came back, was
    confident on average. Every answer of the reply has to pass."""
    choices = response.get("choices") or []
    return bool(choices) and all(_choice_ok(c, min_logprob) for c in choices)


def _choice_ok(choice: dict[str, Any], min_logprob: float | None) -> bool:
    message = choice.get("message") or {}
    calls_tools = bool(message.get("tool_calls"))
    if choice.get("finish_reason") not in (None, "stop", *(["tool_calls"] if calls_tools else [])):
        return False
    if not calls_tools and not message_text(message).strip():
        return False
    lp = _choice_logprob(choice) if min_logprob is not None else None
    return lp is None or lp >= min_logprob


def _only_calls(response: ChatResponse) -> bool:
    """Whether every answer calls a tool."""
    return all((c.get("message") or {}).get("tool_calls") for c in response.get("choices") or [])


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

# What counts as usual among recent waits.
USUAL_QUANTILE = 0.95

# Keeping the large model's times fresh goes on for as long as the gateway runs, so
# it may take only this part of ``time_large``: with a small model at a tenth of the
# price, 0.2% of its requests cost 2% on top.
REFRESH_PART = 0.1

# How long an overtaken small call may run on, in multiples of the patience it
# exceeded. A server slower than that is as good as silent.
LATE_REPLY_LIMIT = 10
# How sure the small model was of its latest replies, for ``/stats``: what is usual
# differs from model to model, and the bar has to be set by it.
MAX_CONFIDENCES = 1000
# Replies after which a bar that none of them fell below is worth a warning.
IDLE_BAR_REPLIES = 200
# Overtaken waits set aside until the small model replies.
MAX_UNSETTLED_WAITS = 512

CASCADE_SNAPSHOT_VERSION = 1
# Categories come from a client's header, so a file must not keep them all.
MAX_SAVED_CATEGORIES = 1000
# Nor must the memory. Each is counted up to three times, plain, for JSON and for tools.
MAX_CATEGORIES = 3000


class _SmallRefused(Exception):
    """The small model's server refused the request; ask the large one."""


@dataclass
class _Attempt:
    """One request's call to the small model."""

    wait_for: str  # a whole "reply", or enough of a stream to "commit"
    category: str
    started: float  # event loop time
    limit: float | None = None  # seconds the small model may take (None = no limit)
    side_by_side: bool = False  # the large model was asked at the same time
    late: bool = False  # the large model has answered instead
    took: float | None = None  # seconds until the small model had answered

    def waited(self) -> float:
        return asyncio.get_running_loop().time() - self.started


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

    ``min_logprob`` is the mean token logprob a small reply needs. None (the
    default) means that logprobs decide nothing: requests for JSON or with tools are
    tried on the small model, and free text goes to the large one, because nothing
    could tell a bad small answer. An ``accept`` function of your own judges every
    reply instead, free text too.

    ``check_formats=False`` skips the schema checks, for a small model whose
    server already enforces schemas: JSON then streams as early as text does.

    ``fail_threshold`` consecutive server failures pause the small model for
    ``pause_s`` seconds (``clock`` tells the time). The ``small`` policy has no
    large model to fall back on, so there errors reach the client.

    ``patience`` starts the large model beside a small one that has been silent
    for that many times its usual wait, and for at least ``min_patience_s``
    (0 = never: wait for the small model's timeout). What is usual is learned,
    so nothing is started early before ``PATIENCE_SAMPLES`` replies were seen.

    ``max_slowdown`` caps that patience at so many times the large model's own
    usual time (0 = no cap). That takes ``PATIENCE_SAMPLES`` replies by the large
    model in the category. ``time_large`` is the largest share of small replies
    that may be followed by a large call made only to get them (0 = never).
    ``refresh_large_s`` is how old those times may get: older ones are replaced,
    one at a time, on at most ``REFRESH_PART`` of that share (0 = keep them).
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
        min_logprob: float | None = None,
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
        max_slowdown: float = 3.0,
        time_large: float = 0.02,
        refresh_large_s: float = 3600.0,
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
        if stream_commit_tokens and min_logprob is None and policy != "small":
            raise ValueError("stream_commit_tokens needs min_logprob: nothing else judges a start")
        if patience != 0 and not patience >= 1:
            raise ValueError("patience must be 0 (off) or >= 1")
        if max_slowdown != 0 and not max_slowdown >= 1:
            raise ValueError("max_slowdown must be 0 (off) or >= 1")
        self.patience, self.min_patience_s = patience, min_patience_s
        if not 0 <= time_large <= 1:
            raise ValueError("time_large must be in [0, 1]")
        self.max_slowdown = max_slowdown
        if not 0 <= refresh_large_s < math.inf:
            raise ValueError("refresh_large_s must be >= 0")
        self.time_large, self.refresh_large_s = time_large, refresh_large_s
        # Timing calls earned by small replies, at most one of each kind: to get to
        # know the large model's usual time, and to keep it fresh.
        self._timing_credit = self._refresh_credit = 0.0
        self._timing_call: asyncio.Task | None = None  # the one still running
        # How long the small model keeps requests waiting, by (what for,
        # category), and by (what for, None) for categories still unknown.
        self._waits: RecentDict[tuple[str, str | None], HedgePolicy] = RecentDict(MAX_CATEGORIES)
        # How long the large model takes to get as far, by category only: other
        # categories' answers may be much shorter.
        self._large_waits: RecentDict[tuple[str, str], _LargeTimes] = RecentDict(MAX_CATEGORIES)
        # Waits of overtaken calls, not yet known to be stragglers or an outage.
        self._unsettled: deque[tuple[str, str, float]] = deque(maxlen=MAX_UNSETTLED_WAITS)
        self._late_call: asyncio.Task | None = None  # the overtaken call still running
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
        if hasattr(large, "rerank") or hasattr(small, "rerank"):
            self.rerank = self._rerank
        if hasattr(large, "score") or hasattr(small, "score"):
            self.score = self._score
        self.cost_ratio = cost_ratio
        self.policy = policy
        self._judges_text = policy in ("large", "small") or bool(accept) or min_logprob is not None
        self.accept = accept or (lambda r: default_accept(r, min_logprob))
        self.prior = prior
        self.decay = decay
        self.rng = random.Random(seed)
        self.posteriors: RecentDict[str, _Posterior] = RecentDict(MAX_CATEGORIES)
        self.counts = {
            "requests": 0,
            "passthrough": 0,
            "small_tried": 0,
            "small_accepted": 0,
            "escalated": 0,
            "format_rejected": 0,
            "direct_large": 0,
            "unchecked": 0,
            "small_refused": 0,
            "small_failed": 0,
            "small_paused": 0,
            "small_overtaken": 0,
            "small_late": 0,
            "small_too_slow": 0,
            "large_early": 0,
            "large_timed": 0,
            "stream_committed": 0,
            "stream_aborted": 0,
            "embed_small": 0,
            "embed_large": 0,
            "rerank_small": 0,
            "rerank_large": 0,
            "score_small": 0,
            "score_large": 0,
        }
        self.small_tokens = 0
        self.large_tokens = 0
        self._confidences: deque[float] = deque(maxlen=MAX_CONFIDENCES)
        self._bar_checked = False  # whether an idle bar has been looked for

    # -- decision -------------------------------------------------------
    def _posterior(self, category: str) -> _Posterior:
        return self.posteriors.use(category, lambda: _Posterior(*self.prior))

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

    def _uncheckable(self, body: ChatRequest) -> bool:
        """Whether nothing could tell a bad small reply to this request, so that it
        belongs to the large model."""
        if self._judges_text or wanted_format(body) or body.get("tools"):
            return False
        self.counts["unchecked"] += 1
        self.counts["direct_large"] += 1
        return True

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
            self._small_is_up()
            self.counts["small_refused"] += 1
            return True
        log_failure("cascade: small model failed", exc)
        self.counts["small_failed"] += 1
        self._small_fault()
        return False

    def _small_is_up(self, attempt: _Attempt | None = None) -> None:
        """The small model's server dealt with a request before the large one
        had. Even so it may have needed longer than allowed: its answer is used,
        but several such replies in a row pause it."""
        if attempt is not None and self._over_the_limit(attempt):
            self.counts["small_too_slow"] += 1
            self._settle_waits(count=True)
            self._small_fault()
            return
        self._settle_waits(count=self.small_healthy)
        self.small_faults = 0

    def _small_fault(self) -> None:
        self.small_faults += 1
        if not self.small_healthy:
            self.paused_until = self.clock() + self.pause_s

    # -- patience with a silent small model -----------------------------
    def _waits_of(self, wait_for: str, category: str | None) -> HedgePolicy:
        return self._waits.use((wait_for, category), _new_waits)

    def _large_waits_of(self, wait_for: str, category: str) -> _LargeTimes:
        return self._large_waits.use((wait_for, category), lambda: _LargeTimes(self.refresh_large_s))

    def _note_large(self, wait_for: str, category: str, seconds: float) -> None:
        self._large_waits_of(wait_for, category).observe(seconds, self.clock())

    def _note_wait(self, wait_for: str, category: str, seconds: float) -> None:
        self._waits_of(wait_for, category).observe(seconds)
        self._waits_of(wait_for, None).observe(seconds)

    def _note_reply(self, attempt: _Attempt) -> None:
        attempt.took = attempt.waited()
        self._note_wait(attempt.wait_for, attempt.category, attempt.took)

    def _settle_waits(self, count: bool) -> None:
        """Count the waits of overtaken calls, or forget them."""
        if count:
            for wait in self._unsettled:
                self._note_wait(*wait)
        self._unsettled.clear()

    def _late_reply(self, attempt: _Attempt) -> None:
        """An overtaken call was answered after all: the server is slow, not
        silent. It stays paused, as its answers still come too late to use, until
        patience has caught up with it. If the large model was asked at the same
        time, being second is not being too late."""
        self.counts["small_late"] += 1
        self._note_reply(attempt)
        self._settle_waits(count=True)
        if attempt.side_by_side and attempt.waited() <= (attempt.limit or 0.0):
            self.small_faults = 0

    def _overtaken(self, attempt: _Attempt) -> bool:
        """The large model answered first. True if the small call should run on
        to show whether its server is slow or silent."""
        attempt.late = True
        in_a_row = self.small_faults > 0
        self._small_fault()
        if in_a_row and (self._late_call is None or self._late_call.done()):
            return True
        if not attempt.side_by_side:  # else it was not given its usual time
            self._unsettled.append((attempt.wait_for, attempt.category, attempt.waited()))
        return False

    async def _run_on(
        self, call: asyncio.Future, seconds: float, close: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Give an overtaken small call ``seconds`` more to answer. Its reply is
        noted by the attempt itself; nobody is waiting for the answer."""
        try:
            await asyncio.wait({call}, timeout=seconds)
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            if close is not None:
                await close()

    def _patience_s(self, wait_for: str, category: str) -> float | None:
        """Seconds to wait for the small model before also asking the large
        one, or None to wait for as long as it takes."""
        if self.patience == 0 or self.policy == "small":
            return None
        for key in ((wait_for, category), (wait_for, None)):
            usual = self._waits[key].delay() if key in self._waits else None
            if usual is not None:
                limit = self._slowest_allowed(wait_for, category)
                seconds = self.patience * usual
                return max(self.min_patience_s, seconds if limit is None else min(seconds, limit))
        return None

    def _slowest_allowed(self, wait_for: str, category: str) -> float | None:
        """Seconds the small model may take however slow it usually is, or None
        without a limit or while the large model's usual time is unknown."""
        waits = self._large_waits.get((wait_for, category))
        usual = waits.usual(self.clock()) if waits is not None and self.max_slowdown else None
        return None if usual is None else self.max_slowdown * usual

    def _over_the_limit(self, attempt: _Attempt) -> bool:
        if self.patience == 0 or self.policy == "small" or attempt.took is None:
            return False
        limit = self._slowest_allowed(attempt.wait_for, attempt.category)
        return limit is not None and attempt.took > max(limit, self.min_patience_s)

    def _known_too_slow(self, wait_for: str, category: str, patience: float | None) -> bool:
        """Whether a paused small model would get more time if not for the limit.
        It may answer, but probably too late, so nobody should wait to find out."""
        if self.small_healthy or patience is None:
            return False
        limit = self._slowest_allowed(wait_for, category)
        return limit is not None and patience >= limit > self.min_patience_s

    def _maybe_time_large(
        self, wait_for: str, category: str, time_it: Callable[[], Awaitable[Any]]
    ) -> None:
        """After a small reply was used: see if the large model should be timed
        on the same request, and if so start that in the background. Only for a
        category with enough small replies to have a patience of its own, so that
        rare ones are not worth a call, and one call at a time. Once its usual time
        is known, only often enough to keep that from getting old."""
        if not (self.time_large and self.max_slowdown and self.patience) or self.policy == "small":
            return
        self._timing_credit = min(1.0, self._timing_credit + self.time_large)
        self._refresh_credit = min(1.0, self._refresh_credit + self.time_large * REFRESH_PART)
        key = (wait_for, category)
        times = self._large_waits.get(key)
        known = times is not None and times.known
        if known and not times.due(self.clock()):
            return
        credit = self._refresh_credit if known else self._timing_credit
        if credit < 1.0 - 1e-9:  # 50 x 0.02 is a whole call, rounding aside
            return
        if self._timing_call is not None and not self._timing_call.done():
            return
        small = self._waits.get(key)
        if small is None or small.delay() is None:
            return
        if known:
            self._refresh_credit = 0.0
        else:
            self._timing_credit = 0.0
        self.counts["large_timed"] += 1
        self._timing_call = asyncio.create_task(self._time_large(time_it))

    async def _time_large(self, time_it: Callable[[], Awaitable[Any]]) -> None:
        try:
            await time_it()  # notes the time itself
        except Exception as exc:  # nobody asked for this reply
            log_failure("cascade: could not time the large model", exc)

    async def _first_answer(
        self,
        wait_for: str,
        category: str,
        small: Callable[[_Attempt], Awaitable[Any]],
        large: Callable[[], Awaitable[Any]],
        close_small: Callable[[], Awaitable[None]] | None = None,
        time_large: Callable[[], Awaitable[Any]] | None = None,
    ) -> tuple[bool, Any]:
        """Get an answer, or the start of one, from the model that should give
        it: ``(True, small's)`` or ``(False, large's)``. ``small`` returns None
        when its reply is not good enough. The call not used is cancelled, except
        for a small one that is left to run on (:meth:`_overtaken`); that is
        cleaned up with ``close_small``. ``time_large`` makes a large call only to
        time it (default: ``large``)."""
        if not self._wants_small(category):
            return False, await large()
        patience = self._patience_s(wait_for, category)
        both = self._known_too_slow(wait_for, category, patience)
        started = asyncio.get_running_loop().time()
        attempt = _Attempt(wait_for, category, started, patience, side_by_side=both)
        small_task: asyncio.Future | None = asyncio.ensure_future(small(attempt))
        large_task: asyncio.Future | None = None
        try:
            await asyncio.wait({small_task}, timeout=0 if both else patience)
            if not small_task.done():
                self.counts["large_early"] += 1
                large_task = asyncio.ensure_future(large())
                await asyncio.wait({small_task, large_task}, return_when=asyncio.FIRST_COMPLETED)
                if not small_task.done() and large_task.exception() is None:
                    self.counts["small_overtaken"] += 1
                    self.counts["escalated"] += 1
                    if self._overtaken(attempt):
                        left = max(0.0, LATE_REPLY_LIMIT * patience - attempt.waited())
                        self._late_call = asyncio.create_task(
                            self._run_on(small_task, left, close_small)
                        )
                        small_task = None  # no longer this request's to cancel
                    return False, large_task.result()
                await asyncio.wait({small_task})  # if the large one failed, it may still answer
            refused = False
            try:
                answer = small_task.result()
            except _SmallRefused:
                refused, answer = True, None
            if answer is not None:
                self._maybe_time_large(wait_for, category, time_large or large)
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

    async def count_tokens(self, body: ChatRequest) -> int | None:
        """Counted by the model the request names, or the large one for a cascaded
        request, which is the one that sets its price."""
        backend = self._pick_direct(body)
        fn = getattr(backend, "count_tokens", None)
        if fn is None:
            return None
        if self.alias is None or body.get("model") == self.alias:
            body = self._with_model(body, self.large_model)
        return await fn(body)

    async def _embed(self, body: dict) -> dict:
        return await self._pooled("embed", body)

    async def _rerank(self, body: dict) -> dict:
        return await self._pooled("rerank", body)

    async def _score(self, body: dict) -> dict:
        return await self._pooled("score", body)

    async def _pooled(self, method: str, body: dict) -> dict:
        """Embeddings, reranking and scoring are not cascaded: a request naming the
        small model goes to the small tier, anything else to the large tier
        (whichever serves the method if only one does). The cascade alias is
        not such a model, so it is replaced by the chosen tier's pinned one."""
        named_small = self.small_model is not None and body.get("model") == self.small_model
        to_small = (named_small or not hasattr(self.large, method)) and hasattr(self.small, method)
        backend, pinned = (self.small, self.small_model) if to_small else (self.large, self.large_model)
        self.counts[f"{method}_{'small' if to_small else 'large'}"] += 1
        if self.alias is not None and body.get("model") == self.alias:
            body = self._with_model(body, pinned)
        return await getattr(backend, method)(body)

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

    def _note_confidence(self, logprob: float | None) -> None:
        """Remember the mean logprob a small reply was judged by, and say so once
        if the bar turns out to be too low to stop anything."""
        if logprob is None:
            return
        self._confidences.append(logprob)
        if self._bar_checked or len(self._confidences) < IDLE_BAR_REPLIES:
            return
        self._bar_checked = True
        lowest = min(self._confidences)
        if self.policy != "small" and self.min_logprob is not None and lowest >= self.min_logprob:
            log.warning(
                "cascade: none of the small model's first %d replies had a mean logprob below "
                "the bar of %g (the lowest was %.3f), so none was sent on for being unsure. "
                "Set --cascade-min-logprob by the small_logprob percentiles in /stats.",
                len(self._confidences), self.min_logprob, lowest,
            )

    def _accepts(self, body: ChatRequest, reply: ChatResponse) -> bool:
        if self.policy == "small":
            return True
        if len(reply.get("choices") or []) < answer_count(body):
            return False  # some servers ignore ``n``
        if not self.accept(reply):
            return False
        if not self._judges_text and not wanted_format(body) and not _only_calls(reply):
            return False  # tools were offered, but this is free text
        if self.check_formats and format_problem(body, reply):
            self.counts["format_rejected"] += 1
            return False
        return True

    async def _try_small(self, body: ChatRequest, attempt: _Attempt) -> ChatResponse | None:
        """Ask the small model; return its reply if accepted, else None.
        Raises :class:`_SmallRefused` if its server refused the request."""
        self.counts["small_tried"] += 1
        try:
            reply = await self.small.complete(self._with_model(body, self.small_model, logprobs=True))
        except asyncio.CancelledError:
            self.small_tokens += prompt_tokens(body)  # all that is known of its cost
            raise
        except Exception as exc:
            if self.policy == "small":
                raise
            if attempt.late:  # counted when it was overtaken
                return None
            self.counts["escalated"] += 1
            if self._small_error(exc):
                raise _SmallRefused from exc
            return None
        self.small_tokens += self._tokens(reply)
        if attempt.late:
            self._late_reply(attempt)
            return None
        self._note_reply(attempt)
        self._small_is_up(attempt)
        self._note_confidence(mean_logprob(reply))
        ok = self._accepts(body, reply)
        self.observe(attempt.category, ok)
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
            started = asyncio.get_running_loop().time()
            try:
                reply = await self.large.complete(self._with_model(body, self.large_model))
            except asyncio.CancelledError:
                self.large_tokens += prompt_tokens(body)  # as for the small one
                raise
            self.large_tokens += self._tokens(reply)
            took = asyncio.get_running_loop().time() - started
            self._note_large("reply", category, took)
            return reply

        if self._uncheckable(body):
            return await large()
        _, reply = await self._first_answer(
            "reply", category, lambda attempt: self._try_small(body, attempt), large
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
        early = self.stream_commit_tokens > 0
        wait_for = "commit" if early else "reply"
        large = self._timed_large(body, wait_for, category)
        if self._uncheckable(body):
            async with aclosing(large):
                async for chunk in large:
                    yield chunk
            return

        async def time_large() -> None:
            async for _ in self._timed_large(body, wait_for, category, only_time=True):
                pass

        if early:
            small: AsyncIterator[dict] | None = None

            def ask_small(attempt: _Attempt) -> Awaitable[Any]:
                nonlocal small
                small = self._stream_small(body, attempt)
                return anext(small, None)

            async def close_small() -> None:
                if small is not None:
                    await small.aclose()
        else:
            plain = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
            ask_small = lambda attempt: self._try_small(plain, attempt)
            close_small = None
        try:
            by_small, first = await self._first_answer(
                wait_for,
                category,
                ask_small,
                lambda: anext(large, None),
                close_small,
                time_large,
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
            # One that is still running was left to run on, and is closed there.
            if early and small is not None and not small.ag_running:
                await small.aclose()

    async def _timed_large(
        self, body: ChatRequest, wait_for: str, category: str, only_time: bool = False
    ) -> AsyncIterator[dict]:
        """Relay the large model's stream, noting how long it takes to get as far
        as the small one has to before its reply is used: ``stream_commit_tokens``
        chunks for a commit, or the end of a reply that is checked as a whole. (A
        client that reads slowly makes it look slower, which only raises the
        limit on the small one.) With ``only_time`` the stream is dropped as soon as
        it got that far."""
        started = asyncio.get_running_loop().time()
        checking = self.check_formats
        whole = wait_for == "reply" or (checking and wanted_format(body) is not None)
        seen: dict[int, int] = {}  # chunks per answer
        answers, noted = answer_count(body), False

        def note() -> None:
            took = asyncio.get_running_loop().time() - started
            self._note_large(wait_for, category, took)

        relay = self._relay(self.large, self._with_model(body, self.large_model))
        try:
            async for chunk in relay:
                if not whole and not noted:
                    for c in chunk.get("choices") or []:
                        delta = c.get("delta") or {}
                        whole = whole or bool(checking and delta.get("tool_calls"))
                        if any(v for k, v in delta.items() if k != "role"):
                            index = c.get("index") or 0
                            seen[index] = seen.get(index, 0) + 1
                    far = len(seen) >= answers and min(seen.values()) >= self.stream_commit_tokens
                    if not whole and far:
                        note()
                        noted = True
                        if only_time:
                            return
                yield chunk
            if not noted:
                note()
        finally:
            await relay.aclose()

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
                prompt_tokens(body) + generated
            )
            if backend is self.large:
                self.large_tokens += tokens
            else:
                self.small_tokens += tokens

    def _confident(self, answers: list[StreamedAnswer], wanted: int) -> bool | None:
        """Whether the first ``stream_commit_tokens`` tokens of every answer are
        confident. None while one of them is still shorter than that."""
        long_enough = [a for a in answers if len(a.logprobs) >= self.stream_commit_tokens]
        if self.policy != "small" and self.min_logprob is not None:
            for answer in long_enough:
                mean = _choice_logprob({"logprobs": {"content": answer.logprobs}})
                if mean is not None and mean < self.min_logprob:
                    return False
        return True if len(long_enough) == len(answers) >= wanted else None

    async def _stream_small(self, body: ChatRequest, attempt: _Attempt) -> AsyncIterator[dict]:
        """Stream the small model, holding chunks back until
        ``stream_commit_tokens`` logprobs of every answer have been seen, or to
        the end when the reply's format has to be checked. Yields nothing if the
        attempt is rejected or fails (the caller then escalates); a failure
        after the first yield is raised. Raises :class:`_SmallRefused` like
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
        wanted = answer_count(body)
        failure: Exception | None = None
        source = self.small.stream(self._with_model(body, self.small_model, logprobs=True))
        try:
            async for chunk in source:
                acc.add(chunk)
                out = chunk if want_lp else _strip_logprobs(chunk)
                if decided:
                    yield out
                    continue
                held.append(out)
                answers = list(acc.answers.values())
                if json_only and not may_be_json:
                    may_be_json = len(answers) >= wanted and all(a.text.strip() for a in answers)
                    if any(cannot_be_json(a.text) for a in answers):
                        self.counts["format_rejected"] += 1
                        decided = False
                        break
                if not sure:
                    confident = self._confident(answers, wanted)
                    if confident is False:
                        decided = False
                        break
                    sure = bool(confident)
                if sure and not json_only and not (checking and any(a.tool_calls for a in answers)):
                    if attempt.late:
                        self._late_reply(attempt)
                        return
                    decided = True
                    self.counts["stream_committed"] += 1
                    self._note_reply(attempt)
                    for c in held:
                        yield c
                    held.clear()
        except Exception as exc:
            failure = exc
            if self.policy == "small":
                raise
        else:
            if attempt.late:
                self._late_reply(attempt)
                return
            if not decided:
                self._note_reply(attempt)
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
                prompt_tokens(body) + sum(
                    max(len(a.logprobs), len(a.parts)) for a in acc.answers.values()
                )
            )
            if failure is None or acc.chunks:  # a call that never started cost nothing
                self.small_tokens += int(seen)
        if failure is None:
            self._small_is_up(attempt)
            means = [
                _choice_logprob({"logprobs": {"content": a.logprobs[: self.stream_commit_tokens]}})
                for a in acc.answers.values()
            ]
            self._note_confidence(min((m for m in means if m is not None), default=None))
        else:
            if attempt.late:  # counted when it was overtaken
                return
            refused = self._small_error(failure)
            if decided:  # the client has seen part of the answer
                raise failure
            self.counts["escalated"] += 1
            if refused:
                raise _SmallRefused from failure
            return
        self.observe(attempt.category, bool(decided))
        if decided:
            self.counts["small_accepted"] += 1
        else:
            self.counts["escalated"] += 1
            if not acc.complete:
                self.counts["stream_aborted"] += 1

    # -- across restarts ------------------------------------------------
    def _learned_from(self) -> dict[str, Any]:
        """Whose replies the evidence is about, and how they were judged."""
        return {
            "small": self.small_model or getattr(self.small, "base_url", None),
            "judge": {
                "min_logprob": self.min_logprob,
                "check_formats": self.check_formats,
                "accepts_all": self.policy == "small",
            },
            "commit_tokens": self.stream_commit_tokens,
        }

    def _large_name(self) -> str | None:
        return self.large_model or getattr(self.large, "base_url", None)

    def snapshot(self) -> Snapshot:
        """What was learned as of now, ready to be written as JSON lines: the
        evidence of each category's posterior beyond the prior, and the recent
        waits for both models. Only the ``MAX_SAVED_CATEGORIES`` with the most evidence."""
        header: dict[str, Any] = {"version": CASCADE_SNAPSHOT_VERSION, "kind": "cascade"}
        header |= self._learned_from()
        pa, pb = self.prior
        evidence = {c: (max(0.0, p.a - pa), max(0.0, p.b - pb)) for c, p in self.posteriors.items()}
        seen = {c for _, c in self._waits if c is not None} | {c for c, e in evidence.items() if sum(e)}
        ranked = sorted(seen, key=lambda c: (-sum(evidence.get(c, (0.0,))), c))
        kept = ranked[:MAX_SAVED_CATEGORIES]
        saved = {None, *kept}
        waits = [(w, c, p.samples()) for (w, c), p in self._waits.items() if c in saved]
        now = self.clock()
        large = [(w, c, p.aged(now)) for (w, c), p in self._large_waits.items() if c in saved]

        def lines() -> Iterator[str]:
            # In the header, where versions that do not know it pass over it.
            rows = [
                {
                    "category": c,
                    "wait_for": w,
                    "seconds": [round(s, 4) for _, s in times],
                    "ages": [round(age, 1) for age, _ in times],
                }
                for w, c, times in large
            ]
            yield json.dumps({**header, "large": {"model": self._large_name(), "waits": rows}})
            for c in kept:
                accepted, rejected = evidence.get(c, (0.0, 0.0))
                yield json.dumps({"category": c, "accepted": accepted, "rejected": rejected})
            for wait_for, c, seconds in waits:
                rounded = [round(s, 4) for s in seconds]
                yield json.dumps({"category": c, "wait_for": wait_for, "seconds": rounded})

        return Snapshot(len(kept), lines())

    def save(self, path: str | os.PathLike[str]) -> int:
        """Write :meth:`snapshot` to ``path``, atomically. Returns the number
        of categories."""
        return write_snapshot(path, self.snapshot())

    def load(self, path: str | os.PathLike[str], weight: float = 1.0) -> int:
        """Add what :meth:`save` wrote to what was learned since. Everything is
        skipped if it is about another small model, the posteriors if replies
        were judged differently, waits for a commit if that takes another number
        of tokens, and the large model's times if that is another one. (A custom ``accept`` cannot be told apart from
        another.) Each saved verdict counts ``weight`` times: below 1 discounts
        them, for example after the model behind a name was upgraded, and 0
        loads nothing. A missing file loads nothing, a damaged one raises and
        changes nothing. Returns the number of categories restored."""
        if not 0 <= weight <= 1:
            raise ValueError("weight must be in [0, 1]")
        verdicts: list[tuple[str, float, float]] = []
        waits: list[tuple[str, str | None, list[float]]] = []
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return 0
        with f:
            header = json.loads(f.readline() or "{}")
            if header.get("version") != CASCADE_SNAPSHOT_VERSION or header.get("kind") != "cascade":
                raise ValueError(f"not a cascade snapshot (version {header.get('version')!r})")
            large = header.get("large") or {"model": None, "waits": []}
            large_waits = [
                (str(row["wait_for"]), str(row["category"]), _aged_times(row))
                for row in large["waits"]
            ]
            for line in f:
                row = json.loads(line)
                if "wait_for" in row:
                    seconds = [_amount(s) for s in row["seconds"]]
                    category = None if row["category"] is None else str(row["category"])
                    waits.append((str(row["wait_for"]), category, seconds))
                else:
                    verdict = _amount(row["accepted"]), _amount(row["rejected"])
                    verdicts.append((str(row["category"]), *verdict))
        now = self._learned_from()
        if weight == 0:
            return 0
        if header["small"] != now["small"]:
            log.info("cascade: the small model changed, so its acceptance is learned afresh")
            return 0
        if header["judge"] != now["judge"]:
            log.info("cascade: small replies are judged differently now, so acceptance is learned afresh")
            verdicts = []
        if header["commit_tokens"] != now["commit_tokens"]:
            waits = [w for w in waits if w[0] != "commit"]
            large_waits = [w for w in large_waits if w[0] != "commit"]
        if large["model"] != self._large_name():
            large_waits = []
        restored = {c for _, c, _ in waits if c is not None}
        for category, accepted, rejected in verdicts:
            if accepted or rejected:
                post = self._posterior(category)
                post.a += weight * accepted
                post.b += weight * rejected
                restored.add(category)
        for wait_for, category, seconds in waits:
            self._waits_of(wait_for, category).restore(seconds)
        for wait_for, category, times in large_waits:
            self._large_waits_of(wait_for, category).restore(times, self.clock())
        return len(restored)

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

    def _confidence_percentiles(self) -> dict[str, float] | None:
        """Mean logprob of the latest small replies: a bar at ``p30`` would have
        sent 30% of them on to the large model. None before the first reply."""
        if not self._confidences:
            return None
        ranked = sorted(self._confidences)
        return {
            f"p{p}": round(ranked[len(ranked) * p // 100], 4) for p in (5, 10, 30, 50, 70, 90)
        }

    def cascade_stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "cost_ratio": self.cost_ratio,
            **self.counts,
            "min_logprob": self.min_logprob,
            "small_logprob": self._confidence_percentiles(),
            "small_tokens": self.small_tokens,
            "large_tokens": self.large_tokens,
            "check_formats": self.check_formats,
            "small_healthy": self.small_healthy,
            "patience": self.patience,
            "patience_s": self._patience_by_category(),
            "max_slowdown": self.max_slowdown,
            "time_large": self.time_large,
            "refresh_large_s": self.refresh_large_s,
            "stream_commit_tokens": self.stream_commit_tokens,
            "relative_cost": round(self.relative_cost(), 1),
            "acceptance": {c: round(p.mean, 4) for c, p in sorted(self.posteriors.items())},
        }


def _new_waits() -> HedgePolicy:
    """Recent waits for one kind of reply; their ``delay()`` is the usual one."""
    return HedgePolicy(quantile=USUAL_QUANTILE, min_samples=PATIENCE_SAMPLES, normalize=False)


class _LargeTimes:
    """How long the large model recently took for one kind of reply.

    What is usual goes by the times of the last ``max_age_s`` seconds, or the
    newest ``PATIENCE_SAMPLES`` if those are fewer (0 = by all of them)."""

    def __init__(self, max_age_s: float, window: int = 512):
        self.max_age_s = max_age_s
        self._times: deque[tuple[float, float]] = deque(maxlen=window)  # (noted at, seconds)

    def observe(self, seconds: float, now: float) -> None:
        self._times.append((now, seconds))

    def samples(self) -> list[float]:
        """Seconds, oldest first."""
        return [seconds for _, seconds in self._times]

    def aged(self, now: float) -> list[tuple[float, float]]:
        """(age, seconds) of each, oldest first."""
        return [(max(0.0, now - at), seconds) for at, seconds in self._times]

    def restore(self, aged: list[tuple[float, float]], now: float) -> None:
        """Put back what :meth:`aged` returned earlier, as older than everything
        observed since. The time in between, a restart, is not counted."""
        old = ((now - age, seconds) for age, seconds in aged)
        self._times = deque([*old, *self._times], maxlen=self._times.maxlen)

    @property
    def known(self) -> bool:
        return len(self._times) >= PATIENCE_SAMPLES

    def usual(self, now: float) -> float | None:
        """The usual time in seconds, or None while too few were seen."""
        if not self.known:
            return None
        times = list(self._times)
        if self.max_age_s:
            fresh = sum(now - at <= self.max_age_s for at, _ in times)
            times = times[-max(fresh, PATIENCE_SAMPLES) :]
        return usual_time((seconds for _, seconds in times), USUAL_QUANTILE)

    def due(self, now: float) -> bool:
        """Whether another one is needed to have enough that are not too old. They
        are spread out, so that one bad minute does not set the limit for hours."""
        if not self.max_age_s:
            return False
        return now - self._times[-1][0] >= self.max_age_s / PATIENCE_SAMPLES


def _amount(value: Any) -> float:
    """A count or a time read from a file."""
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise ValueError(f"not a count or a time: {value!r}")
    return number


def _aged_times(row: dict[str, Any]) -> list[tuple[float, float]]:
    """(age, seconds) pairs read from a file; older files have no ages."""
    seconds = [_amount(s) for s in row["seconds"]]
    ages = [_amount(a) for a in row.get("ages", [0.0] * len(seconds))]
    return list(zip(ages, seconds, strict=True))


def _strip_logprobs(chunk: dict[str, Any]) -> dict[str, Any]:
    """Drop logprobs the client did not ask for from a streamed chunk."""
    choices = chunk.get("choices") or []
    if not any("logprobs" in c for c in choices):
        return chunk
    return {**chunk, "choices": [{k: v for k, v in c.items() if k != "logprobs"} for c in choices]}

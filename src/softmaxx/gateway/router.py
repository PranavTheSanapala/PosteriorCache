"""Spread gateway misses over several backend replicas.

A ``ReplicaRouter`` is itself a :class:`~.backends.Backend`, so the gateway
app does not need to know whether one server or a fleet sits behind it.

Policies:

* ``round_robin``: the classic load balancer, blind to prompts.
* ``least_loaded``: send to the replica with the fewest requests in flight.
* ``cache_aware``: SGLang-router style. The router keeps an approximate copy
  of each replica's KV prefix cache (the chained block hashes of the prompts
  it sent there, LRU-bounded) and sends a prompt to the replica that already
  holds its longest prefix, so the replica skips that prefill. When no replica
  matches at least ``cache_threshold`` of the prompt, or the fleet is
  imbalanced (max in-flight minus min above ``balance_abs`` and above
  ``balance_rel`` times min), it falls back to least loaded (ties to the
  replica with the smallest cached tree), which spreads new prefixes over the
  fleet and keeps one hot prefix from piling onto a single replica.

* ``cost_slo``: heterogeneous fleets. Each replica has a price per output
  token (``prices``); the request goes to the cheapest replica whose learned
  latency model predicts it finishes before the request's deadline (from
  :data:`~.costroute.current_deadline`, else ``slo_s`` from now) with
  probability ``slo_quantile``, and to the
  fastest predicted replica when none can. With no deadline and no ``slo_s``
  it is plain cheapest-first. ``delay_price`` adds the batch slowdown a call
  would inflict on the replica's in-flight calls to its price, and
  ``protect_inflight`` skips replicas where that slowdown would make an
  on-time in-flight call late. See ``costroute.py``.

Health and failover (passive health checks, Envoy "outlier detection" style):
a replica that fails ``fail_threshold`` calls in a row (connection error,
timeout, 5xx or 429) is ejected for ``eject_s`` seconds and gets no traffic.
Its cached-prefix copy is dropped, since a restarted server comes back cold.
After the ejection the replica is half-open: one more failure ejects it again
at once, one success makes it healthy. A failed call is retried on another
replica, up to ``max_attempts`` tries in all; a stream is only retried if it
failed before its first chunk, because the client has seen nothing yet.
Client errors (other 4xx) are neither retried nor counted against a replica.
If every replica is ejected the router fails open and still tries them, since
an attempt beats a certain error.

Hedging (optional, ``hedge=HedgePolicy(...)``): a non-streamed call still
running after the policy's quantile delay gets a copy on another replica, and
the first answer wins; the loser is cancelled. Streams are not hedged, since
a duplicate stream would cost a whole second generation. See ``hedging.py``.

What the servers really reused: the cached-prefix copy is a guess, so the router
also adds up the ``cached_tokens`` each server reports with its answers, next to
what the copy said it would find (``stats()``, ``/metrics``). vLLM reports them
when started with ``--enable-prompt-tokens-details``.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .backends import (
    Backend,
    ChatRequest,
    ChatResponse,
    answer_count,
    list_models,
    max_output_tokens,
    prefix_blocks,
    prompt_text,
)
from .costroute import LatencyModel, current_deadline
from .hedging import HedgePolicy
from .streaming import closing

POLICIES = ("round_robin", "least_loaded", "cache_aware", "cost_slo")


class _ReplicaState:
    def __init__(self, max_blocks: int):
        self.max_blocks = max_blocks
        self.blocks: OrderedDict[str, None] = OrderedDict()
        self.in_flight = 0
        self.load_tokens = 0  # max_tokens of the calls in flight
        self.requests = 0
        self.failures = 0
        self.consecutive_failures = 0
        self.ejections = 0
        self.ejected_until = 0.0
        # cost_slo bookkeeping per in-flight call, keyed by id(body):
        # [max_tokens, start, predicted finish or None, deadline or None]
        self.calls: dict[int, list] = {}
        # Time integral of in_flight, so a finished call can report the mean
        # concurrency it actually ran under, not just the count when sent.
        self.busy_area = 0.0
        self.area_t: float | None = None
        # Share of each in-flight prompt that ``blocks`` held when it was sent,
        # keyed by id(body).
        self.expected: dict[int, float] = {}
        self.prompt_tokens = 0
        self.expected_cached = 0.0
        self.cached_tokens: int | None = None  # None until the server reports any

    def count_prompt(self, usage: dict[str, Any], expected: float) -> None:
        """Add up what the server says it reused of a prompt, and what we expected.
        vLLM leaves the details out for a prompt it had nothing of, exactly as when
        they are switched off, so no report means zero once there has been one."""
        tokens = usage.get("prompt_tokens") or 0
        self.prompt_tokens += tokens
        self.expected_cached += expected * tokens
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is not None:
            self.cached_tokens = (self.cached_tokens or 0) + cached

    def tick(self, now: float) -> float:
        """Advance the in_flight time integral to ``now`` and return it."""
        if self.area_t is not None:
            self.busy_area += self.in_flight * max(0.0, now - self.area_t)
        self.area_t = now
        return self.busy_area

    def remaining(self, call: list, now: float) -> float:
        """Estimated tokens ``call`` still has to generate: its size times the
        unelapsed share of its predicted duration (all of it if unknown)."""
        size, start, finish, _ = call
        if finish is None or finish <= start:
            return float(size)
        return size * min(1.0, max(0.0, (finish - now) / (finish - start)))

    def match(self, blocks: list[str]) -> int:
        n = 0
        for h in blocks:
            if h not in self.blocks:
                break
            n += 1
        return n

    def insert(self, blocks: list[str]) -> None:
        for h in blocks:
            self.blocks[h] = None
            self.blocks.move_to_end(h)
        while len(self.blocks) > self.max_blocks:
            self.blocks.popitem(last=False)


def _size(body: ChatRequest) -> int:
    return max_output_tokens(body)


def _usage(answer: Any) -> dict[str, Any] | None:
    """The token counts in a response or a stream chunk, if it has them."""
    usage = answer.get("usage") if isinstance(answer, dict) else None
    return usage if isinstance(usage, dict) else None


def is_replica_fault(exc: BaseException) -> bool:
    """True when ``exc`` says the replica is unhealthy rather than the request
    being bad: anything without an HTTP status, or a 5xx/429 status."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        return True
    return status >= 500 or status == 429


class ReplicaRouter:
    def __init__(
        self,
        backends: Sequence[Backend],
        policy: str = "cache_aware",
        cache_threshold: float = 0.3,
        balance_abs: int = 4,
        balance_rel: float = 1.5,
        tree_blocks: int = 50_000,
        fail_threshold: int = 3,
        eject_s: float = 10.0,
        max_attempts: int = 2,
        clock=time.monotonic,
        hedge: HedgePolicy | None = None,
        prices: Sequence[float] | None = None,
        slo_s: float | None = None,
        latency_decay: float = 0.98,
        slo_quantile: float = 0.95,
        delay_price: float = 0.0,
        protect_inflight: bool = False,
        explore_s: float | None = None,
        latency_feature: str = "lifetime",
    ):
        if not backends:
            raise ValueError("ReplicaRouter needs at least one backend")
        if policy not in POLICIES:
            raise ValueError(f"unknown routing policy {policy!r}; pick one of {POLICIES}")
        if fail_threshold < 1 or max_attempts < 1:
            raise ValueError("fail_threshold and max_attempts must be at least 1")
        if delay_price < 0:
            raise ValueError("delay_price must be non-negative")
        if latency_feature not in ("lifetime", "send"):
            raise ValueError("latency_feature must be 'lifetime' or 'send'")
        if explore_s is not None and explore_s <= 0:
            raise ValueError("explore_s must be positive (or None to disable probing)")
        if prices is not None and len(prices) != len(backends):
            raise ValueError("prices needs one entry per backend")
        self.backends = list(backends)
        self.prices = [float(p) for p in prices] if prices is not None else [1.0] * len(backends)
        self.slo_s = slo_s
        self.slo_quantile = slo_quantile
        self.delay_price = delay_price
        self.protect_inflight = protect_inflight
        self.protected_routes = 0  # replicas skipped to keep in-flight calls on time
        # cost_slo exploration: a replica whose latency model has not been fed
        # for explore_s seconds gets one probe call even if predicted too slow,
        # so a pessimistic early fit cannot starve it forever.
        self.explore_s = explore_s
        # Fit latency on the mean concurrency over each call's lifetime
        # ("lifetime") or on the count when it was sent ("send"). The send
        # count misses calls that join later, so its fit attributes batch
        # slowdown to the idle term (errors-in-variables attenuation).
        self.latency_feature = latency_feature
        self.explore_routes = 0
        self._last_obs = [0.0] * len(backends)  # clock of each model's last update
        self._probing = [False] * len(backends)
        self.delay_inflicted = 0.0  # predicted seconds added to in-flight calls
        self.latency = [LatencyModel(decay=latency_decay) for _ in self.backends]
        self.policy = policy
        self.cache_threshold = cache_threshold
        self.balance_abs = balance_abs
        self.balance_rel = balance_rel
        self.replicas = [_ReplicaState(tree_blocks) for _ in self.backends]
        self.fail_threshold = fail_threshold
        self.eject_s = eject_s
        self.max_attempts = max_attempts
        self.clock = clock
        self.hedge = hedge
        self._rr = 0
        self.affinity_routes = 0
        self.balanced_routes = 0
        self.retries = 0
        self.failed_requests = 0
        self.slo_routes = 0
        self.fallback_routes = 0
        self.cost = 0.0  # sum of price x completion tokens over answered calls

    def healthy(self, i: int) -> bool:
        return self.replicas[i].ejected_until <= self.clock()

    def _candidates(self, exclude: set[int]) -> list[int]:
        """Healthy replicas not tried yet; if none is healthy, every untried
        replica (fail open)."""
        untried = [i for i in range(len(self.replicas)) if i not in exclude]
        return [i for i in untried if self.healthy(i)] or untried

    def record_success(self, i: int) -> None:
        self.replicas[i].consecutive_failures = 0

    def record_failure(self, i: int) -> None:
        r = self.replicas[i]
        r.failures += 1
        r.consecutive_failures += 1
        if r.consecutive_failures >= self.fail_threshold and self.healthy(i):
            r.ejections += 1
            r.ejected_until = self.clock() + self.eject_s
            r.blocks.clear()

    def _least_loaded(self, candidates: list[int], by_cache: bool = False) -> int:
        """Fewest in-flight requests; ties go to the replica with the smallest
        cached tree (``by_cache``, so new prefixes spread out over the fleet)
        or else the fewest requests served."""

        def key(i: int) -> tuple[int, int, int]:
            r = self.replicas[i]
            return (r.in_flight, len(r.blocks) if by_cache else r.requests, i)

        return min(candidates, key=key)

    def _imbalanced(self, candidates: list[int]) -> bool:
        loads = [self.replicas[i].in_flight for i in candidates]
        lo, hi = min(loads), max(loads)
        return hi - lo > self.balance_abs and hi > self.balance_rel * lo

    def choose(
        self, body: ChatRequest, exclude: set[int] | frozenset[int] = frozenset()
    ) -> tuple[int, list[str]]:
        """Pick a replica index for ``body`` among healthy replicas not in
        ``exclude``; also return the prompt's block hashes."""
        candidates = self._candidates(set(exclude))
        if not candidates:
            raise RuntimeError("no replica left to try")
        if self.policy == "round_robin":
            n = len(self.replicas)
            for step in range(n):
                i = (self._rr + step) % n
                if i in candidates:
                    self._rr = i + 1
                    return i, []
        if self.policy == "least_loaded":
            return self._least_loaded(candidates), []
        if self.policy == "cost_slo":
            return self._cheapest_in_time(body, candidates), []
        blocks = prefix_blocks(prompt_text(body))
        if blocks and not self._imbalanced(candidates):
            matches = {i: self.replicas[i].match(blocks) for i in candidates}
            best = max(matches.values())
            if best / len(blocks) >= self.cache_threshold:
                # Ties on the longest match go to the less loaded replica.
                i = min(
                    (i for i, m in matches.items() if m == best),
                    key=lambda i: (self.replicas[i].in_flight, i),
                )
                self.affinity_routes += 1
                return i, blocks
        self.balanced_routes += 1
        return self._least_loaded(candidates, by_cache=True), blocks

    def _deadline(self) -> float | None:
        deadline = current_deadline.get()
        if deadline is None and self.slo_s is not None:
            deadline = self.clock() + self.slo_s
        return deadline

    def _externality(self, i: int) -> tuple[float, int]:
        """Seconds of delay one more call on ``i`` adds to its in-flight calls,
        and how many of them that would push from on time to late."""
        r, model, now = self.replicas[i], self.latency[i], self.clock()
        total, pushed = 0.0, 0
        for call in r.calls.values():
            extra = model.slowdown(r.remaining(call, now))
            total += extra
            finish, deadline = call[2], call[3]
            if finish is not None and deadline is not None and finish <= deadline < finish + extra:
                pushed += 1
        return total, pushed

    def _cheapest_in_time(self, body: ChatRequest, candidates: list[int]) -> int:
        size = _size(body)
        deadline = self._deadline()
        budget = deadline - self.clock() if deadline is not None else None
        preds = {
            i: self.latency[i].bound(
                size, self.replicas[i].in_flight, self.replicas[i].load_tokens, self.slo_quantile
            )
            for i in candidates
        }
        charge = self.delay_price > 0 or self.protect_inflight
        ext = {i: self._externality(i) if charge else (0.0, 0) for i in candidates}
        stale = set()
        if self.explore_s is not None and budget is not None:
            now = self.clock()
            stale = {
                i
                for i in candidates
                if preds[i] is not None
                and preds[i] > budget
                and not self._probing[i]
                and now - self._last_obs[i] >= self.explore_s
            }
        feasible = [
            i
            for i in candidates
            if budget is None or preds[i] is None or preds[i] <= budget or i in stale
        ]
        if self.protect_inflight:
            safe = [i for i in feasible if ext[i][1] == 0]
            if safe and len(safe) < len(feasible):
                self.protected_routes += 1
            feasible = safe or feasible
        if feasible:
            self.slo_routes += 1
            choice = min(
                feasible,
                key=lambda i: (
                    self.prices[i] * size + self.delay_price * ext[i][0],
                    preds[i] or 0.0,
                    self.replicas[i].in_flight,
                    i,
                ),
            )
            if choice in stale:
                self.explore_routes += 1
                self._probing[choice] = True
            return choice
        self.fallback_routes += 1
        return min(candidates, key=lambda i: (preds[i], self.prices[i], i))

    def _admit(self, i: int, body: ChatRequest) -> None:
        """Record a call placed on ``i``: delay the predicted finish of the
        calls already there by the batch slowdown it causes, and track it."""
        r, model, now = self.replicas[i], self.latency[i], self.clock()
        for call in r.calls.values():
            if call[2] is not None:
                extra = model.slowdown(r.remaining(call, now))
                call[2] += extra
                self.delay_inflicted += extra
        size = _size(body)
        pred = model.predict(size, r.in_flight - 1, r.load_tokens - size)
        r.calls[id(body)] = [size, now, None if pred is None else now + pred, self._deadline()]

    def _observe(
        self,
        i: int,
        started: float,
        load: tuple[int, int, float, float],
        body: ChatRequest,
        usage: dict[str, Any] | None,
    ) -> None:
        """Feed a finished call to replica ``i``'s latency model, bill it, and
        count how much of its prompt the replica had cached."""
        now = self.clock()
        calls, tokens, area, expected = load
        seconds = now - started
        if self.latency_feature == "lifetime" and seconds > 0:
            # Mean number of *other* calls in flight while this one ran.
            mean = (self.replicas[i].tick(now) - area) / seconds - 1.0
            calls = max(0.0, mean)
        self.latency[i].observe(seconds, _size(body), calls, tokens)
        self._last_obs[i] = self.clock()
        usage = usage or {}
        self.replicas[i].count_prompt(usage, expected)
        tokens = usage.get("completion_tokens") or _size(body) * answer_count(body)
        self.cost += self.prices[i] * tokens

    def _load_before(self, i: int, body: ChatRequest) -> tuple[int, int, float, float]:
        """Calls and tokens that were in flight on ``i`` before this one, the
        replica's in_flight time integral at the start, and the share of the
        prompt we expect it to have cached."""
        r = self.replicas[i]
        expected = r.expected.get(id(body), 0.0)
        return r.in_flight - 1, r.load_tokens - _size(body), r.tick(self.clock()), expected

    def _finish(self, i: int, body: ChatRequest) -> None:
        self._probing[i] = False  # also on errors, so a failed probe is retried later
        self.replicas[i].calls.pop(id(body), None)
        self.replicas[i].expected.pop(id(body), None)
        self.replicas[i].tick(self.clock())
        self.replicas[i].in_flight -= 1
        self.replicas[i].load_tokens -= _size(body)

    def _start(self, body: ChatRequest, exclude: set[int] | None = None) -> int:
        i, blocks = self.choose(body, exclude or set())
        r = self.replicas[i]
        r.tick(self.clock())
        r.in_flight += 1
        r.load_tokens += _size(body)
        r.requests += 1
        if blocks:
            r.expected[id(body)] = r.match(blocks) / len(blocks)
            r.insert(blocks)
        if self.policy == "cost_slo":
            self._admit(i, body)
        return i

    def _give_up(self, tried: set[int]) -> bool:
        """Count a replica failure; return True when the request must fail."""
        if len(tried) >= self.max_attempts or len(tried) >= len(self.replicas):
            self.failed_requests += 1
            return True
        self.retries += 1
        return False

    async def _attempt(self, i: int, body: ChatRequest) -> ChatResponse:
        try:
            return await self.backends[i].complete(body)
        finally:
            self._finish(i, body)

    async def _complete_hedged(self, body: ChatRequest, hedge: HedgePolicy) -> ChatResponse:
        loop = asyncio.get_running_loop()
        size = max_output_tokens(body)
        hedge.requests += 1
        tried: set[int] = set()
        running: dict[asyncio.Task, tuple[int, float, bool]] = {}
        meta: dict[asyncio.Task, tuple[float, tuple[int, int, float, float]]] = {}

        def launch(is_hedge: bool) -> None:
            i = self._start(body, tried)
            tried.add(i)
            task = asyncio.create_task(self._attempt(i, body))
            running[task] = (i, loop.time(), is_hedge)
            meta[task] = (self.clock(), self._load_before(i, body))

        launch(False)
        t0 = loop.time()
        delay = hedge.delay(size)
        hedge_pending = delay is not None
        try:
            while True:
                timeout = None
                if hedge_pending:
                    timeout = max(0.0, t0 + delay - loop.time())
                done, _ = await asyncio.wait(
                    running, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:  # the hedge delay passed with no answer
                    hedge_pending = False
                    if len(tried) < len(self.replicas) and hedge.allow():
                        launch(True)
                    continue
                for task in done:
                    i, started, is_hedge = running.pop(task)
                    exc = task.exception()
                    if exc is None:
                        self.record_success(i)
                        self._observe(i, *meta[task], body, _usage(task.result()))
                        hedge.observe(loop.time() - started, size)
                        if is_hedge:
                            hedge.hedge_wins += 1
                        return task.result()
                    if not is_replica_fault(exc):
                        raise exc
                    self.record_failure(i)
                    if not running:  # nothing left in the race: retry or fail
                        if self._give_up(tried):
                            raise exc
                        launch(False)
                        hedge_pending = False
        finally:
            now = loop.time()
            for task, (_, started, _) in running.items():
                task.cancel()
                hedge.observe(now - started, size)  # a lower bound on its latency
            if running:
                await asyncio.gather(*running, return_exceptions=True)

    async def complete(self, body: ChatRequest) -> ChatResponse:
        if self.hedge is not None and len(self.backends) > 1:
            return await self._complete_hedged(body, self.hedge)
        tried: set[int] = set()
        while True:
            i = self._start(body, tried)
            tried.add(i)
            t0, load = self.clock(), self._load_before(i, body)
            try:
                resp = await self.backends[i].complete(body)
            except Exception as exc:
                if not is_replica_fault(exc):
                    raise
                self.record_failure(i)
                if self._give_up(tried):
                    raise
                continue
            finally:
                self._finish(i, body)
            self.record_success(i)
            self._observe(i, t0, load, body, _usage(resp))
            return resp

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        tried: set[int] = set()
        while True:
            i = self._start(body, tried)
            tried.add(i)
            t0, load = self.clock(), self._load_before(i, body)
            started, usage = False, None
            try:
                async with closing(self.backends[i].stream(body)) as chunks:
                    async for chunk in chunks:
                        started = True
                        usage = _usage(chunk) or usage
                        yield chunk
            except Exception as exc:
                if not is_replica_fault(exc):
                    raise
                self.record_failure(i)
                if started or self._give_up(tried):
                    if started:
                        self.failed_requests += 1
                    raise
                continue
            finally:
                self._finish(i, body)
            self.record_success(i)
            self._observe(i, t0, load, body, usage)
            return

    async def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        return await self._pooled("embed", body)

    async def rerank(self, body: dict[str, Any]) -> dict[str, Any]:
        return await self._pooled("rerank", body)

    async def score(self, body: dict[str, Any]) -> dict[str, Any]:
        return await self._pooled("score", body)

    async def _pooled(self, method: str, body: dict[str, Any]) -> dict[str, Any]:
        """Embedding, rerank and score calls go to the least-loaded healthy replica,
        failing over like chat calls; they skip prefix affinity and SLO cost
        tracking."""
        tried: set[int] = set()
        while True:
            i = self._least_loaded(self._candidates(tried))
            tried.add(i)
            r = self.replicas[i]
            r.tick(self.clock())
            r.in_flight += 1
            try:
                resp = await getattr(self.backends[i], method)(body)
            except Exception as exc:
                if not is_replica_fault(exc):
                    raise
                self.record_failure(i)
                if self._give_up(tried):
                    raise
                continue
            finally:
                r.tick(self.clock())
                r.in_flight -= 1
            self.record_success(i)
            r.requests += 1
            return resp

    async def count_tokens(self, body: ChatRequest) -> int | None:
        """Asked of the least-loaded healthy replica that can count. Not a call to
        the model, so it touches neither load nor health."""
        able = [i for i, b in enumerate(self.backends) if self.healthy(i) and hasattr(b, "count_tokens")]
        if not able:
            return None
        return await self.backends[self._least_loaded(able)].count_tokens(body)

    async def models(self) -> list[str]:
        """Union of the healthy replicas' model ids (unreachable ones skipped)."""
        ids: list[str] = []
        for i, backend in enumerate(self.backends):
            if not self.healthy(i):
                continue
            try:
                ids += await list_models(backend)
            except Exception:  # a down replica must not hide the others
                continue
        return list(dict.fromkeys(ids))

    def stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "affinity_routes": self.affinity_routes,
            "balanced_routes": self.balanced_routes,
            "retries": self.retries,
            "failed_requests": self.failed_requests,
            "slo_routes": self.slo_routes,
            "fallback_routes": self.fallback_routes,
            "protected_routes": self.protected_routes,
            "explore_routes": self.explore_routes,
            "delay_inflicted_s": round(self.delay_inflicted, 6),
            "cost": round(self.cost, 6),
            "hedging": self.hedge.stats() if self.hedge is not None else None,
            "replicas": [
                {
                    "url": getattr(self.backends[i], "base_url", None),
                    "requests": r.requests,
                    "in_flight": r.in_flight,
                    "healthy": self.healthy(i),
                    "failures": r.failures,
                    "ejections": r.ejections,
                    "price": self.prices[i],
                    "prompt_tokens": r.prompt_tokens,
                    "cached_tokens": r.cached_tokens,
                    "expected_cached_tokens": round(r.expected_cached),
                    "s_per_token": (
                        None
                        if (coef := self.latency[i].coefficients()) is None
                        else round(coef[0], 6)
                    ),
                }
                for i, r in enumerate(self.replicas)
            ],
        }

    async def aclose(self) -> None:
        for b in self.backends:
            close = getattr(b, "aclose", None)
            if close is not None:
                await close()

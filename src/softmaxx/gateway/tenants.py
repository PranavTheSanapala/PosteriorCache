"""Per-tenant rate limits, token budgets and usage accounting.

A shared gateway needs to stop one noisy client from starving the rest. Each
tenant (an API key, or the ``X-Softmaxx-Tenant`` header) gets two token
buckets:

* a **request bucket** (``rps`` refill, ``burst`` capacity) that every request
  draws one unit from, cache hits included, so the gateway itself is protected;
* an optional **token budget** (``tokens_per_minute``) charged with the tokens a
  request actually cost the *backend*. Cache hits, semantic hits and coalesced
  requests cost the backend nothing, so they are free against the budget: a
  tenant whose traffic caches well gets more answers out of the same quota.

The budget is charged after the response (its size is unknown before), so a
tenant may overdraw once; the bucket then goes negative and further misses are
refused until it refills. This mirrors how TPM limits work at OpenAI-style
providers and in gateways such as LiteLLM.

Without ``api_keys`` a client can call itself anything, so only the ``MAX_TENANTS``
seen last are kept apart. The usage of older ones is added up under ``(others)``;
one that comes back starts with full buckets.

Refused requests raise :class:`RateLimited`, which carries a ``retry_after``
computed from the bucket's refill rate.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

TENANT_HEADER = "X-Softmaxx-Tenant"
ANONYMOUS = "anonymous"
OTHERS = "(others)"
MAX_TENANTS = 10_000
_KEY_NAME = re.compile(r"key-[0-9a-f]{12}")


def key_name(key: str) -> str:
    """What a tenant without a name is called: a short hash of its API key. Names
    are shown on ``/stats`` and written to the ledger, where the key must not be."""
    return f"key-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def with_key_names(names: Iterable[str]) -> dict[str, str]:
    """Each configured tenant name under itself and under its :func:`key_name`,
    so that a tenant can be configured by its name or by its key."""
    names = list(names)
    return {key_name(n): n for n in names} | {n: n for n in names}


class RateLimited(Exception):
    """A tenant ran out of requests or tokens; ``reason`` is requests or tokens."""

    def __init__(self, tenant: str, reason: str, retry_after: float):
        super().__init__(f"{tenant}: {reason}")
        self.tenant, self.reason, self.retry_after = tenant, reason, retry_after


class UnknownKey(Exception):
    """An API key that is not in the gateway's key table."""


class TokenBucket:
    """Classic token bucket; ``level`` may go negative after a post-hoc charge."""

    def __init__(self, rate: float, capacity: float, now: float) -> None:
        if rate <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate, self.capacity = rate, capacity
        self.level, self.updated = capacity, now

    def refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
        self.updated = now

    def wait_for(self, amount: float) -> float:
        """Seconds until ``amount`` is available (0 if it already is)."""
        return max(0.0, (amount - self.level) / self.rate)


@dataclass
class TenantUsage:
    requests: int = 0
    throttled: int = 0
    backend_tokens: int = 0
    saved_tokens: int = 0
    by_outcome: dict[str, int] = field(default_factory=dict)

    def add(self, other: TenantUsage) -> None:
        self.requests += other.requests
        self.throttled += other.throttled
        self.backend_tokens += other.backend_tokens
        self.saved_tokens += other.saved_tokens
        for outcome, n in other.by_outcome.items():
            self.by_outcome[outcome] = self.by_outcome.get(outcome, 0) + n

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "throttled": self.throttled,
            "backend_tokens": self.backend_tokens,
            "saved_tokens": self.saved_tokens,
            "by_outcome": dict(self.by_outcome),
        }


FREE_OUTCOMES = ("hit", "semantic", "coalesced")


class TenantLimiter:
    """Identify tenants, enforce their buckets and keep their usage.

    ``api_keys`` maps bearer keys to tenant names; when given, requests with
    no key or an unknown key are rejected (:class:`UnknownKey`). Without it,
    tenants are named by the tenant header, else by a hash of their bearer key
    (:func:`key_name`), else ``anonymous``. The header cannot claim such a hash,
    which others may have seen on ``/stats``. ``overrides`` sets per-tenant ``rps``/``burst``/
    ``tokens_per_minute`` (e.g. a paid tier).
    """

    def __init__(
        self,
        rps: float | None = None,
        burst: float | None = None,
        tokens_per_minute: float | None = None,
        api_keys: Mapping[str, str] | None = None,
        overrides: Mapping[str, Mapping[str, float]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_tenants: int = MAX_TENANTS,
    ) -> None:
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1")
        self.max_tenants = max_tenants
        self.defaults = {"rps": rps, "burst": burst, "tokens_per_minute": tokens_per_minute}
        self.api_keys = dict(api_keys) if api_keys else None
        overrides = overrides or {}
        self.overrides = {name: dict(overrides[n]) for name, n in with_key_names(overrides).items()}
        self.clock = clock
        self.requests: dict[str, TokenBucket | None] = {}
        self.tokens: dict[str, TokenBucket | None] = {}
        self.usage: OrderedDict[str, TenantUsage] = OrderedDict()  # the last seen last
        self.others = TenantUsage()  # of tenants no longer kept apart

    # identity -------------------------------------------------------------
    def identify(self, headers: Mapping[str, str]) -> str:
        auth = headers.get("authorization") or ""
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        if self.api_keys is not None:
            if key not in self.api_keys:
                raise UnknownKey("missing or unknown API key")
            return self.api_keys[key]
        named = headers.get(TENANT_HEADER.lower()) or headers.get(TENANT_HEADER)
        if named and not _KEY_NAME.fullmatch(named):
            return named
        return key_name(key) if key else ANONYMOUS

    def _setting(self, tenant: str, name: str) -> float | None:
        return self.overrides.get(tenant, {}).get(name, self.defaults[name])

    def _buckets(self, tenant: str, now: float) -> tuple[TokenBucket | None, TokenBucket | None]:
        if tenant not in self.requests:
            rps = self._setting(tenant, "rps")
            burst = self._setting(tenant, "burst") or (max(1.0, rps) if rps else None)
            tpm = self._setting(tenant, "tokens_per_minute")
            self.requests[tenant] = TokenBucket(rps, burst, now) if rps else None
            self.tokens[tenant] = TokenBucket(tpm / 60.0, tpm, now) if tpm else None
            self.usage[tenant] = TenantUsage()
            # Tenants with a key are as many as their owner made, and all are kept.
            while self.api_keys is None and len(self.usage) > self.max_tenants:
                old, usage = self.usage.popitem(last=False)
                self.others.add(usage)
                del self.requests[old], self.tokens[old]
        else:
            self.usage.move_to_end(tenant)
        return self.requests[tenant], self.tokens[tenant]

    # enforcement ----------------------------------------------------------
    def admit(self, tenant: str) -> None:
        """Take one request from ``tenant``'s bucket or raise RateLimited.
        The token budget is checked separately (:meth:`check_budget`), only
        for requests that will reach the backend."""
        now = self.clock()
        req, _ = self._buckets(tenant, now)
        usage = self.usage[tenant]
        if req is not None:
            req.refill(now)
            if req.level < 1:
                usage.throttled += 1
                raise RateLimited(tenant, "requests", req.wait_for(1))
            req.level -= 1
        usage.requests += 1

    def check_budget(self, tenant: str) -> None:
        """Refuse a backend-bound request while the token budget is overdrawn."""
        now = self.clock()
        _, tok = self._buckets(tenant, now)
        if tok is None:
            return
        tok.refill(now)
        if tok.level <= 0:
            self.usage[tenant].throttled += 1
            raise RateLimited(tenant, "tokens", tok.wait_for(1))

    def record(self, tenant: str, outcome: str, total_tokens: int) -> None:
        """Account a finished request; backend outcomes are charged to the budget."""
        # One that was dropped while its request ran does not come back for it.
        usage = self.usage.get(tenant, self.others)
        usage.by_outcome[outcome] = usage.by_outcome.get(outcome, 0) + 1
        if outcome in FREE_OUTCOMES:
            usage.saved_tokens += total_tokens
            return
        usage.backend_tokens += total_tokens
        tok = self.tokens.get(tenant)
        if tok is not None and total_tokens:
            tok.refill(self.clock())
            tok.level -= total_tokens

    def stats(self) -> dict:
        now = self.clock()
        out = {}
        for tenant, usage in sorted(self.usage.items()):
            row = usage.as_dict()
            tok = self.tokens.get(tenant)
            if tok is not None:
                tok.refill(now)
                row["token_budget_remaining"] = math.floor(tok.level)
            out[tenant] = row
        if self.others.requests or self.others.throttled:
            out[OTHERS] = self.others.as_dict()
        return out

"""Per-request cache directives for the gateway.

Clients steer the response cache with standard ``Cache-Control`` request
directives plus one gateway header, so freshness-sensitive callers (prices,
news, tool results) can share a gateway with callers that happily reuse
yesterday's answer:

``Cache-Control: no-cache``
    Skip every cache lookup (exact and semantic) and ask the backend; the
    fresh answer replaces the cached one. Joining an identical call that is
    already in flight is still allowed, since its answer is just as fresh.
``Cache-Control: max-age=N``
    Accept a cached answer only if it is at most ``N`` seconds old. Older
    entries are a miss for this caller but stay cached for others. The
    semantic cache has no ages, so it is skipped.
``Cache-Control: no-store``
    Do not keep this request's answer (exact or semantic cache). Lookups
    still work.
``X-PosteriorCache-TTL: N``
    Keep this answer for at most ``N`` seconds (never longer than the
    gateway's ``--ttl``).

Unknown directives are ignored, as HTTP caches do.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

TTL_HEADER = "x-posteriorcache-ttl"


@dataclass(frozen=True)
class CacheDirectives:
    no_cache: bool = False
    no_store: bool = False
    max_age: float | None = None
    ttl: float | None = None

    @property
    def lookup(self) -> bool:
        """May a cached answer be served at all?"""
        return not self.no_cache

    @property
    def semantic_lookup(self) -> bool:
        return not self.no_cache and self.max_age is None

    @property
    def any(self) -> bool:
        return self.no_cache or self.no_store or self.max_age is not None or self.ttl is not None


DEFAULT = CacheDirectives()


def _seconds(raw: str) -> float | None:
    try:
        value = float(raw.strip().strip('"'))
    except ValueError:
        return None
    return value if value >= 0 else None


def parse_cache_control(headers: Mapping[str, str]) -> CacheDirectives:
    """Read the directives from request headers (case-insensitive mapping)."""
    no_cache = no_store = False
    max_age: float | None = None
    for part in headers.get("cache-control", "").split(","):
        name, _, value = part.strip().partition("=")
        name = name.strip().lower()
        if name == "no-cache":
            no_cache = True
        elif name == "no-store":
            no_store = True
        elif name == "max-age":
            age = _seconds(value)
            if age is not None:  # several max-age values: the strictest wins
                max_age = age if max_age is None else min(max_age, age)
    if headers.get("pragma", "").strip().lower() == "no-cache":
        no_cache = True
    if max_age == 0:  # nothing is zero seconds old: same as no-cache
        no_cache = True
    raw_ttl = headers.get(TTL_HEADER)
    ttl = _seconds(raw_ttl) if raw_ttl is not None else None
    directives = CacheDirectives(no_cache, no_store, max_age, ttl)
    return directives if directives.any else DEFAULT

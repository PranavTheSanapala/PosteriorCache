"""Answers that several gateway processes share, kept in Redis (``--shared-cache``).

Each gateway still looks in its own memory first (:mod:`.response_cache`). Only
what is not there is asked of Redis, and an answer found there is kept in memory
from then on. An answer's age is worked out from the time Redis says it has
left, so gateways whose clocks disagree still agree on it.

Redis is an extra here, never a requirement: when it is down or slow the gateway
goes on as if nothing were shared, and asks again every :data:`PAUSE_S` seconds.

Entries are JSON and repeat their own key, which is compared on reading. A
connection that ever got out of step would otherwise hand one client the answer
to another's question.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any, NamedTuple

from .backends import ChatResponse

log = logging.getLogger("softmaxx.gateway")

PREFIX = "softmaxx:answer:1:"  # the number is the format; a new one starts an empty cache
TIMEOUT_S = 0.5  # the longest a request waits for Redis
PAUSE_S = 5.0  # how long a Redis that failed is left alone
MAX_TTL_S = 365 * 86_400
CONNECTIONS = 64


class SharedAnswer(NamedTuple):
    response: ChatResponse
    age: float
    ttl: float


def connect(url: str) -> Any:
    """A client for ``url``. Nothing is sent yet, so a Redis that is down does
    not keep the gateway from starting; an address that makes no sense does."""
    from redis.asyncio import BlockingConnectionPool, Redis
    from redis.asyncio.retry import Retry
    from redis.backoff import NoBackoff

    pool = BlockingConnectionPool.from_url(
        url, max_connections=CONNECTIONS, timeout=TIMEOUT_S,
        socket_timeout=TIMEOUT_S, socket_connect_timeout=TIMEOUT_S,
        retry=Retry(NoBackoff(), 0),
    )
    return Redis(connection_pool=pool)


class SharedCache:
    def __init__(
        self,
        client: Any,
        timeout_s: float = TIMEOUT_S,
        pause_s: float = PAUSE_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.timeout_s = timeout_s
        self.pause_s = pause_s
        self.clock = clock
        self.available = True
        self._retry_at = 0.0
        self._writes: set[asyncio.Task[None]] = set()
        self.hits = self.misses = self.stored = self.errors = self.skipped = 0

    async def get(self, key: str) -> SharedAnswer | None:
        """The live answer for ``key``, or None, also when Redis cannot say."""
        if not self._may_ask():
            return None
        name = PREFIX + key
        try:
            async with self.client.pipeline(transaction=False) as pipe:
                pipe.get(name)
                pipe.pttl(name)
                raw, left_ms = await asyncio.wait_for(pipe.execute(), self.timeout_s)
        except Exception as exc:
            self._failed(exc)
            return None
        self._answered()
        found = None if raw is None else _decode(key, raw, left_ms)
        if found is None:
            self.misses += 1
        else:
            self.hits += 1
        return found

    def put(self, key: str, response: ChatResponse, ttl: float) -> None:
        """Store an answer, without making anybody wait for it."""
        ttl = min(ttl, MAX_TTL_S)
        if ttl < 0.001 or not self._may_ask():
            return
        entry = {"key": key, "ttl": ttl, "response": response}
        raw = json.dumps(entry, separators=(",", ":"))
        write = asyncio.get_running_loop().create_task(self._write(PREFIX + key, raw, int(ttl * 1000)))
        self._writes.add(write)
        write.add_done_callback(self._writes.discard)

    async def _write(self, name: str, raw: str, ttl_ms: int) -> None:
        try:
            await asyncio.wait_for(self.client.set(name, raw, px=ttl_ms), self.timeout_s)
        except Exception as exc:
            self._failed(exc)
        else:
            self._answered()
            self.stored += 1

    async def flush(self) -> None:
        """Wait for the answers still on their way to Redis."""
        if self._writes:
            await asyncio.wait(set(self._writes))

    async def aclose(self) -> None:
        await self.flush()
        await self.client.aclose()

    def _may_ask(self) -> bool:
        """False while Redis is left alone. Then one request tries it, and the
        others keep going without until that one has an answer."""
        if self.available:
            return True
        now = self.clock()
        if now < self._retry_at:
            self.skipped += 1
            return False
        self._retry_at = now + self.pause_s
        return True

    def _failed(self, exc: Exception) -> None:
        from redis.exceptions import ResponseError

        self.errors += 1
        if isinstance(exc, ResponseError):
            # It is up and refused this one command: full, say, or read-only.
            if self.errors == 1 or self.errors % 1000 == 0:
                log.warning("shared cache refused a command (%d errors so far): %s", self.errors, exc)
            return
        if self.available:
            log.warning("shared cache is out, answering without it: %s: %s", type(exc).__name__, exc)
        self.available = False
        self._retry_at = self.clock() + self.pause_s

    def _answered(self) -> None:
        if not self.available:
            log.warning("shared cache is back")
        self.available = True

    def stats(self) -> dict[str, Any]:
        return {
            "available": self.available, "hits": self.hits, "misses": self.misses,
            "stored": self.stored, "errors": self.errors, "skipped": self.skipped,
        }


def _decode(key: str, raw: bytes | str, left_ms: int) -> SharedAnswer | None:
    """What is stored under ``key``; None if it is not an answer to it."""
    try:
        entry = json.loads(raw)
        if entry["key"] != key or not isinstance(entry["response"], dict) or left_ms < 0:
            return None
        ttl = float(entry["ttl"])
        return SharedAnswer(entry["response"], max(0.0, ttl - left_ms / 1000), ttl)
    except (ValueError, KeyError, TypeError):
        return None

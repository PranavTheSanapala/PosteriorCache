"""Compare questions by meaning, with vectors from an embedding model.

The semantic cache's built-in comparison looks at spelling, so it takes "Why isn't
my card working?" and "Why isn't my virtual card working?" for the same question
and misses "I lost my card" / "My card got lost". An embedding model does better by
a wide margin (docs/results/semantic-real.md). ``ServerEmbedder`` gets the vectors
from any server with OpenAI's ``/v1/embeddings``; ``DenseBucket`` finds the nearest
one. Needs numpy (the ``semantic`` extra).

The cache must never make a request worse than no cache. When the embedding server
is slow, down or answers nonsense, the question counts as a miss, and after several
failures in a row the server is left alone for a few seconds, then tried with one
question at a time. A single failure stops nothing: on a busy gateway even a server
that fails once in a hundred calls would be left alone most of the time.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class ServerEmbedder:
    """Text to a unit vector, or None when the server has no answer in time.

    ``embed`` takes and returns the JSON of OpenAI's ``/v1/embeddings``."""

    REMEMBERED = 1_024  # vectors kept between a question's lookup and its answer

    def __init__(
        self,
        embed: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        model: str,
        timeout_s: float = 2.0,
        retry_s: float = 5.0,
        fail_threshold: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.embed = embed
        self.model = model
        self.timeout_s = timeout_s
        self.retry_s = retry_s
        self.fail_threshold = fail_threshold
        self.failures = 0  # since the last vector
        self.clock = clock
        self.dims: int | None = None  # of the latest vector
        self._recent: OrderedDict[str, np.ndarray] = OrderedDict()
        self._paused_until = float("-inf")
        self.calls = 0
        self.errors = 0
        self.skipped = 0
        self.seconds = 0.0

    def recent(self, text: str) -> np.ndarray | None:
        """The vector of a text embedded a moment ago."""
        return self._recent.get(text)

    async def __call__(self, text: str) -> np.ndarray | None:
        known = self._recent.get(text)
        if known is not None:
            self._recent.move_to_end(text)
            return known
        if self.clock() < self._paused_until:
            self.skipped += 1
            return None
        if self.failures >= self.fail_threshold:  # this question tests the server, the others wait
            self._paused_until = self.clock() + self.retry_s
        self.calls += 1
        started = self.clock()
        try:
            reply = await asyncio.wait_for(
                self.embed({"model": self.model, "input": [text], "encoding_format": "float"}),
                self.timeout_s,
            )
            vector = np.asarray(reply["data"][0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if vector.ndim != 1 or not 0 < norm < float("inf"):
                raise ValueError("not a vector with a direction")
        except Exception as exc:  # whatever went wrong, the request goes on without the cache
            self.errors += 1
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (400, 413, 422):  # about this text, such as its length: the server is up
                self.failures, self._paused_until = 0, float("-inf")
            else:
                self.failures += 1
                if self.failures >= self.fail_threshold:
                    self._paused_until = self.clock() + self.retry_s
            log.warning("semantic cache: no embedding from %s: %r", self.model, exc)
            return None
        finally:
            self.seconds += self.clock() - started
        self.failures, self._paused_until = 0, float("-inf")
        vector /= norm
        self.dims = len(vector)
        self._recent[text] = vector
        while len(self._recent) > self.REMEMBERED:
            self._recent.popitem(last=False)
        return vector

    def stats(self) -> dict:
        return {
            "model": self.model, "calls": self.calls, "errors": self.errors,
            "skipped": self.skipped, "seconds": round(self.seconds, 6),
        }


class DenseBucket:
    """The vectors of one context as the rows of a matrix, so that comparing a
    question with thousands of others is one multiplication."""

    def __init__(self) -> None:
        self._rows: dict[str, int] = {}
        self._messages: list[str] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._messages)

    def add(self, message: str, vector: np.ndarray) -> None:
        row = self._rows.get(message)
        if row is None:
            row = len(self._messages)
            if self._matrix is not None and row == len(self._matrix):
                grown = np.empty((2 * row, self._matrix.shape[1]), dtype=np.float32)
                grown[:row] = self._matrix
                self._matrix = grown
            self._rows[message] = row
            self._messages.append(message)
        if self._matrix is None or len(self._matrix) == 1:
            # The cache keeps the vector too. Most contexts have one question, such
            # as each turn of a conversation, and need no copy.
            self._matrix = vector[np.newaxis]
        else:
            self._matrix[row] = vector

    def remove(self, message: str) -> None:
        row = self._rows.pop(message, None)
        if row is None:
            return
        assert self._matrix is not None
        last = self._messages.pop()
        if last != message:  # the last row takes the free place
            self._matrix[row] = self._matrix[len(self._messages)]
            self._messages[row] = last
            self._rows[last] = row

    def nearest(self, query: np.ndarray, floor: float) -> tuple[str, float] | None:
        if self._matrix is None or not self._messages:
            return None
        scores = self._matrix[: len(self._messages)] @ query
        best = int(scores.argmax())
        score = min(1.0, float(scores[best]))  # float32 can land just above 1
        # The same text must pass a threshold of 1, whatever the rounding.
        return (self._messages[best], score) if score >= floor - 1e-6 else None

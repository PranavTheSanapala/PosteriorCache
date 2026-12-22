"""Warm restarts: persist the response cache across gateway restarts.

A deploy or crash normally empties the gateway's cache, so the first minutes
after a restart send every repeated request back to the GPUs. The
:class:`CacheSnapshotter` restores a snapshot when the gateway starts, writes
one every ``interval_s`` seconds while it runs, and writes a final one on a
clean shutdown. Snapshots carry the learned per-category reuse priors too, so
the posterior admission policy does not have to relearn its traffic.

When the gateway serves ``/v1/embeddings``, the per-input embedding cache is
saved alongside (``<path>.embeddings`` by default): a re-index right after a
deploy then sends only the changed chunks upstream instead of the corpus.

Conversations stored for the Responses API go to ``<path>.responses``, so a
``previous_response_id`` handed out before a deploy still works after it.

Saving runs on the event loop (the cache is not thread-safe); serialising
10,000 cache entries takes a few tens of milliseconds, a full store of 10,000
responses about 0.2 s.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from .embeddings import EmbeddingCache
from .semantic import SemanticCache
from .response_cache import ResponseCache
from .responses import ResponseStore

log = logging.getLogger(__name__)


class CacheSnapshotter:
    def __init__(
        self,
        cache: ResponseCache,
        path: str | os.PathLike[str],
        interval_s: float | None = 300.0,
        embeddings: EmbeddingCache | None = None,
        embeddings_path: str | os.PathLike[str] | None = None,
    ):
        if interval_s is not None and interval_s <= 0:
            raise ValueError("interval_s must be positive (or None for shutdown-only saves)")
        self.cache = cache
        self.path = path
        self.interval_s = interval_s
        self.restored = 0
        self.saves = 0
        self.failures = 0
        self.last_saved_entries = 0
        self.last_save_seconds = 0.0
        self.embeddings: EmbeddingCache | None = None
        self.embeddings_path: str | os.PathLike[str] | None = None
        self.embeddings_restored = 0
        self.last_saved_embeddings = 0
        self.semantic: SemanticCache | None = None
        self.semantic_path: str | os.PathLike[str] | None = None
        self.semantic_weight = 1.0
        self.semantic_restored = 0
        self.last_saved_semantic = 0
        self.responses: ResponseStore | None = None
        self.responses_path: str | os.PathLike[str] | None = None
        self.responses_restored = 0
        self.last_saved_responses = 0
        self._task: asyncio.Task[None] | None = None
        if embeddings is not None:
            self.attach_embeddings(embeddings, embeddings_path)

    def attach_embeddings(
        self, cache: EmbeddingCache, path: str | os.PathLike[str] | None = None
    ) -> None:
        """Persist ``cache`` too, at ``path`` (default ``<path>.embeddings``)."""
        self.embeddings = cache
        self.embeddings_path = path if path is not None else f"{os.fspath(self.path)}.embeddings"

    def attach_semantic(
        self,
        cache: SemanticCache,
        path: str | os.PathLike[str] | None = None,
        verifier_weight: float = 1.0,
    ) -> None:
        """Persist the semantic cache and its verifier's labels too, at
        ``path`` (default ``<path>.semantic``). ``verifier_weight`` < 1
        discounts restored labels (for example after a model upgrade)."""
        self.semantic = cache
        self.semantic_path = path if path is not None else f"{os.fspath(self.path)}.semantic"
        self.semantic_weight = verifier_weight

    def attach_responses(
        self, store: ResponseStore, path: str | os.PathLike[str] | None = None
    ) -> None:
        """Persist the Responses API's conversations too, at ``path``
        (default ``<path>.responses``)."""
        self.responses = store
        self.responses_path = path if path is not None else f"{os.fspath(self.path)}.responses"

    def restore(self) -> int:
        """Load the snapshot if there is one; a corrupt one is logged and skipped."""
        try:
            self.restored = self.cache.load(self.path)
        except (ValueError, KeyError, OSError) as exc:
            log.warning("ignoring unreadable cache snapshot %s: %s", self.path, exc)
            self.failures += 1
            self.restored = 0
        if self.embeddings is not None:
            try:
                self.embeddings_restored = self.embeddings.load(self.embeddings_path)
            except (ValueError, KeyError, OSError) as exc:
                log.warning("ignoring unreadable embedding snapshot %s: %s", self.embeddings_path, exc)
                self.failures += 1
                self.embeddings_restored = 0
        if self.semantic is not None:
            try:
                self.semantic_restored = self.semantic.load(self.semantic_path, self.semantic_weight)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                log.warning("ignoring unreadable semantic snapshot %s: %s", self.semantic_path, exc)
                self.failures += 1
                self.semantic_restored = 0
        if self.responses is not None:
            try:
                self.responses_restored = self.responses.load(self.responses_path)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                log.warning("ignoring unreadable response store snapshot %s: %s", self.responses_path, exc)
                self.failures += 1
                self.responses_restored = 0
        return self.restored

    def save(self) -> int:
        start = time.perf_counter()
        try:
            self.last_saved_entries = self.cache.save(self.path)
            if self.embeddings is not None:
                self.last_saved_embeddings = self.embeddings.save(self.embeddings_path)
            if self.semantic is not None:
                self.last_saved_semantic = self.semantic.save(self.semantic_path)
            if self.responses is not None:
                self.last_saved_responses = self.responses.save(self.responses_path)
        except OSError as exc:
            log.warning("cache snapshot to %s failed: %s", self.path, exc)
            self.failures += 1
            return 0
        self.last_save_seconds = time.perf_counter() - start
        self.saves += 1
        return self.last_saved_entries

    async def _run(self) -> None:
        assert self.interval_s is not None
        while True:
            await asyncio.sleep(self.interval_s)
            self.save()

    async def start(self) -> None:
        self.restore()
        if self.interval_s is not None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.save()

    def stats(self) -> dict[str, Any]:
        return {
            "path": os.fspath(self.path),
            "interval_s": self.interval_s,
            "restored": self.restored,
            "saves": self.saves,
            "failures": self.failures,
            "last_saved_entries": self.last_saved_entries,
            "last_save_seconds": self.last_save_seconds,
            **(
                {
                    "embeddings_path": os.fspath(self.embeddings_path),
                    "embeddings_restored": self.embeddings_restored,
                    "last_saved_embeddings": self.last_saved_embeddings,
                }
                if self.embeddings is not None and self.embeddings_path is not None
                else {}
            ),
            **(
                {
                    "semantic_path": os.fspath(self.semantic_path),
                    "semantic_restored": self.semantic_restored,
                    "semantic_verifier_bins_restored": self.semantic.verifier_bins_restored,
                    "last_saved_semantic": self.last_saved_semantic,
                }
                if self.semantic is not None and self.semantic_path is not None
                else {}
            ),
            **(
                {
                    "responses_path": os.fspath(self.responses_path),
                    "responses_restored": self.responses_restored,
                    "last_saved_responses": self.last_saved_responses,
                }
                if self.responses is not None and self.responses_path is not None
                else {}
            ),
        }

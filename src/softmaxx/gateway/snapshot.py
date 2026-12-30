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

What a model cascade learned (see :mod:`.cascade`) goes to ``<path>.cascade``.

A periodic save captures references to the entries on the event loop (the
caches are not thread-safe) and serialises and writes them on a worker thread,
so open streams keep flowing. The save at shutdown runs in one go; nothing is
being served then.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from collections.abc import Iterator
from typing import Any

from .cascade import CascadeBackend
from .embeddings import EmbeddingCache
from .rerank import RerankCache
from .response_cache import ResponseCache
from .responses import ResponseStore
from .semantic import SemanticCache
from .snapshot_file import write_snapshot_async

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
        self.rerank: RerankCache | None = None
        self.rerank_path: str | os.PathLike[str] | None = None
        self.rerank_restored = 0
        self.last_saved_rerank = 0
        self.semantic: SemanticCache | None = None
        self.semantic_path: str | os.PathLike[str] | None = None
        self.semantic_restored = 0
        self.last_saved_semantic = 0
        self.responses: ResponseStore | None = None
        self.responses_path: str | os.PathLike[str] | None = None
        self.responses_restored = 0
        self.last_saved_responses = 0
        self.cascade: CascadeBackend | None = None
        self.cascade_path: str | os.PathLike[str] | None = None
        self.cascade_weight = 1.0
        self.cascade_restored = 0
        self.last_saved_cascade = 0
        self._task: asyncio.Task[None] | None = None
        if embeddings is not None:
            self.attach_embeddings(embeddings, embeddings_path)

    def attach_embeddings(
        self, cache: EmbeddingCache, path: str | os.PathLike[str] | None = None
    ) -> None:
        """Persist ``cache`` too, at ``path`` (default ``<path>.embeddings``)."""
        self.embeddings = cache
        self.embeddings_path = path if path is not None else f"{os.fspath(self.path)}.embeddings"

    def attach_rerank(self, cache: RerankCache, path: str | os.PathLike[str] | None = None) -> None:
        """Persist rerank scores too, at ``path`` (default ``<path>.rerank``)."""
        self.rerank = cache
        self.rerank_path = path if path is not None else f"{os.fspath(self.path)}.rerank"

    def attach_semantic(
        self,
        cache: SemanticCache,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Persist the semantic cache too, at ``path`` (default ``<path>.semantic``)."""
        self.semantic = cache
        self.semantic_path = path if path is not None else f"{os.fspath(self.path)}.semantic"

    def attach_responses(
        self, store: ResponseStore, path: str | os.PathLike[str] | None = None
    ) -> None:
        """Persist the Responses API's conversations too, at ``path``
        (default ``<path>.responses``)."""
        self.responses = store
        self.responses_path = path if path is not None else f"{os.fspath(self.path)}.responses"

    def attach_cascade(
        self,
        cascade: CascadeBackend,
        path: str | os.PathLike[str] | None = None,
        weight: float = 1.0,
    ) -> None:
        """Persist what the model cascade learned too, at ``path`` (default
        ``<path>.cascade``). ``weight`` < 1 discounts restored verdicts on the
        small model (for example after it was upgraded), 0 forgets them."""
        if not 0 <= weight <= 1:
            raise ValueError("the cascade's restore weight must be in [0, 1]")
        self.cascade = cascade
        self.cascade_path = path if path is not None else f"{os.fspath(self.path)}.cascade"
        self.cascade_weight = weight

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
        if self.rerank is not None:
            try:
                self.rerank_restored = self.rerank.load(self.rerank_path)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                log.warning("ignoring unreadable rerank snapshot %s: %s", self.rerank_path, exc)
                self.failures += 1
                self.rerank_restored = 0
        if self.semantic is not None:
            try:
                self.semantic_restored = self.semantic.load(self.semantic_path)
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
        if self.cascade is not None:
            try:
                self.cascade_restored = self.cascade.load(self.cascade_path, self.cascade_weight)
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                log.warning("ignoring unreadable cascade snapshot %s: %s", self.cascade_path, exc)
                self.failures += 1
                self.cascade_restored = 0
        return self.restored

    def _targets(self) -> Iterator[tuple[str, Any, str | os.PathLike[str] | None]]:
        """(name of the counter, what to save, where) for everything attached."""
        yield "last_saved_entries", self.cache, self.path
        if self.embeddings is not None:
            yield "last_saved_embeddings", self.embeddings, self.embeddings_path
        if self.rerank is not None:
            yield "last_saved_rerank", self.rerank, self.rerank_path
        if self.semantic is not None:
            yield "last_saved_semantic", self.semantic, self.semantic_path
        if self.responses is not None:
            yield "last_saved_responses", self.responses, self.responses_path
        if self.cascade is not None:
            yield "last_saved_cascade", self.cascade, self.cascade_path

    def _saved(self, start: float) -> int:
        self.last_save_seconds = time.perf_counter() - start
        self.saves += 1
        return self.last_saved_entries

    def _save_failed(self, exc: OSError) -> int:
        log.warning("cache snapshot to %s failed: %s", self.path, exc)
        self.failures += 1
        return 0

    def save(self) -> int:
        """Save everything in one go, holding the event loop throughout."""
        start = time.perf_counter()
        try:
            for counter, source, path in self._targets():
                setattr(self, counter, source.save(path))
        except OSError as exc:
            return self._save_failed(exc)
        return self._saved(start)

    async def save_async(self) -> int:
        """Save everything while the event loop keeps serving requests."""
        start = time.perf_counter()
        try:
            for counter, source, path in self._targets():
                setattr(self, counter, await write_snapshot_async(path, source.snapshot()))
        except OSError as exc:
            return self._save_failed(exc)
        return self._saved(start)

    async def _run(self) -> None:
        assert self.interval_s is not None
        while True:
            await asyncio.sleep(self.interval_s)
            await self.save_async()

    def check_writable(self) -> None:
        """Say at the start that saving will fail, not when the cache is already lost."""
        for folder in {os.path.dirname(os.fspath(path)) or "." for _, _, path in self._targets() if path}:
            try:
                tempfile.TemporaryFile(dir=folder).close()
            except OSError as exc:
                log.warning("cannot save the cache in %s, a restart will lose it: %s",
                            os.path.abspath(folder), exc.strerror)

    async def start(self) -> None:
        self.check_writable()
        self.restore()
        if self.interval_s is not None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()  # a half-written save is dropped; see below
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
                    "rerank_path": os.fspath(self.rerank_path),
                    "rerank_restored": self.rerank_restored,
                    "last_saved_rerank": self.last_saved_rerank,
                }
                if self.rerank is not None and self.rerank_path is not None
                else {}
            ),
            **(
                {
                    "semantic_path": os.fspath(self.semantic_path),
                    "semantic_restored": self.semantic_restored,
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
            **(
                {
                    "cascade_path": os.fspath(self.cascade_path),
                    "cascade_restored": self.cascade_restored,
                    "last_saved_cascade": self.last_saved_cascade,
                }
                if self.cascade is not None and self.cascade_path is not None
                else {}
            ),
        }

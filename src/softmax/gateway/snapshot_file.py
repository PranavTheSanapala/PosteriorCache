"""Writing a snapshot file while the cache it describes keeps serving.

A cache describes what to write as a :class:`Snapshot`: references to its
entries, captured at one moment on the event loop, that turn into JSON lines
only as the file is written. Entries are never changed in place, only evicted
or replaced, so the writing can happen on a worker thread
(:func:`write_snapshot_async`) and the file still holds the captured moment.

The file is ``<path>.tmp``, readable by the owner only, until it is renamed
over ``path``, so a crash, an error or a cancelled save leaves the last good
snapshot in place. Do not run two writes to one path at the same time.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field


@dataclass
class Snapshot:
    entries: int
    lines: Iterable[str]  # lazy, without line ends
    # Called with the target path just before the rename. Returns lines for
    # what happened to captured entries while the file was being written.
    finish: Callable[[str], list[str]] | None = None
    # Held from ``finish`` until the rename is done.
    commit_lock: AbstractContextManager = field(default_factory=nullcontext)


class SnapshotCancelled(Exception):
    """The write was told to stop; nothing was replaced."""


def write_snapshot(
    path: str | os.PathLike[str],
    snapshot: Snapshot,
    cancel: threading.Event | None = None,
    fsync: bool = False,
) -> int:
    """Write ``snapshot`` to ``path``; returns the number of entries. Setting
    ``cancel`` from another thread makes it give up at the next line. ``fsync``
    forces the data to disk before the rename, for a file whose loss in a power
    cut would matter."""
    target = os.fspath(path)
    tmp = f"{target}.tmp"
    try:
        os.unlink(tmp)  # left by a crash, maybe with a wider mode
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for line in snapshot.lines:
                if cancel is not None and cancel.is_set():
                    raise SnapshotCancelled(target)
                f.write(line + "\n")
            f.flush()
            with snapshot.commit_lock:
                if snapshot.finish is not None:
                    f.writelines(line + "\n" for line in snapshot.finish(target))
                if fsync:
                    f.flush()
                    os.fsync(f.fileno())
                f.close()
                os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return snapshot.entries


async def write_snapshot_async(path: str | os.PathLike[str], snapshot: Snapshot) -> int:
    """:func:`write_snapshot` on a worker thread. Cancelling this stops the
    thread and waits for it, so ``path`` is free to be written again."""
    cancel = threading.Event()
    job = asyncio.ensure_future(asyncio.to_thread(write_snapshot, path, snapshot, cancel))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        cancel.set()
        await asyncio.wait([job])
        if not job.cancelled():
            job.exception()  # expected; mark it as seen
        raise

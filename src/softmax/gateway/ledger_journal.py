"""Keep the spend ledger on disk while the gateway runs.

A ledger saved only at shutdown forgets everything since the last clean stop
when the process crashes, and with it how much of today's dollar cap each
tenant has used. Rewriting the whole ledger every few seconds would fix that
but costs more the longer the history gets (seconds for a few months of it).

:class:`LedgerJournal` instead appends the rows that changed since the last
flush to ``<ledger>.journal``, one JSON line each. A line holds the row's
running totals, not an increment, so replaying a line twice, or one that is
already in the main file, changes nothing. A crash loses at most the last
``interval_s`` seconds of spend.

* **Startup**: load the main file, replay the journal, and if it held anything
  fold it into the main file and delete it.
* **Every** ``interval_s``: serialise the changed rows on the event loop (a
  handful) and append them, with an fsync, on a worker thread. Once most lines
  are superseded the journal is rewritten with the latest line per row.
* **Once a day**, with :attr:`.SpendLedger.hourly_days` set: fold the rows that
  aged out into daily ones, write the main file on a worker thread and start a
  new journal, so neither memory nor the journal grows with uptime. A crash
  between the two leaves lines for hours that are already inside a day; replay
  ignores those.
* **Shutdown**: write the main file and delete the journal.

One gateway process per ledger path.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from .ledger import LedgerRow, SpendLedger
from .snapshot_file import Snapshot, write_snapshot

log = logging.getLogger(__name__)

Key = tuple[str, str, float]


class LedgerJournal:
    def __init__(
        self, ledger: SpendLedger, interval_s: float | None = 5.0, rewrite_slack: int = 1000
    ) -> None:
        if ledger.path is None:
            raise ValueError("a journaled ledger needs a path")
        if interval_s is not None and interval_s <= 0:
            raise ValueError("interval_s must be positive (or None for shutdown-only saves)")
        self.ledger = ledger
        self.path = f"{os.fspath(ledger.path)}.journal"
        self.interval_s = interval_s
        self.rewrite_slack = rewrite_slack
        self.replayed = self.flushes = self.rewrites = self.failures = 0
        self.folds = 0  # times aged-out rows were folded while running
        self._latest: dict[Key, str] = {}  # last line per row since the main file was written
        self._lines = 0  # lines in the file, superseded ones included
        self._rewrite_next = False  # the file's tail or header can't be trusted
        self._stopping: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    # reading --------------------------------------------------------------
    def replay(self) -> int:
        """Apply the journal a crash left behind; returns the rows it moved
        forward. Lines that are not whole (the crash hit mid-write) are skipped."""
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except FileNotFoundError:
            return 0
        rows: dict[Key, LedgerRow] = {}
        for line in lines:
            try:
                d = json.loads(line)
                if "journal" in d:
                    bucket_s = float(d["bucket_s"])
                else:
                    key = (str(d["tenant"]), str(d["model"]), float(d["bucket"]))
                    row = LedgerRow.from_dict(d)
            except (ValueError, KeyError, TypeError, AttributeError):
                log.warning("skipping an unreadable line in %s", self.path)
                continue
            if "journal" in d:
                if bucket_s != self.ledger.bucket_s:
                    raise ValueError("the ledger journal uses a different bucket size")
                continue
            self._latest[key], rows[key] = line, row  # a later line wins
        return sum(self.ledger.restore_row(key, row) for key, row in rows.items())

    # writing --------------------------------------------------------------
    def _header(self) -> str:
        return json.dumps({"journal": 1, "bucket_s": self.ledger.bucket_s})

    def _collect(self) -> dict[Key, str]:
        """The changed rows as lines; they count as unchanged from here on."""
        changed, self.ledger.changed = self.ledger.changed or set(), set()
        return {
            (t, m, b): json.dumps({"tenant": t, "model": m, "bucket": b, **self.ledger.rows[t, m, b].as_dict()})
            for t, m, b in changed
        }

    def _append(self, lines: list[str]) -> None:
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            os.fsync(f.fileno())

    def _write(self, new: dict[Key, str]) -> None:
        """Runs on a worker thread; nothing else touches the journal meanwhile."""
        latest = {**self._latest, **new}
        lines = self._lines + len(new)
        if self._rewrite_next or not self._lines or lines > 4 * len(latest) + self.rewrite_slack:
            lines_now = Snapshot(len(latest), [self._header(), *latest.values()])
            write_snapshot(self.path, lines_now, fsync=True)
            self.rewrites += bool(self._lines)
            lines = len(latest)
        else:
            self._append(list(new.values()))
        self._latest, self._lines, self._rewrite_next = latest, lines, False

    async def flush(self) -> int:
        """Append what changed since the last flush; returns the row count. On
        an I/O error the rows stay pending for the next flush."""
        new = self._collect()
        if not new:
            return 0
        try:
            await asyncio.to_thread(self._write, new)
        except OSError as exc:
            log.warning("spend ledger journal %s: %s", self.path, exc)
            self.failures += 1
            self._rewrite_next = True  # it may end in half a line
            assert self.ledger.changed is not None
            self.ledger.changed |= new.keys()
            return 0
        self.flushes += 1
        return len(new)

    def _drop(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def _save_failed(self, exc: OSError) -> None:
        log.warning("saving the spend ledger to %s failed: %s", self.ledger.path, exc)
        self.failures += 1

    def _fold(self) -> bool:
        """Write the main file and drop the journal it now covers."""
        try:
            self.ledger.save()
            self._drop()
        except OSError as exc:
            self._save_failed(exc)
            return False
        self._latest, self._lines = {}, 0
        return True

    async def compact(self) -> int:
        """Fold aged-out rows into daily ones and move the files along; returns
        how many rows that removed. If the main file can't be written, the old
        one and the journal still describe everything up to the last flush."""
        removed = self.ledger.compact()
        if not removed:
            return 0
        pending, self.ledger.changed = self.ledger.changed or set(), set()
        snapshot = self.ledger.snapshot()  # has the pending rows too

        def write() -> None:
            assert self.ledger.path is not None
            write_snapshot(self.ledger.path, snapshot, fsync=True)
            self._drop()

        try:
            await asyncio.to_thread(write)
        except OSError as exc:
            self._save_failed(exc)
            self.ledger.changed |= pending
            return removed
        self._latest, self._lines = {}, 0
        self.folds += 1
        return removed

    # lifecycle ------------------------------------------------------------
    async def _run(self, stopping: asyncio.Event) -> None:
        while not stopping.is_set():
            try:
                await asyncio.wait_for(stopping.wait(), self.interval_s)
            except asyncio.TimeoutError:
                await self.flush()
                await self.compact()

    async def start(self) -> None:
        self.ledger.load()
        self.replayed = self.replay()
        if self.ledger.compact() or self._latest:
            self._fold()
        self.ledger.changed = set()
        if self.interval_s is not None:
            self._stopping = asyncio.Event()
            self._task = asyncio.create_task(self._run(self._stopping))

    async def stop(self) -> None:
        if self._task is not None and self._stopping is not None:
            self._stopping.set()  # not cancel(): an append in progress finishes first
            await self._task
            self._task = None
        if not self._fold():
            await self.flush()  # the main file is not writable; the journal may be
        self.ledger.changed = None

    def stats(self) -> dict:
        return {
            "path": self.path,
            "interval_s": self.interval_s,
            "replayed_rows": self.replayed,
            "flushes": self.flushes,
            "rewrites": self.rewrites,
            "folds": self.folds,
            "failures": self.failures,
            "lines": self._lines,
            "ledger_rows": len(self.ledger.rows),
        }

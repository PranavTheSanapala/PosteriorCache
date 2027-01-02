"""OpenAI-compatible Batch API on top of the gateway's batch priority class.

Clients upload a JSONL file (``POST /v1/files``, ``purpose=batch``), start a
batch over it (``POST /v1/batches``) and later download the output file, the
same flow as OpenAI's Batch API, so the official SDKs work unchanged. Each
line is replayed through the gateway itself with
``X-Softmaxx-Priority: batch``: it gets the response cache, coalescing
and tenant budgets like any request, and the deadline scheduler only serves it
from spare capacity, so interactive traffic keeps its SLO. A line shed with
429 is retried after its ``Retry-After``; the batch is the queue.

By default state lives in memory. With ``state_dir`` files, batches and a
per-batch journal of finished lines are written to disk, so a restarted gateway
resumes unfinished batches where they stopped: only lines without a journaled
result are sent again, and a batch past its 24 h window ends ``expired`` with
the results it has (as OpenAI does). The state files hold the forwarded
``Authorization`` header so resumed lines bill the same tenant; they are
created with mode 0600. File contents then stay on disk and are read when needed,
so finished batches cost no memory beyond their description. The header is
forgotten when the batch ends.

Uploads and results expire (after ``retention_s``, or sooner if the client asks
for it) and are then deleted; see :meth:`BatchStore.expire`.

The store also runs Anthropic's message batches; what differs about them is in
:mod:`.message_batches`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import secrets
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import message_batches, stopping
from .batch_common import TERMINAL, BatchError, line_failed

logger = logging.getLogger(__name__)

BATCH_ENDPOINTS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/score",
)
COMPLETION_WINDOWS = ("24h",)
# Files of batches whose client never uploads or downloads one by id.
INTERNAL = "internal"
MAX_LINES = 50_000
DAY = 86_400
RETENTION_S = 30 * DAY  # as OpenAI keeps batch files
MESSAGE_RESULTS_S = 29 * DAY  # as Anthropic keeps results, from the batch's creation
RECORD_S = 90 * DAY  # how long an ended batch is listed once its files are gone
MIN_EXPIRY_S, MAX_EXPIRY_S = 3600, 30 * DAY  # what a client may ask for
SWEEP_S = 600.0
MAX_FILE_PAGE = 10_000
ACTIVE = ("validating", "in_progress", "finalizing", "cancelling")

# (url, body, headers) -> (status, json body, response headers)
Sender = Callable[[str, dict, dict[str, str]], Awaitable[tuple[int, Any, dict[str, str]]]]


def _id(prefix: str) -> str:
    return f"{prefix}{secrets.token_hex(12)}"


@dataclass(eq=False)
class StoredFile:
    id: str
    purpose: str
    filename: str
    owner: str | None
    size: int
    created_at: int
    # Where the content is: in memory, or on disk with a ``state_dir``.
    data: bytes | None = None
    path: Path | None = None
    expires_at: int | None = None

    @property
    def content(self) -> bytes:
        if self.data is not None:
            return self.data
        assert self.path is not None
        return self.path.read_bytes()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "file",
            "bytes": self.size,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "filename": self.filename,
            "purpose": self.purpose,
        }


def parse_batch_file(content: bytes, endpoint: str) -> tuple[list[dict], list[dict]]:
    """Validate a batch input file. Returns (requests, errors); any error
    fails the whole batch, as OpenAI does."""
    requests, errors, seen = [], [], set()
    # Not splitlines(): JSON may hold U+2028 and other line separators unescaped.
    lines = content.decode("utf-8", errors="replace").split("\n")
    for n, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append({"code": "invalid_json_line", "message": str(exc), "line": n})
            continue
        if not isinstance(item, dict):
            errors.append({"code": "invalid_request", "message": "not an object", "line": n})
            continue
        problem = None
        if not isinstance(item.get("custom_id"), str):
            problem = ("missing_required_parameter", "custom_id must be a string")
        elif item["custom_id"] in seen:
            problem = ("duplicate_custom_id", f"custom_id {item['custom_id']!r} repeats")
        elif item.get("method", "POST") != "POST":
            problem = ("invalid_method", "method must be POST")
        elif item.get("url") != endpoint:
            problem = ("mismatched_url", f"url must be the batch endpoint {endpoint}")
        elif not isinstance(item.get("body"), dict):
            problem = ("missing_required_parameter", "body must be an object")
        if problem is not None:
            errors.append({"code": problem[0], "message": problem[1], "line": n})
            continue
        seen.add(item["custom_id"])
        requests.append(item)
    if not requests and not errors:
        errors.append({"code": "empty_file", "message": "the input file has no requests"})
    if len(requests) > MAX_LINES:
        errors.append({"code": "too_many_requests", "message": f"at most {MAX_LINES} lines"})
    return requests, errors


def expiry_seconds(policy: Any, name: str) -> int | None:
    """The seconds of a client's ``expires_after`` / ``output_expires_after``."""
    if policy is None:
        return None
    if not isinstance(policy, dict) or policy.get("anchor") != "created_at":
        raise BatchError(400, f"{name}.anchor must be 'created_at'")
    seconds = policy.get("seconds")
    if type(seconds) is not int or not MIN_EXPIRY_S <= seconds <= MAX_EXPIRY_S:
        raise BatchError(
            400, f"{name}.seconds must be a whole number from {MIN_EXPIRY_S} to {MAX_EXPIRY_S}"
        )
    return seconds


def _ended_at(batch: dict[str, Any]) -> int:
    ends = ("completed_at", "failed_at", "cancelled_at", "expired_at")
    return next((batch[k] for k in ends if batch.get(k)), batch["created_at"])


def _is_messages(batch: dict[str, Any]) -> bool:
    return batch["endpoint"] == message_batches.MESSAGES_ENDPOINT


class BatchStore:
    """Files and batches, and the tasks that run them through ``send``.

    ``concurrency`` caps a batch's lines in flight (the scheduler's
    ``batch_reserve`` is the real limit upstream); a 429 line waits for its
    ``Retry-After`` (capped at ``max_retry_after``) and retries, up to
    ``max_retries`` times.

    ``state_dir`` makes files and batches durable (see the module docstring):
    the constructor loads what is there, and :meth:`resume` (which needs a
    running event loop) restarts the batches a previous process left active.

    Files are deleted ``retention_s`` after they were made; None keeps them until
    a client deletes them. A client can ask for less, not for more.

    An owner who has ``max_open`` unfinished batches cannot start another, and
    one whose files hold ``max_stored_bytes`` can neither upload nor start one.
    Results are always written, even past that: they are paid for. None = no
    limit. Without tenants all clients are one owner."""

    expiry_check_s = 60.0  # how often a running batch looks whether its window is over
    stop_grace_s = 60.0  # what lines in flight get once a batch is cancelled or expired

    def __init__(
        self,
        send: Sender,
        concurrency: int = 16,
        max_retries: int = 50,
        max_retry_after: float = 5.0,
        clock: Callable[[], float] = time.time,
        state_dir: str | os.PathLike[str] | None = None,
        retention_s: float | None = RETENTION_S,
        max_open: int | None = None,
        max_stored_bytes: int | None = None,
    ):
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if retention_s is not None and retention_s <= 0:
            raise ValueError("retention_s must be > 0, or None to keep files")
        if (max_open is not None and max_open < 1) or (max_stored_bytes is not None and max_stored_bytes < 1):
            raise ValueError("the batch limits must be > 0, or None for no limit")
        self.send = send
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.max_retry_after = max_retry_after
        self.clock = clock
        self.retention_s = retention_s
        self.max_open, self.max_stored_bytes = max_open, max_stored_bytes
        self._wake: dict[str, asyncio.Event] = {}  # by running batch: has it ended, or should it?
        self.expired_files = 0
        self._next_expiry = 0.0  # when expire() next has something to do
        self._sweeper: asyncio.Task | None = None
        self.files: dict[str, StoredFile] = {}
        self.batches: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.retries = 0
        self.lines_by_status: Counter[str] = Counter()
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.resumed_batches = 0
        self.resumed_lines = 0
        self.skipped_lines = 0
        if self.state_dir is not None:
            (self.state_dir / "files").mkdir(parents=True, exist_ok=True)
            (self.state_dir / "batches").mkdir(parents=True, exist_ok=True)
            self._load()

    # -- persistence ------------------------------------------------------
    def _write(self, path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def _save_file(self, f: StoredFile) -> None:
        """Write the description of a file whose content is on disk."""
        assert f.path is not None
        meta = {"id": f.id, "purpose": f.purpose, "filename": f.filename,
                "owner": f.owner, "created_at": f.created_at, "expires_at": f.expires_at}
        self._write(f.path.with_suffix(".json"), json.dumps(meta).encode())

    def _save_batch(self, batch: dict[str, Any]) -> None:
        if self.state_dir is not None:
            path = self.state_dir / "batches" / f"{batch['id']}.json"
            self._write(path, json.dumps(batch).encode())

    def _journal_path(self, batch_id: str) -> Path:
        assert self.state_dir is not None
        return self.state_dir / "batches" / f"{batch_id}.done.jsonl"

    def _journal(self, batch_id: str, i: int, result: dict) -> None:
        if self.state_dir is None:
            return
        path = self._journal_path(batch_id)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as fh:
            fh.write(json.dumps({"i": i, "result": result}) + "\n")

    def _read_journal(self, batch_id: str, n: int) -> list[dict | None]:
        results: list[dict | None] = [None] * n
        path = self._journal_path(batch_id)
        if path.exists():
            for raw in path.read_text().splitlines():
                try:  # a crash can leave a torn last line; that line is re-sent
                    rec = json.loads(raw)
                    if 0 <= rec["i"] < n:
                        results[rec["i"]] = rec["result"]
                except (ValueError, KeyError, TypeError):
                    continue
        return results

    def _load(self) -> None:
        assert self.state_dir is not None
        found = []
        for meta_path in (self.state_dir / "files").glob("*.json"):
            try:
                meta = json.loads(meta_path.read_text())
                path = meta_path.with_suffix(".bin")
                size = path.stat().st_size
            except (OSError, ValueError):
                continue
            found.append(StoredFile(
                meta["id"], meta["purpose"], meta["filename"], meta["owner"],
                size, meta["created_at"], path=path, expires_at=meta.get("expires_at"),
            ))
        for f in sorted(found, key=lambda f: (f.created_at, f.id)):
            self.files[f.id] = f
            if f.expires_at is None and self.retention_s is not None:
                # Kept without a limit until now: it gets a full period from here,
                # so that turning expiry on deletes nothing at once.
                f.expires_at = int(self.clock() + self.retention_s)
                self._save_file(f)
        loaded = []
        for path in (self.state_dir / "batches").glob("*batch_*.json"):
            try:
                loaded.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        for batch in sorted(loaded, key=lambda b: (b["created_at"], b["id"])):
            self.batches[batch["id"]] = batch
            if batch["status"] in TERMINAL and batch.pop("_headers", None):
                self._save_batch(batch)
        self._remove_leftovers()

    def _remove_leftovers(self) -> None:
        """Delete what a crash left behind: half-written files, and contents or
        journals that belong to nothing. Recent ones may be another process's
        work in progress (a rolling restart), so they wait for the next start."""
        assert self.state_dir is not None
        for path in [*(self.state_dir / "files").iterdir(), *(self.state_dir / "batches").iterdir()]:
            name = path.name
            if name.endswith(".done.jsonl"):
                partner = path.with_name(name.removesuffix(".done.jsonl") + ".json")
            elif name.endswith(".bin"):
                partner = path.with_suffix(".json")
            elif name.endswith(".json") and path.parent.name == "files":
                partner = path.with_suffix(".bin")
            elif not name.endswith(".tmp"):
                continue
            else:
                partner = None
            try:
                if partner is not None and partner.exists():
                    continue
                if time.time() - path.stat().st_mtime > 3600:
                    path.unlink()
            except OSError:
                continue

    async def start(self) -> list[str]:
        """:meth:`resume`, and from then on delete expired files on time even
        when no client calls."""
        resumed = await self.resume()
        if self._sweeper is None:
            self._sweeper = asyncio.create_task(self._sweep())
        return resumed

    async def _sweep(self) -> None:
        while True:
            self.expire()
            await asyncio.sleep(SWEEP_S)

    async def resume(self) -> list[str]:
        """Restart batches a previous process left unfinished. Returns their ids.

        Lines with a journaled result are kept, the rest are sent again; a
        batch that was cancelling is finished as cancelled, and one past its
        ``expires_at`` ends ``expired`` with the results it has."""
        resumed = []
        for batch in list(self.batches.values()):
            if batch["status"] not in ACTIVE or batch["id"] in self.tasks:
                continue
            source = self.files.get(batch["input_file_id"])
            requests = parse_batch_file(source.content, batch["endpoint"])[0] if source else []
            results = self._read_journal(batch["id"], len(requests))
            counts = batch["request_counts"]
            counts["completed"] = counts["failed"] = 0
            for r in results:
                if r is not None:
                    counts["failed" if line_failed(r) else "completed"] += 1
            done = sum(r is not None for r in results)
            self.resumed_batches += 1
            self.skipped_lines += done
            resumed.append(batch["id"])
            if source is None:
                now = int(self.clock())
                errors = [{"code": "input_file_missing", "message": "input file was lost"}]
                batch.pop("_headers", None)
                batch.update(status="failed", failed_at=now, errors={"object": "list", "data": errors})
                self._save_batch(batch)
            elif batch["status"] == "cancelling" or self.clock() >= batch["expires_at"]:
                if batch["status"] != "cancelling":
                    batch["_expired"] = True
                self._finish(batch, requests, results)
            else:
                self.resumed_lines += len(requests) - done
                headers = batch.get("_headers", {})
                self.tasks[batch["id"]] = asyncio.create_task(
                    self._run(batch, requests, headers, results)
                )
        return resumed

    # -- expiry -----------------------------------------------------------
    def expire(self) -> None:
        """Delete files past their ``expires_at``, and forget batches that ended
        long ago and have no files left.

        Every call that reads files or batches runs this first, so nobody sees
        an expired file; it returns at once unless something is due. The input
        of a batch that still runs stays on disk until the batch has ended, as a
        restart needs it."""
        now = self.clock()
        if now < self._next_expiry:
            return
        in_use = {b["input_file_id"] for b in self.batches.values() if b["status"] in ACTIVE}
        due = [math.inf]
        dropped: dict[str, int] = {}
        for f in list(self.files.values()):
            if f.expires_at is None or f.id in in_use:
                continue
            if now < f.expires_at:
                due.append(f.expires_at)
                continue
            dropped[f.id] = f.expires_at
            self.expired_files += 1
            self._try(self._drop_file, f.id)
        for batch in list(self.batches.values()):
            if batch["status"] not in TERMINAL:
                continue
            output = batch["output_file_id"]
            if (
                _is_messages(batch)
                and output is not None and output not in self.files
                and "_archived_at" not in batch
            ):
                batch["_archived_at"] = dropped.get(output, int(now))
                self._try(self._save_batch, batch)
            files = (batch[k] for k in ("input_file_id", "output_file_id", "error_file_id"))
            if self.retention_s is None or any(i in self.files for i in files):
                continue
            forget_at = _ended_at(batch) + RECORD_S
            if now < forget_at:
                due.append(forget_at)
            else:
                self._try(self._forget_batch, batch["id"])
        self._next_expiry = min(due)

    @staticmethod
    def _try(change: Callable[[Any], None], what: Any) -> None:
        """A disk that is full or read-only must not fail the call that happened
        to run :meth:`expire`; what stays on disk is tried again after a restart."""
        try:
            change(what)
        except OSError as exc:
            logger.warning("batch files: %s", exc)

    # -- files ------------------------------------------------------------
    def add_file(
        self, content: bytes, purpose: str, filename: str, owner: str | None,
        expires_after: dict[str, Any] | None = None,
    ) -> dict:
        if purpose not in ("batch", "batch_output"):
            raise BatchError(400, f"purpose {purpose!r} is not supported; use 'batch'")
        seconds = expiry_seconds(expires_after, "expires_after")
        self._check_room(owner, len(content))
        return self._add_file(content, purpose, filename, owner, seconds).as_dict()

    def _check_room(self, owner: str | None, size: int) -> None:
        """Refuse ``size`` more bytes if they would take the owner past the limit."""
        if self.max_stored_bytes is None:
            return
        self.expire()
        stored = sum(f.size for f in self.files.values() if f.owner == owner)
        if stored + size > self.max_stored_bytes:
            raise BatchError(
                413, f"your batch files hold {stored} bytes and this needs {size} more, past the limit of "
                f"{self.max_stored_bytes}; delete files or ended batches you no longer need",
                "storage_limit_exceeded",
            )

    def _check_open(self, owner: str | None) -> None:
        """Refuse a batch of an owner who has too many that have not ended."""
        if self.max_open is None:
            return
        running = sum(b["_owner"] == owner and b["status"] in ACTIVE for b in self.batches.values())
        if running >= self.max_open:
            raise BatchError(
                429, f"{running} of your batches have not ended, and the limit is {self.max_open}; "
                "wait for one to end or cancel one", "too_many_open_batches",
            )

    def _add_file(
        self, content: bytes, purpose: str, filename: str, owner: str | None,
        keep_s: float | None = None,
    ) -> StoredFile:
        """``keep_s`` is how long the client wants the file kept, if it said so."""
        now = int(self.clock())
        limits = [s for s in (keep_s, self.retention_s) if s is not None]
        f = StoredFile(
            _id("file-"), purpose, filename, owner, len(content), now, data=content,
            expires_at=int(now + min(limits)) if limits else None,
        )
        if self.state_dir is not None:
            f.path = self.state_dir / "files" / f"{f.id}.bin"
            self._write(f.path, content)
            self._save_file(f)
            f.data = None
        self.files[f.id] = f
        if f.expires_at is not None:
            self._next_expiry = min(self._next_expiry, f.expires_at)
        return f

    def get_file(self, file_id: str, owner: str | None) -> StoredFile:
        self.expire()
        f = self.files.get(file_id)
        gone = f is None or (f.expires_at is not None and self.clock() >= f.expires_at)
        if gone or f.owner != owner or f.purpose == INTERNAL:
            raise BatchError(404, f"No such File object: {file_id}", "file_not_found")
        return f

    def list_files(
        self, owner: str | None, purpose: str | None = None, limit: int = MAX_FILE_PAGE,
        after: str | None = None, order: str = "desc",
    ) -> dict[str, Any]:
        """The owner's files, newest first unless ``order`` is ``asc``."""
        if order not in ("asc", "desc"):
            raise BatchError(400, "order must be 'asc' or 'desc'")
        if not 1 <= limit <= MAX_FILE_PAGE:
            raise BatchError(400, f"limit must be between 1 and {MAX_FILE_PAGE}")
        self.expire()
        now = self.clock()
        mine = [
            f for f in self.files.values()
            if f.owner == owner and f.purpose != INTERNAL
            and (f.expires_at is None or now < f.expires_at)
        ]
        if order == "desc":
            mine.reverse()
        if after is not None:
            mine = mine[mine.index(self.get_file(after, owner)) + 1 :]
        if purpose is not None:
            mine = [f for f in mine if f.purpose == purpose]
        data = [f.as_dict() for f in mine[:limit]]
        return {
            "object": "list",
            "data": data,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "has_more": len(mine) > limit,
        }

    def delete_file(self, file_id: str, owner: str | None) -> dict:
        self.get_file(file_id, owner)
        self._drop_file(file_id)
        return {"id": file_id, "object": "file", "deleted": True}

    def _drop_file(self, file_id: str) -> None:
        self.files.pop(file_id, None)
        self._next_expiry = 0.0  # its batch may have no files left now
        if self.state_dir is not None:
            for suffix in (".bin", ".json"):
                (self.state_dir / "files" / f"{file_id}{suffix}").unlink(missing_ok=True)

    # -- batches ----------------------------------------------------------
    def get_batch(
        self, batch_id: str, owner: str | None, messages: bool = False
    ) -> dict[str, Any]:
        """``messages`` picks the API the batch must have come from: message
        batches and OpenAI batches do not see each other."""
        self.expire()
        b = self.batches.get(batch_id)
        if b is None or b["_owner"] != owner or _is_messages(b) != messages:
            raise BatchError(404, f"No such Batch object: {batch_id}", "batch_not_found")
        return b

    @staticmethod
    def public(batch: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in batch.items() if not k.startswith("_")}

    def batches_of(self, owner: str | None, messages: bool = False) -> list[dict[str, Any]]:
        """The owner's batches of one API, newest first."""
        self.expire()
        found = (b for b in self.batches.values() if b["_owner"] == owner)
        return [b for b in found if _is_messages(b) == messages][::-1]

    def list_batches(
        self, owner: str | None, limit: int = 20, after: str | None = None
    ) -> dict[str, Any]:
        """Newest first; ``after`` is the last id of the page before."""
        mine = self.batches_of(owner)
        if after is not None:
            mine = mine[mine.index(self.get_batch(after, owner)) + 1 :]
        data = [self.public(b) for b in mine[:limit]]
        return {
            "object": "list",
            "data": data,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "has_more": len(mine) > limit,
        }

    def create_batch(
        self, spec: dict[str, Any], owner: str | None, headers: dict[str, str]
    ) -> dict[str, Any]:
        endpoint = spec.get("endpoint")
        if endpoint not in BATCH_ENDPOINTS:
            raise BatchError(400, f"endpoint must be one of {', '.join(BATCH_ENDPOINTS)}")
        window = spec.get("completion_window", "24h")
        if window not in COMPLETION_WINDOWS:
            raise BatchError(400, "completion_window must be '24h'")
        keep_s = expiry_seconds(spec.get("output_expires_after"), "output_expires_after")
        source = self.get_file(str(spec.get("input_file_id")), owner)
        if source.purpose != "batch":
            raise BatchError(400, "input file must have purpose 'batch'")
        self._check_open(owner)
        self._check_room(owner, 1)  # its results need some
        requests, errors = parse_batch_file(source.content, endpoint)
        return self.public(
            self._start(
                source, endpoint, requests, errors, owner, headers, spec.get("metadata"), keep_s
            )
        )

    def create_message_batch(
        self, spec: dict[str, Any], owner: str | None, headers: dict[str, str]
    ) -> dict[str, Any]:
        """Start an Anthropic message batch (see :mod:`.message_batches`)."""
        content = message_batches.input_lines(spec)
        self._check_open(owner)
        self._check_room(owner, len(content))
        requests, _ = parse_batch_file(content, message_batches.MESSAGES_ENDPOINT)
        source = self._add_file(content, INTERNAL, "requests.jsonl", owner)
        return self._start(
            source, message_batches.MESSAGES_ENDPOINT, requests, [], owner, headers, None
        )

    def _start(
        self, source: StoredFile, endpoint: str, requests: list[dict], errors: list[dict],
        owner: str | None, headers: dict[str, str], metadata: Any,
        keep_s: int | None = None,
    ) -> dict[str, Any]:
        now = int(self.clock())
        messages = endpoint == message_batches.MESSAGES_ENDPOINT
        batch: dict[str, Any] = {
            "id": _id("msgbatch_" if messages else "batch_"),
            "object": "batch",
            "endpoint": endpoint,
            "errors": None,
            "input_file_id": source.id,
            "completion_window": COMPLETION_WINDOWS[0],
            "status": "validating",
            "output_file_id": None,
            "error_file_id": None,
            "created_at": now,
            "in_progress_at": None,
            "expires_at": now + 24 * 3600,
            "finalizing_at": None,
            "completed_at": None,
            "failed_at": None,
            "cancelling_at": None,
            "cancelled_at": None,
            "expired_at": None,
            "request_counts": {"total": 0, "completed": 0, "failed": 0},
            "metadata": metadata,
            "_owner": owner,
            "_headers": headers,
            "_keep_output_s": keep_s,
        }
        if errors:
            del batch["_headers"]
            batch.update(status="failed", failed_at=now, errors={"object": "list", "data": errors})
        else:
            batch["request_counts"]["total"] = len(requests)
            batch.update(status="in_progress", in_progress_at=now)
            self.tasks[batch["id"]] = asyncio.create_task(self._run(batch, requests, headers))
        self.batches[batch["id"]] = batch
        self._save_batch(batch)
        return batch

    def cancel(self, batch_id: str, owner: str | None, messages: bool = False) -> dict[str, Any]:
        batch = self.get_batch(batch_id, owner, messages)
        if batch["status"] in ("validating", "in_progress", "finalizing"):
            batch.update(status="cancelling", cancelling_at=int(self.clock()))
            self._save_batch(batch)
            if batch_id in self._wake:
                self._wake[batch_id].set()
        return self.public(batch)

    def message_results(self, batch_id: str, owner: str | None) -> StoredFile:
        """The results file of a message batch that has ended."""
        batch = self.get_batch(batch_id, owner, messages=True)
        found = self.files.get(batch["output_file_id"])
        if found is None and batch.get("_archived_at"):
            raise BatchError(404, f"The results of {batch_id} have expired")
        if found is None:
            raise BatchError(404, f"{batch_id} has no results: its status is {batch['status']}")
        return found

    def delete_message_batch(self, batch_id: str, owner: str | None) -> None:
        """Forget an ended message batch, with its requests and results."""
        batch = self.get_batch(batch_id, owner, messages=True)
        if batch["status"] not in TERMINAL:
            raise BatchError(400, f"{batch_id} is still processing; cancel it first")
        self._forget_batch(batch_id)  # first, so that a crash leaves no batch without files
        for file_id in (batch["input_file_id"], batch["output_file_id"]):
            if file_id is not None:
                self._drop_file(file_id)

    def _forget_batch(self, batch_id: str) -> None:
        del self.batches[batch_id]
        if self.state_dir is not None:
            (self.state_dir / "batches" / f"{batch_id}.json").unlink(missing_ok=True)

    async def _call(self, item: dict, headers: dict[str, str]) -> tuple[int, Any, dict]:
        for _ in range(self.max_retries + 1):
            status, body, reply_headers = await self.send(item["url"], item["body"], headers)
            if status != 429:
                break
            self.retries += 1
            wait = float(reply_headers.get("retry-after", 0.05) or 0.05)
            await asyncio.sleep(min(max(wait, 0.0), self.max_retry_after))
        return status, body, reply_headers

    async def _run(
        self,
        batch: dict,
        requests: list[dict],
        headers: dict[str, str],
        results: list[dict | None] | None = None,
    ) -> None:
        results = results if results is not None else [None] * len(requests)
        counts = batch["request_counts"]
        sem = asyncio.Semaphore(self.concurrency)

        async def one(i: int, item: dict) -> None:
            async with sem:
                if batch["status"] == "cancelling":
                    return
                if self.clock() >= batch["expires_at"]:
                    batch["_expired"] = True
                    return
                try:
                    status, body, reply_headers = await self._call(item, headers)
                except Exception as exc:  # one bad line must not kill the batch
                    error = {"code": "request_failed", "message": f"{type(exc).__name__}: {exc}"}
                    results[i] = {"custom_id": item["custom_id"], "response": None, "error": error}
                    counts["failed"] += 1
                    self.lines_by_status["error"] += 1
                    self._journal(batch["id"], i, results[i])
                    return
            counts["completed" if 200 <= status < 300 else "failed"] += 1
            self.lines_by_status[str(status)] += 1
            request_id = reply_headers.get("x-request-id") or _id("req_")
            response = {"status_code": status, "request_id": request_id, "body": body}
            results[i] = {"custom_id": item["custom_id"], "response": response, "error": None}
            self._journal(batch["id"], i, results[i])

        lines = [
            asyncio.create_task(one(i, item))
            for i, item in enumerate(requests)
            if results[i] is None
        ]
        try:
            await self._wait_for_lines(batch, lines)
        except asyncio.CancelledError:
            # Shutting down: a durable batch stays active for resume().
            if self.state_dir is None:
                self._finish(batch, requests, results)
            else:
                self.tasks.pop(batch["id"], None)
            raise
        self._finish(batch, requests, results)

    async def _wait_for_lines(self, batch: dict, lines: list[asyncio.Task]) -> None:
        """Until every line has ended, the client cancels the batch or its window
        is over. Lines in flight then get ``stop_grace_s`` to end, and are stopped:
        on a busy gateway they may only be waiting for a slot, for as long as it
        stays busy."""
        wake = self._wake[batch["id"]] = asyncio.Event()
        left = len(lines)
        broken: list[BaseException] = []  # a line handles its own errors; these are ours

        def ended(line: asyncio.Task) -> None:
            nonlocal left
            left -= 1
            if not line.cancelled() and line.exception() is not None:
                broken.append(line.exception())
            if broken or not left:
                wake.set()

        for line in lines:
            line.add_done_callback(ended)
        try:
            while left and not broken and batch["status"] != "cancelling":
                window = batch["expires_at"] - self.clock()
                if window <= 0:
                    batch["_expired"] = True
                    break
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(wake.wait(), min(window, self.expiry_check_s))
            if left and not broken:
                wake.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(wake.wait(), self.stop_grace_s)
        finally:
            del self._wake[batch["id"]]
            await stopping.stop([line for line in lines if not line.done()])
        if broken:
            raise broken[0]

    def _finish(self, batch: dict, requests: list[dict], results: list[dict | None]) -> None:
        """Write the result files and close the batch."""
        cancelled = batch["status"] == "cancelling"
        expired = batch.pop("_expired", False)
        if not cancelled and not expired:
            batch.update(status="finalizing", finalizing_at=int(self.clock()))
        purpose, keep_s = "batch_output", batch.get("_keep_output_s")
        ok, bad = [], []
        if _is_messages(batch):  # one file with every request in it
            purpose = INTERNAL
            keep_s = batch["created_at"] + MESSAGE_RESULTS_S - self.clock()
            if self.retention_s is None:
                keep_s = None
            for item, r in zip(requests, results, strict=True):
                ok.append(json.dumps(message_batches.result_line(item["custom_id"], r, cancelled)))
        else:
            for r in results:
                if r is None:
                    continue
                r = {"id": _id("batch_req_"), **r}
                (bad if line_failed(r) else ok).append(json.dumps(r))
        owner = batch["_owner"]
        for lines, key in ((ok, "output_file_id"), (bad, "error_file_id")):
            if lines:
                content = ("\n".join(lines) + "\n").encode()
                name = f"{batch['id']}_{key.split('_')[0]}.jsonl"
                batch[key] = self._add_file(content, purpose, name, owner, keep_s).id
        now = int(self.clock())
        if cancelled:
            batch.update(status="cancelled", cancelled_at=now)
        elif expired:
            batch.update(status="expired", expired_at=now)
        else:
            batch.update(status="completed", completed_at=now)
        batch.pop("_headers", None)
        self._save_batch(batch)
        if self.state_dir is not None:
            self._journal_path(batch["id"]).unlink(missing_ok=True)
        if _is_messages(batch):  # nobody can download the requests
            self._drop_file(batch["input_file_id"])
        self._next_expiry = 0.0  # the input is no longer in use
        self.tasks.pop(batch["id"], None)

    async def aclose(self) -> None:
        if self._sweeper is not None:
            self._sweeper.cancel()
            await asyncio.gather(self._sweeper, return_exceptions=True)
            self._sweeper = None
        for task in list(self.tasks.values()):
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    def stats(self) -> dict[str, Any]:
        by_status = Counter(b["status"] for b in self.batches.values())
        return {
            "files": len(self.files),
            "file_bytes": sum(f.size for f in self.files.values()),
            "expired_files": self.expired_files,
            "retention_s": self.retention_s,
            "batches": dict(by_status),
            "lines": dict(self.lines_by_status),
            "retries": self.retries,
            "persistent": self.state_dir is not None,
            "resumed_batches": self.resumed_batches,
            "resumed_lines": self.resumed_lines,
            "skipped_lines": self.skipped_lines,
        }

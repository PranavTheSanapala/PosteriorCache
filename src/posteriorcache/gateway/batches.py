"""OpenAI-compatible Batch API on top of the gateway's batch priority class.

Clients upload a JSONL file (``POST /v1/files``, ``purpose=batch``), start a
batch over it (``POST /v1/batches``) and later download the output file, the
same flow as OpenAI's Batch API, so the official SDKs work unchanged. Each
line is replayed through the gateway itself with
``X-PosteriorCache-Priority: batch``: it gets the response cache, coalescing
and tenant budgets like any request, and the deadline scheduler only serves it
from spare capacity, so interactive traffic keeps its SLO. A line shed with
429 is retried after its ``Retry-After``; the batch is the queue.

State lives in memory (files and batches are lost on restart), which is fine
for a 24 h completion window in front of one gateway replica.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

BATCH_ENDPOINTS = ("/v1/chat/completions",)
COMPLETION_WINDOWS = ("24h",)
MAX_LINES = 50_000
TERMINAL = ("completed", "failed", "cancelled", "expired")

# (url, body, headers) -> (status, json body, response headers)
Sender = Callable[[str, dict, dict[str, str]], Awaitable[tuple[int, Any, dict[str, str]]]]


class BatchError(Exception):
    """A client error on the files/batches API, rendered OpenAI style."""

    def __init__(self, status: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status, self.code = status, code


def _id(prefix: str) -> str:
    return f"{prefix}{secrets.token_hex(12)}"


@dataclass
class StoredFile:
    id: str
    purpose: str
    filename: str
    content: bytes
    owner: str | None
    created_at: int = field(default_factory=lambda: int(time.time()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "file",
            "bytes": len(self.content),
            "created_at": self.created_at,
            "filename": self.filename,
            "purpose": self.purpose,
        }


def parse_batch_file(content: bytes, endpoint: str) -> tuple[list[dict], list[dict]]:
    """Validate a batch input file. Returns (requests, errors); any error
    fails the whole batch, as OpenAI does."""
    requests, errors, seen = [], [], set()
    lines = content.decode("utf-8", errors="replace").splitlines()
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


class BatchStore:
    """Files and batches, and the tasks that run them through ``send``.

    ``concurrency`` caps a batch's lines in flight (the scheduler's
    ``batch_reserve`` is the real limit upstream); a 429 line waits for its
    ``Retry-After`` (capped at ``max_retry_after``) and retries, up to
    ``max_retries`` times."""

    def __init__(
        self,
        send: Sender,
        concurrency: int = 16,
        max_retries: int = 50,
        max_retry_after: float = 5.0,
        clock: Callable[[], float] = time.time,
    ):
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.send = send
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.max_retry_after = max_retry_after
        self.clock = clock
        self.files: dict[str, StoredFile] = {}
        self.batches: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.retries = 0
        self.lines_by_status: Counter[str] = Counter()

    # -- files ------------------------------------------------------------
    def add_file(self, content: bytes, purpose: str, filename: str, owner: str | None) -> dict:
        if purpose not in ("batch", "batch_output"):
            raise BatchError(400, f"purpose {purpose!r} is not supported; use 'batch'")
        f = StoredFile(_id("file-"), purpose, filename, content, owner)
        self.files[f.id] = f
        return f.as_dict()

    def get_file(self, file_id: str, owner: str | None) -> StoredFile:
        f = self.files.get(file_id)
        if f is None or f.owner != owner:
            raise BatchError(404, f"No such File object: {file_id}", "file_not_found")
        return f

    def delete_file(self, file_id: str, owner: str | None) -> dict:
        self.get_file(file_id, owner)
        del self.files[file_id]
        return {"id": file_id, "object": "file", "deleted": True}

    # -- batches ----------------------------------------------------------
    def get_batch(self, batch_id: str, owner: str | None) -> dict[str, Any]:
        b = self.batches.get(batch_id)
        if b is None or b["_owner"] != owner:
            raise BatchError(404, f"No such Batch object: {batch_id}", "batch_not_found")
        return b

    @staticmethod
    def public(batch: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in batch.items() if not k.startswith("_")}

    def list_batches(self, owner: str | None, limit: int = 20) -> dict[str, Any]:
        mine = [b for b in self.batches.values() if b["_owner"] == owner][::-1]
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
        source = self.get_file(str(spec.get("input_file_id")), owner)
        if source.purpose != "batch":
            raise BatchError(400, "input file must have purpose 'batch'")
        now = int(self.clock())
        batch: dict[str, Any] = {
            "id": _id("batch_"),
            "object": "batch",
            "endpoint": endpoint,
            "errors": None,
            "input_file_id": source.id,
            "completion_window": window,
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
            "request_counts": {"total": 0, "completed": 0, "failed": 0},
            "metadata": spec.get("metadata"),
            "_owner": owner,
        }
        requests, errors = parse_batch_file(source.content, endpoint)
        if errors:
            batch.update(status="failed", failed_at=now, errors={"object": "list", "data": errors})
        else:
            batch["request_counts"]["total"] = len(requests)
            batch.update(status="in_progress", in_progress_at=now)
            self.tasks[batch["id"]] = asyncio.create_task(self._run(batch, requests, headers))
        self.batches[batch["id"]] = batch
        return self.public(batch)

    def cancel(self, batch_id: str, owner: str | None) -> dict[str, Any]:
        batch = self.get_batch(batch_id, owner)
        if batch["status"] in ("validating", "in_progress", "finalizing"):
            batch.update(status="cancelling", cancelling_at=int(self.clock()))
        return self.public(batch)

    async def _call(self, item: dict, headers: dict[str, str]) -> tuple[int, Any, dict]:
        for _ in range(self.max_retries + 1):
            status, body, reply_headers = await self.send(item["url"], item["body"], headers)
            if status != 429:
                break
            self.retries += 1
            wait = float(reply_headers.get("retry-after", 0.05) or 0.05)
            await asyncio.sleep(min(max(wait, 0.0), self.max_retry_after))
        return status, body, reply_headers

    async def _run(self, batch: dict, requests: list[dict], headers: dict[str, str]) -> None:
        results: list[dict | None] = [None] * len(requests)
        counts = batch["request_counts"]
        sem = asyncio.Semaphore(self.concurrency)

        async def one(i: int, item: dict) -> None:
            async with sem:
                if batch["status"] == "cancelling":
                    return
                try:
                    status, body, reply_headers = await self._call(item, headers)
                except Exception as exc:  # noqa: BLE001 - one bad line must not kill the batch
                    error = {"code": "request_failed", "message": f"{type(exc).__name__}: {exc}"}
                    results[i] = {"custom_id": item["custom_id"], "response": None, "error": error}
                    counts["failed"] += 1
                    self.lines_by_status["error"] += 1
                    return
            counts["completed" if 200 <= status < 300 else "failed"] += 1
            self.lines_by_status[str(status)] += 1
            request_id = reply_headers.get("x-request-id") or _id("req_")
            response = {"status_code": status, "request_id": request_id, "body": body}
            results[i] = {"custom_id": item["custom_id"], "response": response, "error": None}

        try:
            await asyncio.gather(*(one(i, item) for i, item in enumerate(requests)))
        finally:
            self._finish(batch, results)

    def _finish(self, batch: dict, results: list[dict | None]) -> None:
        cancelled = batch["status"] == "cancelling"
        if not cancelled:
            batch.update(status="finalizing", finalizing_at=int(self.clock()))
        ok, bad = [], []
        for r in results:
            if r is None:
                continue
            r = {"id": _id("batch_req_"), **r}
            failed = r["error"] is not None or not 200 <= r["response"]["status_code"] < 300
            (bad if failed else ok).append(json.dumps(r))
        owner = batch["_owner"]
        for lines, key in ((ok, "output_file_id"), (bad, "error_file_id")):
            if lines:
                content = ("\n".join(lines) + "\n").encode()
                name = f"{batch['id']}_{key.split('_')[0]}.jsonl"
                batch[key] = self.add_file(content, "batch_output", name, owner)["id"]
        now = int(self.clock())
        if cancelled:
            batch.update(status="cancelled", cancelled_at=now)
        else:
            batch.update(status="completed", completed_at=now)
        self.tasks.pop(batch["id"], None)

    async def aclose(self) -> None:
        for task in list(self.tasks.values()):
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    def stats(self) -> dict[str, Any]:
        by_status = Counter(b["status"] for b in self.batches.values())
        return {
            "files": len(self.files),
            "batches": dict(by_status),
            "lines": dict(self.lines_by_status),
            "retries": self.retries,
        }

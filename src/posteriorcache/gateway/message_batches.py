"""Anthropic Message Batches (``/v1/messages/batches``) on the batch store.

The requests of a message batch arrive in one JSON body instead of an uploaded
file, and the results are one JSONL download in which every request appears,
also those that were canceled or expired. Between the two it is an ordinary
batch: :class:`.batches.BatchStore` runs the lines in the batch priority class
through ``/v1/messages``, journals them and resumes them after a restart.

This module only translates: a create body into the store's input lines, the
store's batch into a ``message_batch`` object, its results into result lines.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from .anthropic import error_body
from .batch_common import TERMINAL, BatchError, line_failed

MESSAGES_ENDPOINT = "/v1/messages"
MAX_REQUESTS = 100_000
MAX_BYTES = 256 * 1024 * 1024
MAX_PAGE = 1000
CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def input_lines(body: dict[str, Any]) -> bytes:
    """The create body's requests as a batch input file. A request that could
    not be matched to its result fails the whole call; what is wrong with its
    ``params`` is reported in its result, as Anthropic does."""
    requests = body.get("requests")
    if not isinstance(requests, list) or not requests:
        raise BatchError(400, "requests: must be a non-empty list")
    if len(requests) > MAX_REQUESTS:
        raise BatchError(413, f"requests: at most {MAX_REQUESTS} in a batch")
    lines, seen = [], set()
    for i, item in enumerate(requests):
        if not isinstance(item, dict):
            raise BatchError(400, f"requests.{i}: must be an object")
        custom_id = item.get("custom_id")
        if not isinstance(custom_id, str) or not CUSTOM_ID.fullmatch(custom_id):
            raise BatchError(
                400, f"requests.{i}.custom_id: must be 1 to 64 letters, digits, hyphens or underscores"
            )
        if custom_id in seen:
            raise BatchError(400, f"requests.{i}.custom_id: {custom_id!r} is used twice")
        if not isinstance(item.get("params"), dict):
            raise BatchError(400, f"requests.{i}.params: must be an object")
        seen.add(custom_id)
        lines.append(
            json.dumps({"custom_id": custom_id, "url": MESSAGES_ENDPOINT, "body": item["params"]})
        )
    return ("\n".join(lines) + "\n").encode()


def unsupported(params: dict[str, Any]) -> str | None:
    """Why a request that ``/v1/messages`` would take cannot run in a batch."""
    if params.get("stream"):
        return "stream: not supported in a batch"
    if params.get("max_tokens") == 0:
        return "max_tokens: must be at least 1 in a batch"
    return None


def result_line(custom_id: str, result: dict | None, cancelled: bool) -> dict[str, Any]:
    """One line of the results file. ``result`` is what the store recorded for
    the request, or None if the batch ended before it was sent."""
    if result is None:
        outcome: dict[str, Any] = {"type": "canceled" if cancelled else "expired"}
    elif not line_failed(result):
        outcome = {"type": "succeeded", "message": result["response"]["body"]}
    elif result["error"] is not None:
        outcome = {"type": "errored", "error": error_body(500, result["error"]["message"])}
    else:
        outcome = {"type": "errored", "error": result["response"]["body"]}
    return {"custom_id": custom_id, "result": outcome}


def _when(seconds: int | None) -> str | None:
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def message_batch(batch: dict[str, Any], base_url: str) -> dict[str, Any]:
    """The store's batch as Anthropic's ``message_batch`` object. The counts
    leave ``processing`` only once the whole batch has ended."""
    ended = batch["status"] in TERMINAL
    total, done, failed = (batch["request_counts"][k] for k in ("total", "completed", "failed"))
    counts = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
    if not ended:
        counts["processing"] = total
    else:
        rest = {"cancelled": "canceled", "expired": "expired"}.get(batch["status"], "errored")
        counts.update(succeeded=done, errored=failed)
        counts[rest] += total - done - failed
    status = "ended" if ended else "canceling" if batch["status"] == "cancelling" else "in_progress"
    end = next(
        (batch[k] for k in ("completed_at", "failed_at", "cancelled_at", "expired_at") if batch[k]),
        None,
    )
    results = f"{base_url.rstrip('/')}{MESSAGES_ENDPOINT}/batches/{batch['id']}/results"
    return {
        "id": batch["id"],
        "type": "message_batch",
        "processing_status": status,
        "request_counts": counts,
        "created_at": _when(batch["created_at"]),
        "expires_at": _when(batch["expires_at"]),
        "ended_at": _when(end),
        "cancel_initiated_at": _when(batch["cancelling_at"]),
        "archived_at": _when(batch.get("_archived_at")),
        "results_url": results if batch["output_file_id"] and not batch.get("_archived_at") else None,
    }


def message_batch_page(
    batches: list[dict[str, Any]], base_url: str, limit: int, before_id: str | None, after_id: str | None
) -> dict[str, Any]:
    """A page of ``batches`` (newest first). ``after_id`` continues towards
    older batches, ``before_id`` towards newer ones."""
    if not 1 <= limit <= MAX_PAGE:
        raise BatchError(400, f"limit: must be between 1 and {MAX_PAGE}")
    if before_id and after_id:
        raise BatchError(400, "before_id and after_id cannot be combined")
    ids = [b["id"] for b in batches]
    cursor = before_id or after_id
    if cursor and cursor not in ids:
        raise BatchError(404, f"No such message batch: {cursor}")
    if before_id:
        rest = batches[: ids.index(before_id)]
        page = rest[-limit:]
    else:
        rest = batches[ids.index(after_id) + 1 :] if after_id else batches
        page = rest[:limit]
    data = [message_batch(b, base_url) for b in page]
    return {
        "data": data,
        "has_more": len(rest) > len(page),
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }

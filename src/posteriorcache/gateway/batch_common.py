"""What the batch store and the message batch translation both need."""

from __future__ import annotations

TERMINAL = ("completed", "failed", "cancelled", "expired")


class BatchError(Exception):
    """A client error on a files or batches route, rendered in the style of
    the API that was called."""

    def __init__(self, status: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status, self.code = status, code


def line_failed(result: dict) -> bool:
    """Whether a finished line's record is an error."""
    return result["error"] is not None or not 200 <= result["response"]["status_code"] < 300

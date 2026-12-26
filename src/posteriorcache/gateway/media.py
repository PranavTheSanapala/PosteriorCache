"""Images in chat requests."""

from __future__ import annotations

from typing import Any

IMAGES_BELOW = "[image, shown below]"  # the text of a tool result that has none


def tool_images(call_id: Any, images: list[dict]) -> list[dict]:
    """User message parts showing the images a tool call returned, or ``[]``.
    With several calls in one turn, only the label says whose they are."""
    if not images:
        return []
    return [{"type": "text", "text": f"[returned by tool call {call_id}]"}, *images]

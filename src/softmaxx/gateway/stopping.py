"""Stopping calls that lost a race."""

from __future__ import annotations

import asyncio
from collections.abc import Collection

# The event loop alone would let a task that nobody waits for be collected.
_ending: set[asyncio.Future] = set()


def _ended(task: asyncio.Future) -> None:
    _ending.discard(task)
    if not task.cancelled():
        task.exception()  # nobody else will look at it


async def stop(tasks: Collection[asyncio.Future]) -> None:
    """Cancel ``tasks``, each exactly once, and wait until they have ended.

    ``asyncio.gather`` is not for this: it passes on every cancellation of whoever
    waits for it. When a client leaves, Starlette cancels the request again on each
    turn of the event loop, and a second one interrupts a call that is just closing
    its connection. The connection then stays open and the model server works on for
    nobody. Here the wait ends at once and the calls end by themselves."""
    for task in tasks:
        _ending.add(task)
        task.add_done_callback(_ended)
        task.cancel()
    if tasks:
        await asyncio.wait(tasks)

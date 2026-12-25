"""Waiting for concurrent requests to get as far as they can."""

import asyncio


async def settle(turns: int = 1000) -> None:
    """Let every other task run until it is blocked on something external,
    such as a test's gate. In-process requests advance a step per turn of the
    event loop, so counting turns holds on a stalled machine, where a fixed
    sleep can end before the requests have arrived. It does not wait for
    timers, sockets or threads."""
    for _ in range(turns):
        await asyncio.sleep(0)

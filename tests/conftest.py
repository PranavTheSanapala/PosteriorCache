import asyncio
import time

import pytest


@pytest.fixture
def arrivals():
    """``wait = arrivals(scheduler)``: ``await wait(n)`` returns once ``n``
    requests have reached the scheduler (queued, started or joined a call).
    Tests that depend on arrival order use it instead of a fixed sleep, which
    a busy machine can outlast."""

    def watch(scheduler):
        seen = 0

        def counted(method):
            def call(*args, **kwargs):
                nonlocal seen
                seen += 1
                return method(*args, **kwargs)

            return call

        scheduler.enqueue = counted(scheduler.enqueue)
        scheduler._join = counted(scheduler._join)

        async def wait(n):
            deadline = time.monotonic() + 5
            while seen < n:
                assert time.monotonic() < deadline, f"{seen} of {n} requests reached the scheduler"
                await asyncio.sleep(0.001)

        return wait

    return watch

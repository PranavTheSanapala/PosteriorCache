import asyncio

import pytest

from posteriorcache.gateway.scheduler import DeadlineScheduler, Overloaded


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run(coro):
    return asyncio.run(coro)


def test_admits_up_to_concurrency_without_queueing():
    async def main():
        s = DeadlineScheduler(2, clock=FakeClock())
        await s.acquire(10.0)
        await s.acquire(None)
        assert s.active == 2 and s.queued == 0
        s.release()
        s.release()
        assert s.active == 0

    run(main())


def test_waiters_released_earliest_deadline_first():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(1, clock=clock)
        await s.acquire()
        order = []

        async def waiter(name, deadline):
            async with s.slot(deadline):
                order.append(name)

        tasks = [
            asyncio.create_task(waiter("late", 30.0)),
            asyncio.create_task(waiter("none", None)),
            asyncio.create_task(waiter("early", 5.0)),
        ]
        await asyncio.sleep(0)
        assert s.queue_depth == 3
        s.release()
        await asyncio.gather(*tasks)
        assert order == ["early", "late", "none"]
        assert s.active == 0 and s.admitted == 4

    run(main())


def test_expired_waiter_is_shed_when_its_turn_comes():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(1, clock=clock)
        await s.acquire()
        doomed = asyncio.create_task(s.acquire(1.0))
        ok = asyncio.create_task(s.acquire(100.0))
        await asyncio.sleep(0)
        clock.now = 2.0
        s.release()
        with pytest.raises(Overloaded) as exc:
            await doomed
        assert exc.value.reason == "deadline"
        await ok
        assert s.active == 1 and s.shed["deadline"] == 1
        assert s.wait_seconds == pytest.approx(4.0)

    run(main())


def test_past_deadline_is_rejected_on_arrival():
    async def main():
        clock = FakeClock()
        clock.now = 5.0
        s = DeadlineScheduler(4, clock=clock)
        with pytest.raises(Overloaded):
            await s.acquire(5.0)
        assert s.active == 0

    run(main())


def test_full_queue_sheds_new_arrivals():
    async def main():
        s = DeadlineScheduler(1, max_queue=1)
        await s.acquire()
        waiting = asyncio.create_task(s.acquire())
        await asyncio.sleep(0)
        with pytest.raises(Overloaded) as exc:
            await s.acquire()
        assert exc.value.reason == "queue_full"
        s.release()
        await waiting
        assert s.stats()["shed_queue_full"] == 1
        assert s.stats()["max_queue_depth"] == 1

    run(main())


def test_cancelled_waiter_does_not_leak_a_slot():
    async def main():
        s = DeadlineScheduler(1)
        await s.acquire()
        gone = asyncio.create_task(s.acquire())
        await asyncio.sleep(0)
        gone.cancel()
        await asyncio.sleep(0)
        s.release()
        assert s.active == 0
        await s.acquire()
        assert s.active == 1

    run(main())


def test_rejects_zero_concurrency():
    with pytest.raises(ValueError):
        DeadlineScheduler(0)

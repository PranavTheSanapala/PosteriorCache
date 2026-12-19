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


def test_batch_never_takes_reserved_slots():
    async def main():
        s = DeadlineScheduler(3, clock=FakeClock(), batch_reserve=1)
        await s.acquire(priority="batch")
        await s.acquire(priority="batch")
        third = asyncio.create_task(s.acquire(priority="batch"))
        await asyncio.sleep(0)
        assert not third.done() and s.batch_queue_depth == 1
        await s.acquire(5.0)  # the reserved slot is still free for interactive work
        assert s.active == 3 and s.active_batch == 2
        s.release("batch")  # 1 free slot = the reserve: batch still waits
        await asyncio.sleep(0)
        assert not third.done()
        s.release()
        await third
        assert s.active_batch == 2 and s.admitted_batch == 3

    run(main())


def test_interactive_waiters_go_before_batch_waiters():
    async def main():
        s = DeadlineScheduler(1, clock=FakeClock())
        await s.acquire()
        order = []

        async def waiter(name, priority, deadline=None):
            async with s.slot(deadline, priority):
                order.append(name)

        tasks = [
            asyncio.create_task(waiter("batch-1", "batch")),
            asyncio.create_task(waiter("batch-2", "batch")),
            asyncio.create_task(waiter("chat", "interactive")),
        ]
        await asyncio.sleep(0)
        s.release()
        await asyncio.gather(*tasks)
        assert order == ["chat", "batch-1", "batch-2"]
        assert s.active == 0 and s.active_batch == 0

    run(main())


def test_batch_waits_while_interactive_queue_is_nonempty():
    async def main():
        s = DeadlineScheduler(2, clock=FakeClock())
        await s.acquire()
        await s.acquire()
        chat = asyncio.create_task(s.acquire(10.0))
        await asyncio.sleep(0)
        batch = asyncio.create_task(s.acquire(priority="batch"))
        await asyncio.sleep(0)
        assert not batch.done()  # a free-looking slot is not enough
        s.release()
        await chat
        assert not batch.done()
        s.release()
        await batch
        assert s.active_batch == 1

    run(main())


def test_full_batch_queue_sheds_and_cancelled_batch_does_not_leak():
    async def main():
        s = DeadlineScheduler(1, clock=FakeClock(), max_batch_queue=1)
        await s.acquire()
        waiting = asyncio.create_task(s.acquire(priority="batch"))
        await asyncio.sleep(0)
        with pytest.raises(Overloaded) as err:
            await s.acquire(priority="batch")
        assert err.value.reason == "queue_full"
        waiting.cancel()
        await asyncio.sleep(0)
        s.release()
        assert s.active == 0 and s.active_batch == 0

    run(main())


def test_rejects_bad_reserve_and_priority():
    with pytest.raises(ValueError):
        DeadlineScheduler(2, batch_reserve=2)

    async def main():
        with pytest.raises(ValueError):
            await DeadlineScheduler(1).acquire(priority="urgent")

    run(main())


def test_batch_priority_benchmark_fills_idle_capacity_within_slo():
    import importlib.util
    import sys
    from pathlib import Path

    bench = Path(__file__).resolve().parent.parent / "benchmarks"
    sys.path.insert(0, str(bench))
    try:
        spec = importlib.util.spec_from_file_location("batch_priority", bench / "batch_priority.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(bench))
    mod.DURATION_S = 120.0

    async def main():
        return [await mod.run(s, 4.0) for s in ("chat only", "shared FIFO", "priority r=4")]

    loop = mod.VirtualTimeLoop()
    try:
        alone, fifo, reserved = loop.run_until_complete(main())
    finally:
        loop.close()
    assert alone["slo"] == 1.0 and alone["batch"] == 0
    assert fifo["slo"] < 0.1  # chat stuck behind the batch job
    assert reserved["slo"] > 0.97 and reserved["batch"] > 0.8 * fifo["batch"]
    assert reserved["util"] > 2 * alone["util"]

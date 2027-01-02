import asyncio

import pytest

from softmaxx.gateway.scheduler import (
    CHAT_QUIET_S,
    DeadlineScheduler,
    Overloaded,
    default_batch_beside_chat,
    default_batch_min_slots,
)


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


def overloaded(**kwargs):
    """A full scheduler of 4 slots with a long interactive queue and 3 batch waiters."""
    clock = FakeClock()
    s = DeadlineScheduler(4, clock=clock, batch_patience=30.0, **kwargs)
    for _ in range(4):
        s.enqueue()
    chats = [s.enqueue() for _ in range(50)]
    return s, clock, chats, [s.enqueue(priority="batch") for _ in range(3)]


def test_overdue_batch_work_gets_its_slots_and_no_more():
    async def main():
        s, clock, _, jobs = overloaded(batch_min_slots=1)
        clock.now += 29
        s.release()
        assert s.active_batch == 0  # a short burst: chat goes first
        clock.now += 1
        assert s.stats()["batch_oldest_wait_seconds"] == 30
        for _ in range(5):
            s.release()
        assert [j.ticket.state for j in jobs] == ["started", "queued", "queued"]
        assert s.active == 4 and s.active_batch == 1
        s.release("batch")  # the next one is overdue too
        assert [j.ticket.state for j in jobs] == ["started", "started", "queued"]
        assert s.stats()["overdue_batch"] == 2

    run(main())


def test_without_min_slots_batch_work_waits_as_long_as_chat_does():
    async def main():
        s, clock, _, jobs = overloaded()
        clock.now += 1e6
        for _ in range(50):
            s.release()
        assert s.queue_depth == 0 and s.admitted_batch == 0
        s.release()
        assert jobs[0].ticket.state == "started" and s.overdue_batch == 0

    run(main())


def test_overdue_batch_work_may_use_a_reserved_slot():
    """Chat that keeps all but the reserved slots busy starves batches as well."""
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(4, clock=clock, batch_reserve=2, batch_min_slots=1)
        for _ in range(4):
            s.enqueue()
        job = s.enqueue(priority="batch")
        s.release()
        assert job.ticket.state == "queued"
        s.enqueue()
        clock.now += 31
        s.release()
        assert job.ticket.state == "started" and s.overdue_batch == 1

    run(main())


def test_a_batch_waiter_that_left_does_not_make_the_next_one_overdue():
    async def main():
        s = DeadlineScheduler(2, clock=FakeClock(), batch_min_slots=1, batch_patience=0.0)
        s.enqueue(), s.enqueue(), s.enqueue()
        gone = asyncio.create_task(s.acquire(priority="batch"))
        await asyncio.sleep(0)
        gone.cancel()
        await asyncio.gather(gone, return_exceptions=True)
        s.release()  # nobody is left in the batch queue
        assert s.active == 2 and s.active_batch == 0

    run(main())


@pytest.mark.parametrize("slots, expected", [(1, 0), (7, 0), (8, 1), (64, 1)])
def test_default_min_slots_take_at_most_an_eighth(slots, expected):
    assert default_batch_min_slots(slots) == expected


def test_batch_work_keeps_to_its_share_while_people_chat():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(8, clock=clock, batch_beside_chat=2)
        s.enqueue()
        jobs = [s.enqueue(priority="batch") for _ in range(10)]
        assert s.active_batch == 2 and s.active == 3  # five slots stay free for chat
        s.release("batch")
        assert s.active_batch == 2

        s.release()  # the last chat ends, but another turn may follow
        assert s.active_batch == 2
        clock.now += CHAT_QUIET_S - 1
        s.release("batch")
        assert s.active_batch == 2
        clock.now += 1
        s.release("batch")  # quiet: the next end of a call fills the gateway
        assert s.active_batch == 7 and all(j.ticket.state == "started" for j in jobs)

    run(main())


def test_long_batch_prompts_go_one_at_a_time_while_people_chat():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(8, clock=clock, batch_beside_chat=3, batch_chat_tokens=1000)
        s.enqueue()
        jobs = [s.enqueue(priority="batch", tokens=n) for n in (5000, 400, 600, 1, 900)]

        def running():
            return [j.ticket.tokens for j in jobs if j.ticket.state == "started"]

        assert running() == [5000]  # one may run, however long it is
        s.release("batch", 5000)
        assert running() == [5000, 400, 600]  # up to the limit, and in order
        s.release("batch", 400)
        assert running() == [5000, 400, 600, 1]
        s.release("batch", 600)
        assert running() == [5000, 400, 600, 1, 900]
        assert s.stats()["active_batch_tokens"] == 901

        long = [s.enqueue(priority="batch", tokens=5000) for _ in range(4)]
        s.release()
        clock.now += CHAT_QUIET_S
        s.release("batch", 1)
        assert all(j.ticket.state == "started" for j in long)  # nobody chats
        s.release("batch", 900)
        for _ in long:
            s.release("batch", 5000)
        assert s.active == s.active_batch == s.active_batch_tokens == 0

    run(main())


def test_an_abandoned_batch_call_does_not_block_those_behind_it():
    async def main():
        s = DeadlineScheduler(8, clock=FakeClock(), batch_chat_tokens=1000)
        s.enqueue()
        s.enqueue(priority="batch", tokens=800)
        gone = asyncio.create_task(s.acquire(priority="batch", tokens=5000))
        await asyncio.sleep(0)
        small = s.enqueue(priority="batch", tokens=100)
        gone.cancel()
        await asyncio.gather(gone, return_exceptions=True)
        s.release("batch", 800)
        assert small.ticket.state == "started" and s.active_batch_tokens == 100

    run(main())


def test_batch_work_alone_may_fill_the_gateway():
    async def main():
        s = DeadlineScheduler(8, clock=FakeClock(), batch_beside_chat=2)
        for _ in range(10):
            s.enqueue(priority="batch")
        assert s.active_batch == 8

    run(main())


@pytest.mark.parametrize("slots, promised, expected", [(1, 0, 1), (4, 0, 1), (16, 1, 4), (16, 6, 6)])
def test_batch_share_beside_chat_by_default(slots, promised, expected):
    assert default_batch_beside_chat(slots, promised) == expected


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
    with pytest.raises(ValueError):
        DeadlineScheduler(2, batch_min_slots=2)
    with pytest.raises(ValueError):
        DeadlineScheduler(4, batch_reserve=2, batch_min_slots=3)
    with pytest.raises(ValueError):
        DeadlineScheduler(4, batch_beside_chat=0)
    with pytest.raises(ValueError):
        DeadlineScheduler(4, batch_chat_tokens=0)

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


def test_interactive_joiner_promotes_a_queued_batch_call():
    async def main():
        s = DeadlineScheduler(max_concurrency=2, batch_reserve=1)
        await s.acquire(priority="batch")
        ahead = s.enqueue(priority="batch")
        queued = s.enqueue(priority="batch")
        assert s.batch_queue_depth == 2
        joined = queued.ticket.join()
        # the reserved slot is free, so the promoted call starts at once
        await asyncio.wait_for(asyncio.gather(joined.wait(), queued.wait(), queued.ticket.granted()), 1)
        assert queued.ticket.priority == "interactive"
        assert s.batch_queue_depth == 1 and ahead.ticket.state == "queued"
        assert (s.active, s.active_batch, s.promoted) == (2, 1, 1)
        s.release("interactive")
        s.release("batch")
        await asyncio.wait_for(ahead.wait(), 1)
        s.release("batch")
        assert (s.active, s.active_batch) == (0, 0)

    run(main())


def test_joiner_with_an_earlier_deadline_moves_the_call_forward():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(max_concurrency=1, clock=clock)
        await s.acquire()
        slow = s.enqueue(deadline=100)
        other = s.enqueue(deadline=50)
        slow.ticket.join(deadline=10)
        slow.ticket.join(priority="batch")  # less urgent: changes nothing
        assert s.queue_depth == 2
        s.release()
        assert (slow.ticket.state, other.ticket.state) == ("started", "queued")
        s.release(slow.ticket.priority)
        assert other.ticket.state == "started"
        assert s.promoted == 0

    run(main())


def test_each_claim_is_shed_on_its_own_deadline():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(max_concurrency=1, clock=clock)
        await s.acquire()
        first = s.enqueue(deadline=5)
        batch = first.ticket.join(priority="batch")
        clock.now = 6
        rival = s.enqueue(deadline=20)
        s.release()
        with pytest.raises(Overloaded, match="deadline"):
            await first.wait()
        # the batch client still wants the answer, but at batch priority
        assert rival.ticket.state == "started"
        assert first.ticket.state == "queued" and s.batch_queue_depth == 1
        s.release()
        await asyncio.wait_for(batch.wait(), 1)
        assert first.ticket.priority == "batch"
        s.release("batch")
        assert (s.active, s.active_batch) == (0, 0)
        assert s.shed == {"queue_full": 0, "deadline": 1}

    run(main())


def test_call_is_dropped_once_every_claim_is_shed():
    async def main():
        clock = FakeClock()
        s = DeadlineScheduler(max_concurrency=1, clock=clock)
        await s.acquire()
        first = s.enqueue(deadline=5)
        second = first.ticket.join(deadline=7)
        clock.now = 8
        with pytest.raises(Overloaded):
            first.ticket.join(deadline=7.5)
        s.release()
        for wait in (first.wait(), second.wait(), first.ticket.granted()):
            with pytest.raises(Overloaded):
                await wait
        assert first.ticket.state == "shed" and s.active == 0
        with pytest.raises(ValueError, match="shed"):
            first.ticket.join()

    run(main())


def test_batch_overload_benchmark_shows_starvation_and_its_price(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    from batch_overload import run as simulate

    load = "40 a second (overloaded)"
    before = simulate(load, "no slot of its own", 120.0)
    now = simulate(load, "1 slot after 30 s (default)", 120.0)
    assert before["lines"] == 16  # those that started before chat filled the slots
    assert now["lines"] > before["lines"] + 30
    assert now["served"] > before["served"] - 1 / 16

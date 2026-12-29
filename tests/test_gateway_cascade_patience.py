"""The cascade starts the large model when the small one is silent too long.

Runs in virtual time (a "second" costs nothing, and order is exact), except for
the gateway tests at the end."""

import asyncio
import sys
import time
from pathlib import Path

import httpx
import pytest
from cascades import cascade_with_bar
from fastapi.testclient import TestClient

from softmaxx.gateway.__main__ import build_app, build_parser
from softmaxx.gateway.app import create_app
from softmaxx.gateway.cascade import (
    PATIENCE_SAMPLES,
    _LargeTimes,
    current_category,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
from cost_routing import VirtualTimeLoop

BODY = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
SILENT = 1000.0


class Server:
    """Replies with its name after ``wait_s``; a stream says nothing until then."""

    def __init__(self, name: str, wait_s: float, error: Exception | None = None):
        self.name, self.wait_s, self.error = name, wait_s, error
        self.calls = self.cancelled = 0
        self.logprob = -0.05

    async def _wait(self):
        self.calls += 1
        try:
            await asyncio.sleep(self.wait_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.error is not None:
            raise self.error

    async def complete(self, body):
        await self._wait()
        message = {"role": "assistant", "content": self.name}
        lps = {"content": [{"token": self.name, "logprob": self.logprob}]}
        choice = {"index": 0, "message": message, "finish_reason": "stop", "logprobs": lps}
        return {"id": "x", "model": self.name, "choices": [choice], "usage": {"total_tokens": 50}}

    async def stream(self, body):
        await self._wait()
        for letter in self.name:
            lps = {"content": [{"token": letter, "logprob": self.logprob}]}
            choice = {"index": 0, "delta": {"content": letter}, "logprobs": lps}
            yield {"id": "x", "model": self.name, "choices": [choice]}
        yield {"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}


async def cancel_rest() -> None:
    rest = asyncio.all_tasks() - {asyncio.current_task()}
    for task in rest:
        task.cancel()
    await asyncio.gather(*rest, return_exceptions=True)


def virtual(coro):
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.run_until_complete(cancel_rest())
        loop.close()


def loop_clock():
    """The event loop's time; after the loop has ended, the last one read."""
    last = 0.0

    def now() -> float:
        nonlocal last
        try:
            last = asyncio.get_running_loop().time()
        except RuntimeError:
            pass
        return last

    return now


async def ask(c, commit: int | None = None) -> tuple[str, float]:
    """The answer's text and the seconds it took."""
    loop = asyncio.get_running_loop()
    sent = loop.time()
    if commit is None:
        text = (await c.complete(BODY))["choices"][0]["message"]["content"]
    else:
        text = ""
        async for chunk in c.stream({**BODY, "stream": True}):
            text += "".join(ch["delta"].get("content") or "" for ch in chunk["choices"])
    return text, round(loop.time() - sent, 6)


def cascade(small, large, commit: int | None = None, **kwargs):
    kwargs.setdefault("policy", "cascade")
    return cascade_with_bar(small, large, stream_commit_tokens=commit or 0, **kwargs)


async def warm(c, commit: int | None = None, n: int = PATIENCE_SAMPLES) -> None:
    for _ in range(n):
        await ask(c, commit)


MODES = pytest.mark.parametrize("commit", [None, 0, 2])  # plain, buffered stream, early commit


@MODES
def test_a_silent_small_model_is_overtaken(commit):
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s = SILENT
        return await ask(c, commit)

    assert virtual(go()) == ("large", 5.0)  # twice the usual 1 s, then the large model's 3 s
    assert small.cancelled == 1
    assert (c.counts["large_early"], c.counts["small_overtaken"], c.counts["escalated"]) == (1, 1, 1)
    assert c.small_faults == 1
    # Silence says nothing about the quality of the answers.
    assert c.posteriors["default"].b == 1.0


@MODES
def test_a_late_small_model_can_still_win(commit):
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s = 4.0
        return await ask(c, commit)

    assert virtual(go()) == ("small", 4.0)
    assert large.cancelled == 1 and c.small_faults == 0
    assert (c.counts["large_early"], c.counts["small_overtaken"]) == (1, 0)
    assert 0 < c.large_tokens < 50  # the dropped call's prompt is billed


@MODES
def test_a_late_small_reply_that_is_rejected_waits_for_the_running_large_call(commit):
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s, small.logprob = 4.0, -5.0
        return await ask(c, commit)

    assert virtual(go()) == ("large", 5.0)
    assert large.calls == 1


@MODES
def test_a_failing_large_model_leaves_the_small_one_running(commit):
    small = Server("small", 1.0)
    large = Server("large", 0.5, error=httpx.ConnectError("down"))
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s = 8.0
        late = await ask(c, commit)
        small.wait_s, small.error = 8.0, httpx.ReadTimeout("silent")
        with pytest.raises(httpx.ConnectError):
            await ask(c, commit)
        return late

    assert virtual(go()) == ("small", 8.0)


def test_silence_pauses_the_small_model():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, fail_threshold=2, pause_s=1e6)

    async def go():
        await warm(c)
        small.wait_s = SILENT
        return [(await ask(c))[1] for _ in range(4)]

    assert virtual(go()) == [5.0, 5.0, 3.0, 3.0]
    assert not c.small_healthy


def test_nothing_starts_early_until_the_usual_wait_is_known():
    small, large = Server("small", 1.0), Server("large", 1.0)
    c = cascade(small, large)

    async def go():
        await warm(c, n=PATIENCE_SAMPLES - 1)
        small.wait_s = 50.0
        return await ask(c)

    assert virtual(go()) == ("small", 50.0)


@pytest.mark.parametrize("kwargs", [{"patience": 0}, {"policy": "small"}])
def test_patience_can_be_off(kwargs):
    small, large = Server("small", 1.0), Server("large", 1.0)
    c = cascade(small, large, **kwargs)

    async def go():
        await warm(c)
        small.wait_s = 50.0
        return await ask(c)

    assert virtual(go()) == ("small", 50.0)
    assert large.calls == 0


def test_short_waits_have_a_floor():
    small, large = Server("small", 0.01), Server("large", 1.0)
    c = cascade(small, large, min_patience_s=0.25)

    async def go():
        await warm(c)
        small.wait_s = 0.2  # 20 times the usual, but not worth a large call
        return await ask(c)

    assert virtual(go()) == ("small", 0.2)
    assert large.calls == 0


def test_each_category_has_its_own_usual_wait():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large)

    async def go():
        await warm(c)
        current_category.set("essays")
        small.wait_s = 1.5
        await warm(c)  # judged by all categories' waits at first, then by its own
        small.wait_s = 2.9
        return await ask(c)

    assert virtual(go()) == ("small", 2.9)
    assert large.calls == 0
    assert c.cascade_stats()["patience_s"] == {"reply": {"default": 2.0, "essays": 3.0}}


def test_a_model_that_got_slower_for_good_is_used_again():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, fail_threshold=10**9)

    async def go():
        await warm(c)
        small.wait_s = 6.0
        return [(await ask(c))[0] for _ in range(10)]

    answers = virtual(go())
    assert answers[0] == "large" and answers[-1] == "small"


def usual(c, commit: int | None = None) -> float:
    return c._patience_s("commit" if commit else "reply", "default")


@MODES
def test_patience_does_not_grow_during_an_outage(commit):
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, commit, fail_threshold=2, pause_s=0.0)

    async def go():
        await warm(c, commit)
        small.wait_s = SILENT
        during = [await ask(c, commit) for _ in range(30)]
        small.wait_s = 1.0
        await asyncio.sleep(100)  # past the call left running
        after = await ask(c, commit)
        return during, after

    during, after = virtual(go())
    assert during == [("large", 5.0)] * 30
    assert after == ("small", 1.0)
    assert usual(c, commit) == 2.0  # the outage's waits are forgotten
    assert c.small_healthy and c.counts["small_late"] == 0
    assert small.cancelled == 30  # none is left behind
    assert c.counts["small_overtaken"] == c.counts["escalated"] == 30
    assert c.counts["small_failed"] == 0


def test_stragglers_count_once_the_small_model_replies():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large)

    async def go():
        await warm(c)
        for _ in range(3):  # never two in a row
            small.wait_s = SILENT
            await ask(c)
            assert small.cancelled == c.counts["small_overtaken"]
            small.wait_s = 1.0
            await ask(c)

    virtual(go())
    assert usual(c) == 10.0  # twice the 5 s they were given


@MODES
def test_a_late_reply_shows_the_server_is_slow_not_silent(commit):
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s = 12.0
        for _ in range(2):
            assert await ask(c, commit) == ("large", 5.0)
        assert usual(c, commit) == 2.0  # not known yet
        assert small.cancelled == 1  # the first; the second runs on
        await asyncio.sleep(10)

    virtual(go())
    assert small.cancelled == 1
    assert c.counts["small_late"] == 1
    assert usual(c, commit) == 10.0  # 95th percentile of 20 x 1 s, 5 s and 12 s, twice
    assert c.small_faults == 2  # still too late to be of use
    assert c.counts["small_overtaken"] == c.counts["escalated"] == 2
    assert c.posteriors["default"].b == 1.0
    assert c.small_tokens > 0


def test_a_call_left_running_ends_with_its_error_or_its_limit():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, fail_threshold=10)

    async def go():
        await warm(c)
        small.wait_s, small.error = 8.0, httpx.ReadTimeout("silent")
        await ask(c)
        await ask(c)
        await asyncio.sleep(10)
        assert (small.cancelled, c.small_faults) == (1, 2)  # its error is not a third fault
        small.wait_s = SILENT
        await ask(c)
        await asyncio.sleep(14.9)  # 10 times the patience of 2 s, 5 s of them already gone
        assert small.cancelled == 1
        await asyncio.sleep(0.2)
        assert small.cancelled == 2

    virtual(go())
    assert c.counts["small_failed"] == c.counts["small_late"] == 0


def test_only_one_overtaken_call_is_left_running():
    small, large = Server("small", 1.0), Server("large", 3.0)
    c = cascade(small, large, fail_threshold=10**9)

    async def go():
        await warm(c)
        small.wait_s = SILENT
        await asyncio.gather(*(ask(c) for _ in range(8)))
        return small.cancelled

    assert virtual(go()) == 7


@MODES
def test_a_client_that_leaves_cancels_both_calls(commit):
    small, large = Server("small", 1.0), Server("large", SILENT)
    c = cascade(small, large, commit)

    async def go():
        await warm(c, commit)
        small.wait_s = SILENT
        task = asyncio.ensure_future(ask(c, commit))
        await asyncio.sleep(10)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return task.cancelled()

    assert virtual(go())
    assert (small.cancelled, large.cancelled) == (1, 1)
    assert c.small_faults == 0


def test_rejects_a_patience_below_one():
    for patience in (-1, 0.5, float("nan")):
        with pytest.raises(ValueError):
            cascade(Server("small", 1), Server("large", 1), patience=patience)


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_answers_past_a_silent_server_and_reports_it(stream):
    """Over HTTP in real time, with the small server accepting and then silent."""
    small, large = Server("small", 0.0), Server("large", 0.0)
    c = cascade(small, large, min_patience_s=0.01, fail_threshold=1)
    with TestClient(create_app(c)) as client:

        def send(text: str):
            body = {**BODY, "messages": [{"role": "user", "content": text}], "stream": stream}
            return client.post("/v1/chat/completions", json=body)

        for i in range(PATIENCE_SAMPLES):
            assert send(f"q{i}").status_code == 200
        before = c.counts["small_overtaken"]
        small.wait_s = SILENT
        reply = send("while silent")
        assert reply.status_code == 200 and "large" in reply.text
        st = client.get("/stats").json()["cascade"]
        assert st["small_overtaken"] == before + 1 and not st["small_healthy"]
        assert st["patience"] == 2.0 and st["patience_s"]["reply"]["default"] >= 0.01
        text = client.get("/metrics").text
    assert f'softmaxx_cascade_small_errors_total{{kind="overtaken"}} {before + 1}' in text
    assert f"softmaxx_cascade_large_early_total {st['large_early']}" in text


def test_gateway_reports_late_replies_as_slowness():
    small, large = Server("small", 0.0), Server("large", 0.0)
    c = cascade(small, large, min_patience_s=0.1)
    with TestClient(create_app(c)) as client:

        def send(text: str):
            body = {**BODY, "messages": [{"role": "user", "content": text}]}
            assert client.post("/v1/chat/completions", json=body).status_code == 200

        for i in range(PATIENCE_SAMPLES):
            send(f"q{i}")
        small.wait_s = 0.4
        send("slow")
        send("slow again")
        deadline = time.monotonic() + 10
        while not c.counts["small_late"] and time.monotonic() < deadline:
            client.get("/healthz")  # let the gateway's loop run
        assert client.get("/stats").json()["cascade"]["small_late"] == 1
        assert "softmaxx_cascade_small_late_total 1" in client.get("/metrics").text


def test_patience_flag():
    flags = ["--cascade-small", "mock", "--cascade-min-logprob", "-1", "--cascade-patience", "3.5"]
    app = build_app(build_parser().parse_args(flags))
    with TestClient(app) as client:
        assert client.get("/stats").json()["cascade"]["patience"] == 3.5


# -- a small model that is too slow for good ----------------------------------


def slow(large_s: float = 2.0, commit: int | None = None, **kwargs):
    """A small model that takes 1 s and a large one, with both usual times known."""
    small, large = Server("small", 1.0), Server("large", large_s)
    c = cascade(small, large, commit, pause_s=10.0, **kwargs)

    async def learn():
        await warm(c, commit)
        c.policy = "large"
        await warm(c, commit)
        c.policy = "cascade"

    c.clock = loop_clock()
    return small, large, c, learn


async def every_second(c, commit, n: int) -> list[tuple[str, float]]:
    tasks = []
    for _ in range(n):
        tasks.append(asyncio.ensure_future(ask(c, commit)))
        await asyncio.sleep(1)
    return await asyncio.gather(*tasks)


@MODES
def test_a_model_slower_than_the_limit_does_not_get_its_requests_back(commit):
    small, _, c, learn = slow(commit=commit)

    async def go():
        await learn()
        small.wait_s = 8.0
        return await every_second(c, commit, 300)

    answers = virtual(go())
    assert {who for who, _ in answers} == {"large"}
    assert max(s for _, s in answers) <= 8.0  # the limit of 3 x 2 s, then the large model
    assert usual(c, commit) == 6.0
    # Once it is known to be slow, testing it holds nobody up.
    assert {s for _, s in answers[100:]} == {2.0}
    assert small.calls > PATIENCE_SAMPLES + 10


@MODES
def test_without_the_limit_it_does(commit):
    small, _, c, learn = slow(commit=commit, max_slowdown=0)

    async def go():
        await learn()
        small.wait_s = 8.0
        return await every_second(c, commit, 300)

    assert virtual(go())[-1] == ("small", 8.0)


@MODES
@pytest.mark.parametrize("recovered_s", [1.0, 5.0])  # faster than the large model, or just allowed
def test_it_is_used_again_once_it_replies_within_the_limit(commit, recovered_s):
    small, _, c, learn = slow(commit=commit)

    async def go():
        await learn()
        small.wait_s = 8.0
        await every_second(c, commit, 200)
        assert not c.small_healthy
        small.wait_s = recovered_s
        await every_second(c, commit, 40)
        return await ask(c, commit)

    assert virtual(go()) == ("small", recovered_s)
    assert c.small_healthy


def test_a_silent_server_known_to_be_slow_holds_nobody_up():
    small, _, c, learn = slow()

    async def go():
        await learn()
        small.wait_s = 8.0
        await every_second(c, None, 200)
        waits = c._waits["reply", "default"].samples()
        small.wait_s = SILENT
        answers = await every_second(c, None, 200)
        return answers[20:], waits, c._waits["reply", "default"].samples()

    answers, before, after = virtual(go())
    assert set(answers) == {("large", 2.0)}
    # Being dropped after the large model's 2 s is not a wait of 2 s.
    assert after.count(2.0) == before.count(2.0) == 0


def test_the_limit_needs_large_replies_in_the_same_category():
    small, _, c, learn = slow()

    async def go():
        await learn()
        assert c._slowest_allowed("reply", "default") == 6.0
        current_category.set("essays")
        small.wait_s = 20.0
        assert c._slowest_allowed("reply", "essays") is None

    virtual(go())


@pytest.mark.parametrize(
    "extra, delta, seconds",
    [
        ({}, {"content": "x"}, 3.0),  # as far as the small model's commit
        ({"response_format": {"type": "json_object"}}, {"content": "{"}, 6.0),  # checked whole
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, {"content": "x"}, 3.0),
        (
            {"tools": [{"type": "function", "function": {"name": "f"}}]},
            {"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": ""}}]},
            6.0,
        ),
    ],
)
def test_a_large_stream_is_timed_as_far_as_the_small_one_is_held_back(extra, delta, seconds):
    class Ticking(Server):
        async def stream(self, body):
            for _ in range(6):
                await asyncio.sleep(1)
                yield {"id": "x", "choices": [{"index": 0, "delta": delta}]}

    c = cascade(Server("small", 1.0), Ticking("large", 0.0), commit=3, policy="large")

    async def go():
        async for _ in c.stream({**BODY, **extra, "stream": True}):
            pass

    virtual(go())
    ((wait_for, _),) = c._large_waits
    (waits,) = c._large_waits.values()
    assert wait_for == "commit" and waits.samples() == [seconds]


def test_rejects_a_slowdown_below_one():
    for limit in (-1, 0.5, float("nan")):
        with pytest.raises(ValueError):
            cascade(Server("small", 1), Server("large", 1), max_slowdown=limit)


@MODES
def test_replies_over_the_limit_that_beat_the_large_model_pause_the_small_one(commit):
    """At 7 s the small model beats the large one that is started at 6 s, so it
    is never overtaken. It is over the limit all the same."""
    small, large, c, learn = slow(commit=commit)

    async def go():
        await learn()
        while small.wait_s < 7.0:  # slowly enough to stay within patience
            small.wait_s = min(7.0, small.wait_s * 1.01)
            await every_second(c, commit, 10)
        return await every_second(c, commit, 100)

    answers = virtual(go())
    assert set(answers[20:]) == {("large", 2.0)}
    assert c.counts["small_too_slow"] >= c.fail_threshold
    assert not c.small_healthy


@MODES
def test_one_straggler_over_the_limit_changes_nothing(commit):
    small, _, c, learn = slow(commit=commit, patience=100)

    async def go():
        await learn()
        for wait_s in (7.0, 1.0, 7.0, 1.0, 7.0, 1.0):
            small.wait_s = wait_s
            assert await ask(c, commit) == ("small", wait_s)

    virtual(go())
    assert c.counts["small_too_slow"] == 3 and c.small_faults == 0


# -- timing the large model when the small one answers everything --------------


def lonely(commit: int | None = None, **kwargs):
    """A small model whose answers are always good, so the large one gets nothing."""
    small, large = Server("small", 1.0), Server("large", 2.0)
    kwargs.setdefault("time_large", 0.1)
    c = cascade(small, large, commit, pause_s=10.0, **kwargs)
    c.clock = loop_clock()
    return small, large, c


KIND = {None: "reply", 0: "reply", 2: "commit"}


@MODES
def test_the_large_model_is_timed_until_its_usual_time_is_known(commit):
    _, large, c = lonely(commit, refresh_large_s=0)

    async def go():
        answers = await every_second(c, commit, 190)
        await asyncio.sleep(5)
        assert large.calls < PATIENCE_SAMPLES
        assert c._slowest_allowed(KIND[commit], "default") is None
        answers += await every_second(c, commit, 400)
        await asyncio.sleep(5)
        return answers

    # Nobody waits for these calls, or gets their answer.
    assert set(virtual(go())) == {("small", 1.0)}
    assert c._slowest_allowed(KIND[commit], "default") == 6.0
    assert c.counts["large_timed"] == large.calls == PATIENCE_SAMPLES  # and then no more
    assert large.cancelled == 0
    assert c.counts["escalated"] == c.counts["large_early"] == 0
    assert c.large_tokens > 0  # but they are paid for


@MODES
@pytest.mark.parametrize("time_large, used", [(0.1, {"large"}), (0, {"small"})])
def test_a_gradual_slowdown_ends_at_the_limit(commit, time_large, used):
    small, _, c = lonely(commit, time_large=time_large)

    async def go():
        await every_second(c, commit, 400)
        while small.wait_s < 7.0:  # by 1% every 10 s: always within patience
            small.wait_s *= 1.01
            await every_second(c, commit, 10)
        return await every_second(c, commit, 200)

    answers = virtual(go())[100:]
    assert {who for who, _ in answers} == used
    assert max(s for _, s in answers) == (2.0 if time_large else round(small.wait_s, 6))


def test_a_timing_call_takes_only_as_much_of_a_stream_as_it_needs():
    class Long(Server):
        sent = 0

        async def stream(self, body):
            for _ in range(100):
                await asyncio.sleep(1)
                self.sent += 1
                yield {"id": "x", "choices": [{"index": 0, "delta": {"content": "x"}}]}

    large = Long("large", 0.0)
    c = cascade(Server("small", 1.0), large, commit=2, time_large=1)

    async def go():
        await warm(c, 2)
        await asyncio.sleep(50)

    virtual(go())
    assert c.counts["large_timed"] == 1 and large.sent == 2
    assert c._large_waits["commit", "default"].samples() == [2.0]


def test_one_timing_call_at_a_time_and_a_failed_one_is_only_logged(caplog):
    _, large, c = lonely(time_large=1)
    large.wait_s, large.error = 30.0, httpx.ReadTimeout("silent")

    async def go():
        return await every_second(c, None, PATIENCE_SAMPLES + 70)

    assert set(virtual(go())) == {("small", 1.0)}
    assert large.calls == 3
    assert not c._large_waits and c.small_healthy
    assert "could not time the large model" in caplog.text


def test_rare_categories_are_not_timed():
    _, large, c = lonely(time_large=1)

    async def go():
        for i in range(200):
            current_category.set(f"user-{i % 20}")
            await ask(c)

    virtual(go())
    assert large.calls == 0


@pytest.mark.parametrize("off", [{"max_slowdown": 0}, {"patience": 0}, {"policy": "small"}])
def test_nothing_is_timed_without_a_limit_to_set(off):
    _, large, c = lonely(time_large=1, **off)

    async def go():
        await warm(c, n=2 * PATIENCE_SAMPLES)

    virtual(go())
    assert large.calls == 0


@MODES
def test_the_limit_tightens_when_the_large_model_gets_faster(commit):
    _, large, c = lonely(commit, time_large=0.5, refresh_large_s=1000)

    async def go():
        await every_second(c, commit, 100)
        known = large.calls
        assert known == PATIENCE_SAMPLES and usual(c, commit) == 2.0
        large.wait_s = 0.5
        # One call every 1000 s / 20, until all of the old times are replaced.
        answers = await every_second(c, commit, 900)
        assert c._slowest_allowed(KIND[commit], "default") == 6.0
        answers += await every_second(c, commit, 200)
        assert c._slowest_allowed(KIND[commit], "default") == 1.5
        return answers, large.calls - known

    answers, calls = virtual(go())
    assert set(answers) == {("small", 1.0)}  # nobody waits for these calls either
    assert 20 <= calls <= 22


@pytest.mark.parametrize("refresh", [{"refresh_large_s": 0}, {"time_large": 0}])
def test_the_limit_stays_without_refreshing(refresh):
    _, large, c = lonely(**{"time_large": 0.5, "refresh_large_s": 1000, **refresh})

    async def go():
        for _ in range(PATIENCE_SAMPLES):
            c._note_large("reply", "default", 2.0)
        large.wait_s = 0.5
        await every_second(c, None, 1500)

    virtual(go())
    assert large.calls == 0 and c._slowest_allowed("reply", "default") == 6.0


def test_refreshing_takes_a_tenth_of_the_share():
    _, large, c = lonely(time_large=0.1, refresh_large_s=20)  # one a second, if it could

    async def go():
        for _ in range(PATIENCE_SAMPLES):
            c._note_large("reply", "default", 2.0)
        await every_second(c, None, 1000)

    virtual(go())
    assert 9 <= large.calls <= 10


def test_large_answers_that_were_needed_anyway_keep_the_times_fresh():
    small, large, c = lonely(time_large=1, refresh_large_s=1000)

    async def go():
        await every_second(c, None, 100)
        timed = c.counts["large_timed"]
        for _ in range(30):
            small.logprob = -9.0  # not confident, so the large model answers
            await ask(c)
            small.logprob = -0.05
            await every_second(c, None, 40)
        return timed

    assert virtual(go()) == c.counts["large_timed"]


def test_a_busy_minute_is_forgotten_but_never_all_of_the_times():
    times = _LargeTimes(max_age_s=100)
    for at in range(50):
        times.observe(9.0, now=at)
    assert times.usual(now=1000) == 9.0  # old, but nothing better is known
    for at in range(PATIENCE_SAMPLES):
        times.observe(1.0, now=1000 + at)
    assert times.usual(now=1020) == 1.0
    assert _LargeTimes(max_age_s=0).usual(now=0) is None


def test_outdated_large_times_correct_themselves():
    """Both models got slower. The limit still goes by the large model's old
    times, but then the large one answers, and shows its new ones."""
    small, large, c = lonely()

    async def go():
        await every_second(c, None, 400)
        small.wait_s, large.wait_s = 7.0, 8.0
        await every_second(c, None, 200)
        return await ask(c)

    assert virtual(go()) == ("small", 7.0)
    assert c.small_healthy


def test_rejects_a_share_that_is_not_one():
    for share in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            cascade(Server("small", 1), Server("large", 1), time_large=share)


def test_rejects_an_age_that_is_not_one():
    for age in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            cascade(Server("small", 1), Server("large", 1), refresh_large_s=age)


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_times_the_large_model_and_reports_it(stream):
    small, large = Server("small", 0.0), Server("large", 0.0)
    c = cascade(small, large, time_large=1, min_patience_s=60)
    with TestClient(create_app(c)) as client:
        for i in range(PATIENCE_SAMPLES):
            body = {"model": "auto", "messages": [{"role": "user", "content": f"q{i}"}]}
            reply = client.post("/v1/chat/completions", json={**body, "stream": stream})
            assert "small" in reply.text
        deadline = time.monotonic() + 10
        while not c._large_waits and time.monotonic() < deadline:
            client.get("/healthz")  # let the gateway's loop run
        assert client.get("/stats").json()["cascade"]["large_timed"] == large.calls == 1
        assert "softmaxx_cascade_large_timed_total 1" in client.get("/metrics").text


def test_refresh_large_flag():
    flags = ["--cascade-small", "mock", "--cascade-min-logprob", "-1"]
    for extra, seconds in (([], 3600.0), (["--cascade-refresh-large", "60"], 60.0)):
        with TestClient(build_app(build_parser().parse_args(flags + extra))) as client:
            assert client.get("/stats").json()["cascade"]["refresh_large_s"] == seconds


def test_time_large_flag():
    flags = ["--cascade-small", "mock", "--cascade-min-logprob", "-1", "--cascade-time-large", "0.5"]
    with TestClient(build_app(build_parser().parse_args(flags))) as client:
        assert client.get("/stats").json()["cascade"]["time_large"] == 0.5

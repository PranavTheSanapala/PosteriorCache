"""The cascade when the small model's server is down or refuses a request."""

import asyncio

import httpx
import pytest
from cascades import cascade_with_bar
from fastapi.testclient import TestClient

from softmaxx.gateway import __main__ as cli
from softmaxx.gateway.__main__ import build_app, build_parser
from softmaxx.gateway.app import create_app
from softmaxx.gateway.cascade import is_refusal
from softmaxx.gateway.errors import UpstreamStreamError

BODY = {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}


def http_error(status: int, message: str = "no") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://small.internal/v1/chat/completions")
    response = httpx.Response(status, json={"error": {"message": message}}, request=request)
    return httpx.HTTPStatusError(message, request=request, response=response)


DOWN = httpx.ConnectError("connection refused")


class Server:
    """Answers ``text`` one letter per chunk, or raises ``error``: at once, or
    in a stream after ``after`` letters."""

    def __init__(self, text: str = "fine", error: Exception | None = None, after: int = 0):
        self.text, self.error, self.after = text, error, after
        self.calls = 0

    async def complete(self, body):
        self.calls += 1
        if self.error is not None:
            raise self.error
        message = {"role": "assistant", "content": self.text}
        return {
            "id": "x",
            "model": self.text,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }

    async def stream(self, body):
        self.calls += 1
        for i, letter in enumerate(self.text):
            if self.error is not None and i == self.after:
                raise self.error
            lps = {"content": [{"token": letter, "logprob": -0.05}]}
            choice = {"index": 0, "delta": {"content": letter}, "logprobs": lps}
            yield {"id": "x", "model": self.text, "choices": [choice]}
        yield {"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

    async def models(self):
        if self.error is not None:
            raise self.error
        return [self.text]


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def cascade(small, large=None, **kwargs):
    kwargs.setdefault("policy", "cascade")
    return cascade_with_bar(small, large or Server("large"), **kwargs)


async def text_of(c, stream: bool, body=BODY) -> str:
    if not stream:
        return (await c.complete(body))["choices"][0]["message"]["content"]
    out = ""
    async for chunk in c.stream({**body, "stream": True}):
        for choice in chunk["choices"]:  # none in a usage chunk
            out += choice["delta"].get("content") or ""
    return out


def ask(c, stream: bool = False, body=BODY) -> str:
    return asyncio.run(text_of(c, stream, body))


@pytest.mark.parametrize(
    "error, refusal",
    [(http_error(s), True) for s in (400, 413, 422)]
    + [(http_error(s), False) for s in (401, 403, 404, 408, 429, 500, 503)]
    + [(DOWN, False), (httpx.ReadTimeout("slow"), False), (ValueError("not JSON"), False)],
)
def test_which_errors_are_about_the_request(error, refusal):
    assert is_refusal(error) is refusal


@pytest.mark.parametrize("commit", [None, 0, 2])  # plain, buffered stream, early commit
@pytest.mark.parametrize("error", [DOWN, http_error(503), http_error(400)])
def test_the_large_model_answers_for_a_failing_small_one(commit, error):
    c = cascade(Server(error=error), stream_commit_tokens=commit or 0)
    assert ask(c, stream=commit is not None) == "large"
    st = c.cascade_stats()
    assert st["small_tried"] == st["escalated"] == 1
    assert st["small_accepted"] == st["small_tokens"] == 0
    assert (st["small_refused"], st["small_failed"]) == ((1, 0) if is_refusal(error) else (0, 1))


def test_an_outage_teaches_the_posterior_nothing():
    c = cascade(Server(error=DOWN), policy="posterior", cost_ratio=0.01)
    ask(c)
    assert c.cascade_stats()["acceptance"] == {"default": 0.5}


@pytest.mark.parametrize("commit", [None, 0, 2])
def test_a_refusal_counts_only_if_the_large_model_takes_the_request(commit):
    stream = commit is not None
    c = cascade(Server(error=http_error(400)), stream_commit_tokens=commit or 0)
    ask(c, stream)
    assert c.cascade_stats()["acceptance"] == {"default": pytest.approx(1 / 3, abs=1e-3)}

    bad_request = cascade(
        Server(error=http_error(400, "small says no")),
        Server(error=http_error(400, "large says no")),
        stream_commit_tokens=commit or 0,
    )
    with pytest.raises(httpx.HTTPStatusError, match="large says no"):
        ask(bad_request, stream)
    assert bad_request.cascade_stats()["acceptance"] == {}


def test_refusals_do_not_pause_the_small_model():
    c = cascade(Server(error=http_error(400)), fail_threshold=1)
    for _ in range(5):
        ask(c)
    assert c.small.calls == 5 and c.small_healthy


@pytest.mark.parametrize("commit", [None, 0, 2])
def test_a_failing_small_model_is_paused_then_tested(commit):
    clock, small = Clock(), Server("small", error=DOWN)
    c = cascade(small, fail_threshold=2, pause_s=10, clock=clock, stream_commit_tokens=commit or 0)
    stream = commit is not None
    for _ in range(6):
        assert ask(c, stream) == "large"
    assert small.calls == 2 and not c.small_healthy
    assert c.counts["small_paused"] == c.counts["direct_large"] == 4

    clock.now = 10.0
    ask(c, stream)  # the test call fails: paused again at once
    ask(c, stream)
    assert small.calls == 3

    clock.now, small.error = 20.0, None
    assert [ask(c, stream) for _ in range(3)] == ["small"] * 3
    assert c.small_healthy


def test_failures_must_be_in_a_row_to_pause():
    small = Server("small")
    c = cascade(small, fail_threshold=2)
    for error in (DOWN, None, DOWN, None, DOWN):
        small.error = error
        ask(c)
    assert small.calls == 5 and c.small_healthy


def test_only_one_request_at_a_time_tests_a_paused_server():
    clock, release = Clock(), asyncio.Event()

    class Slow(Server):
        async def complete(self, body):
            if self.error is None:
                await release.wait()
            return await super().complete(body)

    small = Slow("small", error=DOWN)
    c = cascade(small, fail_threshold=1, pause_s=10, clock=clock)

    async def go():
        await text_of(c, False)
        clock.now, small.error = 10.0, None
        probe = asyncio.create_task(text_of(c, False))
        await asyncio.sleep(0)  # the probe is now waiting for the small server
        others = [await text_of(c, False) for _ in range(3)]
        release.set()
        return others, await probe, await text_of(c, False)

    assert asyncio.run(go()) == (["large"] * 3, "small", "small")


@pytest.mark.parametrize("error", [DOWN, UpstreamStreamError({"message": "gone", "code": 500})])
def test_a_stream_that_breaks_before_the_commit_escalates(error):
    c = cascade(Server("small", error=error, after=2), stream_commit_tokens=4)
    assert ask(c, stream=True) == "large"
    st = c.cascade_stats()
    assert st["small_tokens"] > 0  # what it generated before breaking is billed
    assert st["small_failed"] == st["escalated"] == 1


@pytest.mark.parametrize("error", [DOWN, UpstreamStreamError({"message": "gone", "code": 400})])
def test_a_stream_that_breaks_after_the_commit_is_not_restarted(error):
    c = cascade(Server("small", error=error, after=3), stream_commit_tokens=2)
    with pytest.raises(type(error)):
        ask(c, stream=True)
    assert c.large.calls == 0
    assert c.counts["small_accepted"] == c.counts["escalated"] == 0


def test_a_request_that_names_the_small_model_gets_its_error():
    c = cascade(Server(error=DOWN), small_model="s", large_model="l")
    with pytest.raises(httpx.ConnectError):
        ask(c, body={**BODY, "model": "s"})
    assert c.large.calls == 0


@pytest.mark.parametrize("commit", [None, 0, 2])
def test_the_small_only_policy_has_no_fallback(commit):
    c = cascade(Server(error=DOWN), policy="small", fail_threshold=1, stream_commit_tokens=commit or 0)
    for _ in range(2):
        with pytest.raises(httpx.ConnectError):
            ask(c, stream=commit is not None)
    assert c.small.calls == 2 and c.large.calls == 0


def test_rejects_bad_health_settings():
    for kwargs in ({"fail_threshold": 0}, {"pause_s": -1}):
        with pytest.raises(ValueError):
            cascade(Server(), **kwargs)


def test_model_list_survives_a_tier_that_is_down():
    assert asyncio.run(cascade(Server(error=DOWN)).models()) == ["auto", "large"]
    c = cascade(Server("small"), Server(error=DOWN))
    assert asyncio.run(c.models()) == ["auto", "small"]


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_answers_through_an_outage_and_reports_it(stream):
    c = cascade(Server(error=DOWN), fail_threshold=1)
    client = TestClient(create_app(c))
    for i in range(3):
        body = {**BODY, "messages": [{"role": "user", "content": f"q{i}"}], "stream": stream}
        reply = client.post("/v1/chat/completions", json=body)
        assert reply.status_code == 200 and "small.internal" not in reply.text
    st = client.get("/stats").json()["cascade"]
    assert (st["small_failed"], st["small_paused"], st["small_healthy"]) == (1, 2, False)
    text = client.get("/metrics").text
    assert 'softmaxx_cascade_small_errors_total{kind="failed"} 1' in text
    assert 'softmaxx_cascade_small_errors_total{kind="refused"} 0' in text
    assert "softmaxx_cascade_small_paused_total 2" in text
    assert "softmaxx_cascade_small_healthy 0" in text


def test_cli_with_a_small_upstream_nobody_listens_on():
    args = build_parser().parse_args([
        "--mock-time-scale", "0", "--cascade-small", "http://127.0.0.1:9/v1", "--cascade-min-logprob", "-1",
        "--cascade-policy", "cascade", "--fail-threshold", "2", "--eject-seconds", "60",
        "--cascade-small-timeout", "5",
    ])
    client = TestClient(build_app(args))
    for i in range(4):
        body = {**BODY, "messages": [{"role": "user", "content": f"q{i}"}]}
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    st = client.get("/stats").json()["cascade"]
    assert (st["small_tried"], st["small_failed"], st["small_paused"]) == (2, 2, 2)


@pytest.mark.parametrize(("flags", "seconds"), [
    ([], 120),  # a client that waits 600 s would be gone before the large model could answer
    (["--upstream-timeout", "30"], 30),
    (["--cascade-small-timeout", "300"], 300),
])
def test_a_hung_small_model_leaves_time_for_the_large_one(monkeypatch, flags, seconds):
    waits = []

    class Backend(cli.OpenAICompatibleBackend):
        def __init__(self, url, key=None, timeout=600.0):
            super().__init__(url, key, timeout)
            waits.append(timeout)

    monkeypatch.setattr(cli, "OpenAICompatibleBackend", Backend)
    build_app(build_parser().parse_args([
        "--upstream", "mock", "--cascade-small", "http://127.0.0.1:9/v1", *flags,
    ]))
    assert waits == [seconds]

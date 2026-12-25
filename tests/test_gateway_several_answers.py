"""Chat requests for several answers at once (``n`` > 1)."""

import json

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, answer_count
from posteriorcache.gateway.cascade import CascadeBackend
from posteriorcache.gateway.streaming import StreamAccumulator, response_to_chunks

ASK = {"model": "m", "messages": [{"role": "user", "content": "Name a colour"}], "max_tokens": 8}


def chunk(index, content=None, finish=None, logprob=None):
    choice = {"index": index, "delta": {"content": content} if content else {}, "finish_reason": finish}
    if logprob is not None:
        choice["logprobs"] = {"content": [{"token": "t", "logprob": logprob}]}
    return {"id": "x", "created": 0, "model": "m", "choices": [choice]}


def folded(chunks):
    acc = StreamAccumulator()
    for c in chunks:
        acc.add(c)
    return acc


def texts(response):
    return [c["message"]["content"] for c in response["choices"]]


def streamed(client, body):
    reply = client.post("/v1/chat/completions", json={**body, "stream": True})
    assert reply.status_code == 200
    lines = [line[6:] for line in reply.text.splitlines() if line.startswith("data: ")]
    return folded(json.loads(line) for line in lines if line != "[DONE]").response()


def test_answer_count_reads_only_real_counts():
    assert [answer_count({"n": n}) for n in (3, 1, 0, -2, None, "2", True, 2.0)] == [3, 1, 1, 1, 1, 1, 1, 1]
    assert answer_count({}) == 1
    assert answer_count({"n": 10**9}) == 128  # never loops on a client's number


def test_interleaved_answers_are_kept_apart():
    acc = folded([
        chunk(1, "dark ", logprob=-0.2), chunk(0, "red"), chunk(1, "blue", logprob=-0.3),
        chunk(0, finish="stop"),
    ])
    assert not acc.complete  # answer 1 is still being written
    assert acc.logprob_count == 2 and len(acc.generated_text()) == len("reddark blue")
    acc.add(chunk(1, finish="length"))
    assert acc.complete
    out = acc.response()
    assert texts(out) == ["red", "dark blue"]
    assert [c["index"] for c in out["choices"]] == [0, 1]
    assert [c["finish_reason"] for c in out["choices"]] == ["stop", "length"]
    assert "logprobs" not in out["choices"][0]
    assert len(out["choices"][1]["logprobs"]["content"]) == 2


def test_tool_calls_of_two_answers_do_not_run_into_each_other():
    def call(index, call_id, arguments):
        piece = {"index": 0, "id": call_id, "function": {"name": "f", "arguments": arguments}}
        return {"choices": [{"index": index, "delta": {"tool_calls": [piece]}, "finish_reason": None}]}

    out = folded([call(0, "a", '{"x":1}'), call(1, "b", '{"x":2}')]).response()
    calls = [c["message"]["tool_calls"] for c in out["choices"]]
    assert [len(c) for c in calls] == [1, 1]
    assert [c[0]["function"]["arguments"] for c in calls] == ['{"x":1}', '{"x":2}']


def test_replay_sends_every_answer():
    response = {
        "id": "x", "object": "chat.completion", "created": 1, "model": "m", "service": "s",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "red"}, "finish_reason": "stop"},
            {"index": 1, "message": {"role": "assistant", "content": "dark blue"}, "finish_reason": "length"},
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
    }
    chunks = list(response_to_chunks(response))
    assert sum(1 for c in chunks if c.get("usage")) == 1
    assert folded(chunks).response() == response


def test_mock_backend_sends_different_answers_and_counts_their_tokens():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    out = client.post("/v1/chat/completions", json={**ASK, "n": 3}).json()
    assert len(set(texts(out))) == 3
    assert out["usage"]["completion_tokens"] == 24


def test_gateway_streams_every_answer():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    plain = client.post("/v1/chat/completions", json={**ASK, "n": 3}).json()
    out = streamed(client, {**ASK, "n": 3, "stream_options": {"include_usage": True}})
    assert texts(out) == texts(plain) and out["usage"]["completion_tokens"] == 24


# -- the model cascade ------------------------------------------------------


class Interleaved:
    """Streams (or sends) the given answers, one character of each in turn.
    An answer is (text, logprob of each token, finish reason)."""

    def __init__(self, *answers):
        self.answers, self.calls, self.sent = answers, 0, 0

    async def complete(self, body):
        self.calls += 1
        return {
            "id": "x", "created": 0, "model": "m",
            "choices": [
                {
                    "index": i, "finish_reason": finish,
                    "message": {"role": "assistant", "content": text},
                    "logprobs": {"content": [{"token": "t", "logprob": lp}] * len(text)},
                }
                for i, (text, lp, finish) in enumerate(self.answers)
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }

    async def stream(self, body):
        self.calls += 1
        for at in range(max(len(text) for text, _, _ in self.answers) + 1):
            for i, (text, lp, finish) in enumerate(self.answers):
                if at < len(text):
                    self.sent += 1
                    yield chunk(i, text[at], logprob=lp)
                elif at == len(text):
                    yield chunk(i, finish=finish)


LARGE = [("large one", -0.01, "stop"), ("large two", -0.01, "stop")]
SURE = ("small one", -0.05, "stop")
MODES = [(False, 0), (True, 0), (True, 3)]  # streamed, commit tokens


def ask_cascade(answers, stream, commit, **fields):
    small, large = Interleaved(*answers), Interleaved(*LARGE)
    backend = CascadeBackend(small, large, policy="cascade", stream_commit_tokens=commit, time_large=0)
    client = TestClient(create_app(backend))
    body = {**ASK, "model": "auto", "n": 2, **fields}
    if stream:
        out = streamed(client, body)
    else:
        out = client.post("/v1/chat/completions", json=body).json()
    return texts(out), small, large, backend


@pytest.mark.parametrize(("stream", "commit"), MODES)
def test_cascade_serves_all_answers_of_the_small_model(stream, commit):
    got, _, large, _ = ask_cascade([SURE, ("small two!", -0.05, "stop")], stream, commit)
    assert got == ["small one", "small two!"] and large.calls == 0


@pytest.mark.parametrize(("stream", "commit"), MODES)
@pytest.mark.parametrize(
    "second",
    [("small two", -3.0, "stop"), ("", -0.05, "stop"), None],
    ids=["unsure", "empty", "missing"],
)
def test_cascade_judges_every_answer(second, stream, commit):
    answers = [SURE] if second is None else [SURE, second]
    got, small, large, backend = ask_cascade(answers, stream, commit)
    assert got == ["large one", "large two"]
    assert small.calls == large.calls == 1 and backend.counts["small_accepted"] == 0


@pytest.mark.parametrize(("stream", "commit"), [(False, 0), (True, 0)])
def test_cascade_rejects_a_cut_off_second_answer(stream, commit):
    got, *_ = ask_cascade([SURE, ("small two", -0.05, "length")], stream, commit)
    assert got == ["large one", "large two"]


def test_cascade_stops_the_small_stream_at_the_first_unsure_answer():
    _, small, _, backend = ask_cascade([("s" * 50, -0.05, "stop"), ("t" * 50, -3.0, "stop")], True, 3)
    assert small.sent == 6 and backend.counts["stream_aborted"] == 1


@pytest.mark.parametrize(("stream", "commit"), MODES)
def test_cascade_checks_the_json_of_each_answer(stream, commit):
    as_json = {"response_format": {"type": "json_object"}}
    good, bad = ('{"a": 1}', -0.05, "stop"), ('{"a": ', -0.05, "stop")
    got, _, large, backend = ask_cascade([good, good], stream, commit, **as_json)
    assert got == ['{"a": 1}'] * 2 and large.calls == 0
    got, _, large, backend = ask_cascade([good, bad], stream, commit, **as_json)
    assert got == ["large one", "large two"] and backend.counts["format_rejected"] == 1

import asyncio

import pytest
from settling import settle

from posteriorcache.gateway.streaming import (
    DONE,
    StreamAccumulator,
    StreamFanout,
    StreamOrphaned,
    parse_sse_line,
    response_to_chunks,
    split_text,
    sse,
)

RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 7,
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "a  b c"}, "finish_reason": "length"}
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
}


def test_split_text_round_trips():
    for text in ["", "one", "a  b c", " lead", "trail ", "x\ny z"]:
        assert "".join(split_text(text)) == text


def test_sse_encoding_round_trips():
    chunk = {"choices": [{"delta": {"content": "hi"}}]}
    line = sse(chunk).decode().strip()
    assert parse_sse_line(line) == chunk
    assert parse_sse_line(DONE.decode().strip()) is None
    assert parse_sse_line(": comment") is None
    assert parse_sse_line("") is None


def test_response_replays_as_chunks_and_rebuilds():
    chunks = list(response_to_chunks(RESPONSE))
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == RESPONSE["usage"]
    acc = StreamAccumulator()
    for c in chunks:
        acc.add(c)
    assert acc.response() == RESPONSE


def test_logprobs_spread_over_chunks_and_rebuild():
    tokens = [{"token": f"t{i}", "logprob": -0.1 * i} for i in range(7)]
    resp = {**RESPONSE, "choices": [{**RESPONSE["choices"][0], "logprobs": {"content": tokens}}]}
    chunks = list(response_to_chunks(resp))
    per_chunk = [
        len(((c.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [])
        for c in chunks
    ]
    assert sum(per_chunk) == 7 and per_chunk[0] == 0
    acc = StreamAccumulator()
    for c in chunks:
        acc.add(c)
    assert acc.response()["choices"][0]["logprobs"]["content"] == tokens
    # No logprobs in, none out.
    acc = StreamAccumulator()
    for c in response_to_chunks(RESPONSE):
        acc.add(c)
    assert "logprobs" not in acc.response()["choices"][0]


def test_accumulator_is_incomplete_without_finish_reason():
    acc = StreamAccumulator()
    acc.add({"id": "x", "choices": [{"index": 0, "delta": {"content": "par"}}]})
    assert not acc.complete
    assert acc.response()["choices"][0]["message"]["content"] == "par"
    assert "usage" not in acc.response()


async def _gated(chunks, gate):
    for i, chunk in enumerate(chunks):
        if i == 2:
            await gate.wait()
        yield chunk


async def _collect(it):
    return [c async for c in it]


def test_fanout_late_subscriber_gets_whole_stream():
    chunks = list(response_to_chunks(RESPONSE))

    async def scenario():
        gate = asyncio.Event()
        done = []
        fan = StreamFanout(_gated(chunks, gate), on_done=done.append)
        early = asyncio.create_task(_collect(fan.subscribe()))
        await settle()  # pump is parked mid-stream
        late = asyncio.create_task(_collect(fan.subscribe()))
        await settle()
        gate.set()
        return await early, await late, await fan.result(), fan, done

    early, late, result, fan, done = asyncio.run(scenario())
    assert early == chunks and late == chunks
    assert result == RESPONSE and done == [fan] and fan.subscribers == 2


def test_fanout_survives_subscriber_leaving_and_propagates_errors():
    chunks = list(response_to_chunks(RESPONSE))

    async def failing():
        yield chunks[0]
        raise ConnectionError("upstream reset")

    async def scenario():
        fan = StreamFanout(_gated(chunks, asyncio.Event()))
        quitter = fan.subscribe()
        assert await quitter.__anext__() == chunks[0]
        await quitter.aclose()  # client went away; pump carries on
        assert not fan.task.done()

        broken = StreamFanout(failing())
        got = []
        with pytest.raises(ConnectionError):
            async for c in broken.subscribe():
                got.append(c)
        with pytest.raises(ConnectionError):
            await broken.result()
        fan.task.cancel()
        return got

    assert asyncio.run(scenario()) == chunks[:1]


def test_fanout_result_rejects_truncated_stream():
    chunks = [c for c in response_to_chunks(RESPONSE) if not c["choices"] or not c["choices"][0]["finish_reason"]]

    async def source():
        for c in chunks:
            yield c

    async def scenario():
        fan = StreamFanout(source())
        with pytest.raises(RuntimeError):
            await fan.result()
        return await _collect(fan.subscribe())

    assert asyncio.run(scenario()) == chunks


def test_fanout_done_callback_runs_after_upstream_even_without_subscribers():
    async def scenario():
        gate = asyncio.Event()

        async def source():
            await gate.wait()
            for chunk in response_to_chunks(RESPONSE):
                yield chunk

        seen = []
        fanout = StreamFanout(source())
        fanout.add_done_callback(lambda f: seen.append(f.accumulator.usage))
        await asyncio.sleep(0)
        assert seen == []  # nobody subscribed and the upstream is still running
        gate.set()
        await fanout.task
        late = []
        fanout.add_done_callback(lambda f: late.append(f.done))  # already done: runs at once
        return seen, late

    seen, late = asyncio.run(scenario())
    assert seen == [RESPONSE["usage"]] and late == [True]


def test_fanout_cancels_upstream_when_last_listener_leaves_if_asked():
    chunks = list(response_to_chunks(RESPONSE))

    async def scenario():
        closed, asked, done = [], [], []

        async def source():
            try:
                async for c in _gated(chunks, asyncio.Event()):
                    yield c
            finally:
                closed.append(True)

        fan = StreamFanout(source(), on_done=done.append,
                           on_orphan=lambda f: asked.append(f.listeners) or True)
        a, b = fan.subscribe(), fan.subscribe()
        assert await a.__anext__() == chunks[0] and await b.__anext__() == chunks[0]
        await a.aclose()
        assert asked == [] and not fan.task.done()  # b is still listening
        waiter = asyncio.create_task(fan.result())
        await asyncio.sleep(0)
        await b.aclose()
        assert asked == []  # the result() waiter keeps it alive
        waiter.cancel()
        await settle()
        return fan, closed, asked, done

    fan, closed, asked, done = asyncio.run(scenario())
    assert asked == [0] and fan.orphaned and closed == [True] and done == [fan]
    assert isinstance(fan.error, StreamOrphaned) and fan.chunks == chunks[:2]


def test_fanout_runs_on_when_orphan_policy_declines():
    chunks = list(response_to_chunks(RESPONSE))

    async def scenario():
        gate = asyncio.Event()
        fan = StreamFanout(_gated(chunks, gate), on_orphan=lambda f: False)
        sub = fan.subscribe()
        await sub.__anext__()
        await sub.aclose()
        gate.set()
        await fan.task
        return fan

    fan = asyncio.run(scenario())
    assert not fan.orphaned and fan.error is None and fan.accumulator.complete


TOOL_CALLS = [
    {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"SF"}'}},
    {"id": "c2", "type": "function", "function": {"name": "time", "arguments": "{}"}},
]


def tool_response(content=None):
    message = {"role": "assistant", "content": content, "tool_calls": TOOL_CALLS}
    return {**RESPONSE, "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}


@pytest.mark.parametrize("content", [None, "let me check"])
def test_tool_calls_replay_and_rebuild(content):
    acc = StreamAccumulator()
    for chunk in response_to_chunks(tool_response(content)):
        acc.add(chunk)
    assert acc.response() == tool_response(content)


def test_fragmented_tool_call_arguments_are_joined():
    acc = StreamAccumulator()
    for piece in [
        {"index": 0, "id": "c1", "type": "function", "function": {"name": "weather", "arguments": ""}},
        {"index": 0, "function": {"arguments": '{"city"'}},
        {"index": 1, "id": "c2", "function": {"name": "time", "arguments": "{}"}},
        {"index": 0, "function": {"arguments": ':"SF"}'}},
    ]:
        acc.add({"choices": [{"index": 0, "delta": {"tool_calls": [piece]}, "finish_reason": None}]})
    assert acc.answers[0].message()["tool_calls"] == TOOL_CALLS


def _rebuild(chunks):
    acc = StreamAccumulator()
    for chunk in chunks:
        acc.add(chunk)
    return acc


def _delta(delta, finish=None, **choice):
    return {"id": "c", "created": 1, "model": "m", "system_fingerprint": "fp",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish, **choice}]}


REASONED = {
    "id": "c", "object": "chat.completion", "created": 1, "model": "m", "system_fingerprint": "fp",
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": "It is 4.", "reasoning_content": "2 and 2 make 4"},
        "finish_reason": "stop",
        "stop_reason": 128009,
    }],
}


def test_reasoning_and_server_fields_survive_a_stream():
    acc = _rebuild([
        _delta({"role": "assistant", "content": "", "reasoning_content": None}, stop_reason=None),
        {**_delta({"reasoning_content": "2 and 2 "}), "obfuscation": "x7f"},
        _delta({"reasoning_content": "make 4"}),
        _delta({"content": "It is "}),
        _delta({"content": "4."}, "stop", stop_reason=128009),
    ])
    assert acc.response() == REASONED


def test_replay_keeps_reasoning_ahead_of_the_answer():
    chunks = list(response_to_chunks(REASONED))
    assert _rebuild(chunks).response() == REASONED
    order = [k for c in chunks for k, v in c["choices"][0]["delta"].items() if k != "role" and v]
    assert order == sorted(order, reverse=True) and len(set(order)) == 2
    assert all(c["system_fingerprint"] == "fp" for c in chunks)


def test_structured_server_fields_round_trip():
    note = {"type": "url_citation", "url_citation": {"url": "https://a.example", "title": "A"}}
    response = {
        **RESPONSE,
        "citations": ["https://a.example"],
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "see A", "annotations": [note]},
        }],
    }
    chunks = list(response_to_chunks(response))
    assert _rebuild(chunks).response() == response
    assert sum("citations" in c for c in chunks) == 1  # not repeated on every chunk


def test_extra_fields_of_tool_calls_are_kept():
    """Gemini refuses the next turn if a call lost its thought signature."""
    signed = {**TOOL_CALLS[0], "extra_content": {"google": {"thought_signature": "s1g"}}}
    acc = _rebuild([
        _delta({"tool_calls": [{"index": 0, **signed}]}),
        _delta({}, "tool_calls"),
    ])
    assert acc.answers[0].message()["tool_calls"] == [signed]
    assert _rebuild(response_to_chunks(acc.response())).answers[0].message()["tool_calls"] == [signed]


def test_legacy_function_call_fragments_are_joined():
    acc = _rebuild([
        _delta({"function_call": {"name": "weather", "arguments": ""}}),
        _delta({"function_call": {"arguments": '{"city"'}}),
        _delta({"function_call": {"arguments": ':"SF"}'}}, "function_call"),
    ])
    assert acc.answers[0].message()["function_call"] == {"name": "weather", "arguments": '{"city":"SF"}'}


def test_logprobs_of_a_reply_without_text_are_replayed():
    response = tool_response()
    response["choices"][0]["logprobs"] = {"content": [{"token": "{", "logprob": -0.1}]}
    assert _rebuild(response_to_chunks(response)).response() == response


@pytest.mark.parametrize("first", [True, False])
def test_cached_reasoning_reaches_streaming_and_plain_clients(first):
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    class Reasoner(MockBackend):
        async def complete(self, body):
            self.calls += 1
            return REASONED

        async def stream(self, body):
            self.calls += 1
            for text in ("2 and 2 ", "make 4"):
                yield _delta({"reasoning_content": text})
            yield _delta({"content": "It is 4."}, "stop", stop_reason=128009)

    backend = Reasoner(time_scale=0)
    client = TestClient(create_app(backend))
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "2+2?"}]}
    client.post("/v1/chat/completions", json={**body, "stream": first})
    reply = client.post("/v1/chat/completions", json={**body, "stream": not first})
    assert reply.headers["x-posteriorcache"] == "hit" and backend.calls == 1
    if first:
        message = reply.json()["choices"][0]["message"]
    else:
        message = _rebuild(filter(None, map(parse_sse_line, reply.text.splitlines()))).answers[0].message()
    assert message == REASONED["choices"][0]["message"]


def test_streamed_tool_call_is_cached_with_its_calls():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    class ToolBackend(MockBackend):
        async def stream(self, body):
            self.calls += 1
            for chunk in response_to_chunks(tool_response()):
                yield chunk

    backend = ToolBackend(time_scale=0)
    client = TestClient(create_app(backend))
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "weather?"}]}
    client.post("/v1/chat/completions", json={**body, "stream": True})
    plain = client.post("/v1/chat/completions", json=body)
    assert plain.headers["x-posteriorcache"] == "hit"
    assert plain.json()["choices"][0]["message"]["tool_calls"] == TOOL_CALLS
    replay = client.post("/v1/chat/completions", json={**body, "stream": True})
    acc = StreamAccumulator()
    for line in replay.text.splitlines():
        if (chunk := parse_sse_line(line)) is not None:
            acc.add(chunk)
    assert acc.answers[0].message()["tool_calls"] == TOOL_CALLS and acc.answers[0].finish_reason == "tool_calls"
    assert backend.calls == 1

import asyncio

import pytest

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
        await asyncio.sleep(0.01)  # pump is parked mid-stream
        late = asyncio.create_task(_collect(fan.subscribe()))
        await asyncio.sleep(0.01)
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
        await asyncio.sleep(0.01)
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
    assert acc.message()["tool_calls"] == TOOL_CALLS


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
    assert acc.message()["tool_calls"] == TOOL_CALLS and acc.finish_reason == "tool_calls"
    assert backend.calls == 1

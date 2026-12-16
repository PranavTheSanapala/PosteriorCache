from posteriorcache.gateway.streaming import (
    DONE,
    StreamAccumulator,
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


def test_accumulator_is_incomplete_without_finish_reason():
    acc = StreamAccumulator()
    acc.add({"id": "x", "choices": [{"index": 0, "delta": {"content": "par"}}]})
    assert not acc.complete
    assert acc.response()["choices"][0]["message"]["content"] == "par"
    assert "usage" not in acc.response()

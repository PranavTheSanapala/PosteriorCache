import json

import pytest

from posteriorcache.gateway.anthropic import (
    BadMessagesRequest,
    MessageStream,
    chat_error_to_message,
    chat_to_message,
    messages_to_chat,
)
from posteriorcache.gateway.streaming import response_to_chunks


def events(raw: list[bytes]) -> list[tuple[str, dict]]:
    out = []
    for item in raw:
        name_line, data_line = item.decode().strip().split("\n")
        out.append((name_line[len("event: "):], json.loads(data_line[len("data: "):])))
    return out


def test_simple_request_translates():
    chat = messages_to_chat({
        "model": "m", "max_tokens": 64, "system": [{"type": "text", "text": "be brief"}],
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0, "stop_sequences": ["\n\n"], "top_k": 5,
        "metadata": {"user_id": "u1"},
    })
    assert chat == {
        "model": "m", "max_tokens": 64, "temperature": 0, "stop": ["\n\n"], "user": "u1",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
    }


def test_tool_round_trip_translates():
    chat = messages_to_chat({
        "model": "m", "max_tokens": 8,
        "tools": [{"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "checking"},
                {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "SF"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu1", "content": [{"type": "text", "text": "sunny"}]},
                {"type": "text", "text": "thanks"},
            ]},
        ],
    })
    msgs = chat["messages"]
    assert msgs[1]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city":"SF"}'}
    assert msgs[2] == {"role": "tool", "tool_call_id": "tu1", "content": "sunny"}
    assert msgs[3] == {"role": "user", "content": "thanks"}
    assert chat["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert chat["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_images_become_image_url_parts():
    chat = messages_to_chat({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAA"}},
        {"type": "text", "text": "what is this"},
    ]}]})
    parts = chat["messages"][0]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}


@pytest.mark.parametrize("body", [
    {"model": "m", "messages": [{"role": "user", "content": "x"}]},
    {"model": "m", "max_tokens": 1, "messages": []},
    {"model": "m", "max_tokens": 1, "messages": [{"role": "system", "content": "x"}]},
    {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": [{"type": "audio"}]}]},
])
def test_bad_requests_rejected(body):
    with pytest.raises(BadMessagesRequest):
        messages_to_chat(body)


RESPONSE = {
    "id": "chatcmpl-9", "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello there"},
                 "finish_reason": "length"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
              "prompt_tokens_details": {"cached_tokens": 4}},
}


def test_response_translates():
    msg = chat_to_message(RESPONSE)
    assert msg["id"] == "msg_9"
    assert msg["content"] == [{"type": "text", "text": "hello there"}]
    assert msg["stop_reason"] == "max_tokens"
    assert msg["usage"] == {"input_tokens": 6, "output_tokens": 2,
                            "cache_read_input_tokens": 4, "cache_creation_input_tokens": 0}


def test_tool_call_response_translates():
    resp = {"id": "x", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
        "finish_reason": "tool_calls"}]}
    msg = chat_to_message(resp, model="m")
    assert msg["content"] == [{"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}}]
    assert msg["stop_reason"] == "tool_use" and msg["model"] == "m"


def test_stream_events_follow_messages_protocol():
    stream = MessageStream()
    raw = []
    for chunk in response_to_chunks(RESPONSE):
        raw += stream.feed(chunk)
    raw += stream.finish()
    assert stream.finish() == []
    names = [name for name, _ in events(raw)]
    assert names[:3] == ["message_start", "ping", "content_block_start"]
    assert names[-3:] == ["content_block_stop", "message_delta", "message_stop"]
    parsed = events(raw)
    text = "".join(d["delta"]["text"] for n, d in parsed if n == "content_block_delta")
    assert text == "hello there"
    delta = dict(parsed)["message_delta"]
    assert delta["delta"]["stop_reason"] == "max_tokens"
    assert delta["usage"]["output_tokens"] == 2


def test_stream_tool_calls_open_tool_use_blocks():
    stream = MessageStream(model="m")
    raw = stream.feed({"id": "chatcmpl-2", "choices": [{"delta": {"content": "let me check"}}]})
    raw += stream.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": "f", "arguments": '{"a"'}}]}}]})
    raw += stream.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": ": 1}"}}]}, "finish_reason": "tool_calls"}]})
    raw += stream.finish()
    parsed = events(raw)
    starts = [d["content_block"] for n, d in parsed if n == "content_block_start"]
    assert [b["type"] for b in starts] == ["text", "tool_use"]
    partial = "".join(d["delta"]["partial_json"] for n, d in parsed
                      if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta")
    assert json.loads(partial) == {"a": 1}
    assert [n for n, _ in parsed].count("content_block_stop") == 2
    assert dict(parsed)["message_delta"]["delta"]["stop_reason"] == "tool_use"


def test_errors_reshaped():
    body = chat_error_to_message(429, {"error": {"type": "overloaded", "message": "busy"}})
    assert body == {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    assert chat_error_to_message(401, {"error": {"message": "no"}})["error"]["type"] == "authentication_error"
    assert chat_error_to_message(502, {"error": {"message": "x"}})["error"]["type"] == "api_error"

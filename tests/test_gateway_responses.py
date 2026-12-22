import json

import pytest

from posteriorcache.gateway.responses import (
    BadResponsesRequest,
    ResponseStore,
    ResponseStream,
    chat_to_response,
    items_to_messages,
    responses_to_chat,
)
from posteriorcache.gateway.streaming import response_to_chunks

CALL = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"SF"}'}}


def chat_reply(content="hello there", finish="stop", **message):
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, **message}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                  "prompt_tokens_details": {"cached_tokens": 10}},
    }


def run_stream(chat):
    stream = ResponseStream({"model": "m", "input": "hi"}, "resp_1", 1.0)
    raw = [e for chunk in response_to_chunks(chat) for e in stream.feed(chunk)] + stream.finish()
    events = []
    for item in raw:
        name, data = item.decode().strip().split("\n")
        payload = json.loads(data[len("data: "):])
        assert name == f"event: {payload['type']}"
        events.append(payload)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    return stream, events


def test_simple_request_translates():
    chat, conversation = responses_to_chat({
        "model": "m", "instructions": "be brief", "input": "hi", "temperature": 0,
        "max_output_tokens": 64, "store": False, "metadata": {"a": "b"},
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "out", "schema": {"type": "object"}, "strict": True}},
    })
    assert chat == {
        "model": "m", "temperature": 0, "max_completion_tokens": 64, "reasoning_effort": "low",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "out", "schema": {"type": "object"}, "strict": True}},
    }
    assert conversation == [{"role": "user", "content": "hi"}]  # instructions are not inherited


def test_tool_round_trip_translates():
    chat, _ = responses_to_chat({
        "model": "m",
        "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}, "strict": True}],
        "tool_choice": {"type": "function", "name": "weather"},
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "rules"}]},
            {"role": "user", "content": "weather?"},
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
        ],
    })
    system, user, assistant, tool = chat["messages"]
    assert system == {"role": "system", "content": "rules"} and user["content"] == "weather?"
    assert assistant["content"] is None and [c["id"] for c in assistant["tool_calls"]] == ["c1", "c2"]
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    assert chat["tools"][0]["function"] == {"name": "weather", "parameters": {"type": "object"}, "strict": True}
    assert chat["tool_choice"] == {"type": "function", "function": {"name": "weather"}}


def test_images_become_image_url_parts():
    messages = items_to_messages([{"role": "user", "content": [
        {"type": "input_text", "text": "what is this"},
        {"type": "input_image", "image_url": "https://x/y.png", "detail": "low"},
    ]}])
    assert messages[0]["content"][1] == {
        "type": "image_url", "image_url": {"url": "https://x/y.png", "detail": "low"}}


@pytest.mark.parametrize("extra, param", [
    ({"model": None}, "model"),
    ({"input": []}, "input"),
    ({"input": [{"type": "item_reference", "id": "x"}]}, "input"),
    ({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}, "input"),
    ({"tools": [{"type": "web_search"}]}, "tools"),
    ({"background": True}, "background"),
    ({"conversation": "conv_1"}, "conversation"),
])
def test_unsupported_requests_are_refused_by_name(extra, param):
    with pytest.raises(BadResponsesRequest) as err:
        responses_to_chat({"model": "m", "input": "hi", **extra})
    assert err.value.param == param


def test_response_translates():
    out = chat_to_response(chat_reply(tool_calls=[CALL]), {"model": "m"}, "resp_1", 5.0)
    assert out["id"] == "resp_1" and out["status"] == "completed" and out["created_at"] == 5
    message, call = out["output"]
    assert message["content"][0]["text"] == "hello there"
    assert (call["call_id"], call["name"], call["arguments"]) == ("c1", "weather", '{"city":"SF"}')
    assert out["usage"]["input_tokens"] == 10 and out["usage"]["total_tokens"] == 12
    assert out["usage"]["input_tokens_details"]["cached_tokens"] == 10
    cut = chat_to_response(chat_reply(finish="length"), {"model": "m"}, "resp_2", 5.0)
    assert cut["status"] == "incomplete"
    assert cut["incomplete_details"] == {"reason": "max_output_tokens"}


def test_stream_events_follow_the_protocol_and_match_the_plain_answer():
    chat = chat_reply(tool_calls=[CALL], finish="tool_calls")
    stream, events = run_stream(chat)
    kinds = list(dict.fromkeys(e["type"] for e in events))
    assert kinds == [
        "response.created", "response.in_progress", "response.output_item.added",
        "response.content_part.added", "response.output_text.delta", "response.output_text.done",
        "response.content_part.done", "response.output_item.done",
        "response.function_call_arguments.delta", "response.function_call_arguments.done",
        "response.completed",
    ]
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "hello there"
    final, plain = events[-1]["response"], chat_to_response(chat, {"model": "m"}, "resp_1", 1.0)
    for item in final["output"] + plain["output"]:
        item.pop("id")  # item ids are random
    assert final == plain


def test_stream_that_breaks_off_fails_instead_of_completing():
    stream = ResponseStream({"model": "m"}, "resp_1", 1.0)
    stream.feed({"model": "m", "choices": [{"delta": {"content": "par"}, "finish_reason": None}]})
    last = stream.finish()[-1].decode()
    assert last.startswith("event: response.failed") and stream.response["error"]["code"] == "server_error"


def test_store_is_private_bounded_and_expires():
    now = [0.0]
    store = ResponseStore(max_entries=2, ttl_s=10, clock=lambda: now[0])
    for i in range(3):
        response = chat_to_response(chat_reply(f"a{i}"), {"model": "m"}, f"resp_{i}", 0.0)
        store.put(response, [{"role": "user", "content": f"q{i}"}], owner="team-a")
    assert store.get("resp_0", "team-a") is None  # evicted
    assert store.get("resp_2", "team-b") is None and not store.delete("resp_2", "team-b")
    assert store.get("resp_2", "team-a").conversation == [
        {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    assert store.delete("resp_2", "team-a") and store.get("resp_2", "team-a") is None
    now[0] = 11
    assert store.get("resp_1", "team-a") is None and len(store) == 0

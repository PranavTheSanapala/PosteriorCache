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


# --- the /v1/messages route -------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from posteriorcache.gateway.app import create_app  # noqa: E402
from posteriorcache.gateway.backends import MockBackend  # noqa: E402
from posteriorcache.gateway.scheduler import DeadlineScheduler  # noqa: E402
from posteriorcache.gateway.tenants import TenantLimiter  # noqa: E402


def message_body(text="hi", **extra):
    return {"model": "m", "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": text}], **extra}


def test_messages_route_shares_cache_with_chat():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    r1 = client.post("/v1/messages", json=message_body())
    assert r1.status_code == 200 and r1.headers["x-posteriorcache"] == "miss"
    msg = r1.json()
    assert msg["type"] == "message" and msg["role"] == "assistant"
    assert msg["content"][0]["type"] == "text" and msg["id"].startswith("msg_")
    assert msg["usage"]["output_tokens"] > 0
    assert r1.headers["anthropic-version"]
    # The same prompt through the OpenAI API is a hit: one shared cache.
    chat = {"model": "m", "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": "hi"}]}
    r2 = client.post("/v1/chat/completions", json=chat)
    assert r2.headers["x-posteriorcache"] == "hit"
    assert r2.json()["choices"][0]["message"]["content"] == msg["content"][0]["text"]
    assert backend.calls == 1
    stats = client.get("/stats").json()
    assert stats["gateway"]["requests_by_api"] == {"openai": 1, "anthropic": 1, "responses": 0}
    assert 'posteriorcache_api_requests_total{api="anthropic"} 1' in client.get("/metrics").text


def test_messages_stream_replays_hit_as_events():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    plain = client.post("/v1/messages", json=message_body("tell me")).json()
    with client.stream("POST", "/v1/messages", json=message_body("tell me", stream=True)) as r:
        assert r.headers["x-posteriorcache"] == "hit"
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = r.read().decode()
    parsed = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:]))
              for b in raw.strip().split("\n\n")]
    names = [n for n, _ in parsed]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    text = "".join(d["delta"]["text"] for n, d in parsed if n == "content_block_delta")
    assert text == plain["content"][0]["text"]


def test_messages_errors_use_anthropic_shape():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.post("/v1/messages", json={"model": "m", "messages": []})
    assert r.status_code == 400
    assert r.json()["type"] == "error"
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_messages_x_api_key_maps_to_tenant_key():
    tenants = TenantLimiter(api_keys={"sk-a": "team-a"})
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=tenants))
    bad = client.post("/v1/messages", json=message_body(), headers={"x-api-key": "nope"})
    assert bad.status_code == 401
    assert bad.json()["error"]["type"] == "authentication_error"
    ok = client.post("/v1/messages", json=message_body(), headers={"x-api-key": "sk-a"})
    assert ok.status_code == 200


def test_official_anthropic_sdk_talks_to_gateway():
    anthropic = pytest.importorskip("anthropic")
    backend = MockBackend(time_scale=0)
    sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver",
                              http_client=TestClient(create_app(backend)))
    request = {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    message = sdk.messages.create(**request)
    assert message.content[0].text and message.stop_reason == "end_turn"
    with sdk.messages.stream(**request) as stream:
        assert stream.get_final_text()
        assert stream.get_final_message().usage.output_tokens > 0


def test_count_tokens_counts_and_previews_cache():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    tools = [{"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}]
    bare = {k: v for k, v in message_body("hello " * 40).items() if k != "max_tokens"}
    r = client.post("/v1/messages/count_tokens", json=bare)
    assert r.status_code == 200 and r.json()["input_tokens"] > 50
    assert client.post("/v1/messages/count_tokens", json={**bare, "tools": tools}).json()[
        "input_tokens"] > r.json()["input_tokens"]
    full = message_body("hello " * 40)
    assert client.post("/v1/messages/count_tokens", json=full).headers[
        "x-posteriorcache-preview"] == "miss"
    sent = client.post("/v1/messages", json=full).json()
    assert sent["usage"]["input_tokens"] == r.json()["input_tokens"]
    hit = client.post("/v1/messages/count_tokens", json=full)
    assert hit.headers["x-posteriorcache-preview"] == "hit" and "age" in hit.headers
    no_cache = client.post("/v1/messages/count_tokens", json=full, headers={"cache-control": "no-cache"})
    assert no_cache.headers["x-posteriorcache-preview"] == "bypass"
    hot = client.post("/v1/messages/count_tokens", json={**full, "temperature": 0.7})
    assert hot.headers["x-posteriorcache-preview"] == "bypass"
    assert backend.calls == 1  # counting never reaches the backend
    stats = client.get("/stats").json()["gateway"]
    assert stats["count_tokens_previews"] == {"hit": 1, "miss": 3, "bypass": 2}
    assert stats["requests_by_api"]["anthropic"] == 1
    assert 'posteriorcache_count_tokens_total{preview="hit"} 1' in client.get("/metrics").text
    assert client.get("/stats").json()["cache"]["hits"] == 0  # previews are read-only


def test_count_tokens_auth_and_errors():
    tenants = TenantLimiter(api_keys={"sk-a": "team-a"})
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=tenants))
    body = message_body()
    bad = client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": "nope"})
    assert bad.status_code == 401 and bad.json()["error"]["type"] == "authentication_error"
    ok = client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": "sk-a"})
    assert ok.status_code == 200
    missing = client.post("/v1/messages/count_tokens", json={"model": "m"},
                          headers={"x-api-key": "sk-a"})
    assert missing.status_code == 400 and missing.json()["type"] == "error"


def test_anthropic_sdk_count_tokens():
    anthropic = pytest.importorskip("anthropic")
    sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver",
                              http_client=TestClient(create_app(MockBackend(time_scale=0))))
    counted = sdk.messages.count_tokens(model="m", messages=[{"role": "user", "content": "hi " * 20}])
    assert counted.input_tokens > 10

import json

import pytest

from softmaxx.gateway.responses import (
    BadResponsesRequest,
    ResponseStore,
    ResponseStream,
    chat_to_response,
    items_to_messages,
    responses_to_chat,
)
from softmaxx.gateway.streaming import response_to_chunks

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


def test_items_of_stored_responses_live_as_long_as_their_response(tmp_path):
    store = ResponseStore(max_entries=2)
    items = []
    for i in range(3):
        response = chat_to_response(chat_reply(f"a{i}"), {"model": "m"}, f"resp_{i}", 0.0)
        store.put(response, [{"role": "user", "content": "q"}], owner="team-a")
        items.append(response["output"][0])
    ids = [item["id"] for item in items]
    assert [store.item(i, "team-a") for i in ids] == [None, *items[1:]]  # the first was evicted
    assert store.item(ids[1], "team-b") is None and store.item("msg_x", "team-a") is None
    store.save(tmp_path / "s")
    restored = ResponseStore()
    restored.load(tmp_path / "s")
    assert restored.item(ids[1], "team-a") == items[1]
    store.delete("resp_1", "team-a")
    assert store.item(ids[1], "team-a") is None and len(store._made_by) == len(store) == 1


def ask(store, i, history=(), owner="team-a"):
    """Store turn ``i`` on top of ``history``; returns its conversation."""
    response = chat_to_response(chat_reply(f"a{i}"), {"model": "m"}, f"resp_{i}", 0.0)
    store.put(response, [*history, {"role": "user", "content": f"q{i}"}], owner)
    return store.get(f"resp_{i}", owner).conversation


def test_snapshot_round_trip_writes_and_shares_each_message_once(tmp_path):
    path = tmp_path / "responses.jsonl"
    store = ResponseStore()
    first = ask(store, 0)
    ask(store, 1, first)
    ask(store, 2, first)  # a second branch off the first turn
    ask(store, 3, owner="team-b")
    assert store.save(path) == 4
    assert path.stat().st_mode & 0o777 == 0o600 and list(tmp_path.iterdir()) == [path]
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert sum("msg" in line for line in lines) == 8  # 4 turns, not 12 copied messages

    restored = ResponseStore()
    assert restored.load(path) == 4
    for i in range(3):
        assert restored.get(f"resp_{i}", "team-a") == store.get(f"resp_{i}", "team-a")
    assert restored.get("resp_3", "team-a") is None and restored.get("resp_3", "team-b")
    one, two = (restored.get(f"resp_{i}", "team-a").conversation for i in (1, 2))
    assert one[0] is two[0] and one[2] is not two[2]


def test_snapshot_drops_expired_and_respects_size_and_recency(tmp_path):
    now = [0.0]
    path = tmp_path / "responses.jsonl"
    store = ResponseStore(ttl_s=10, clock=lambda: now[0])
    ask(store, 0)
    now[0] = 5
    for i in (1, 2, 3):
        ask(store, i)
    store.get("resp_1", "team-a")  # now the most recently used
    now[0] = 11
    assert store.save(path) == 3
    small = ResponseStore(max_entries=2, ttl_s=10, clock=lambda: now[0])
    assert small.load(path) == 2
    assert small.get("resp_2", "team-a") is None and small.get("resp_1", "team-a")
    now[0] = 16  # the age counts from creation, not from the restart
    assert ResponseStore(ttl_s=10, clock=lambda: now[0]).load(path) == 0


def test_deleted_response_does_not_come_back_after_a_crash(tmp_path):
    path = tmp_path / "responses.jsonl"
    store = ResponseStore()
    ask(store, 1, ask(store, 0))
    store.load(path)  # nothing there yet; deleting must not create the file
    ask(store, 9)
    assert store.delete("resp_9", "team-a") and not path.exists()
    store.save(path)
    assert store.delete("resp_0", "team-a")  # and no further save: a crash
    restored = ResponseStore()
    assert restored.load(path) == 1 and restored.get("resp_0", "team-a") is None
    assert len(restored.get("resp_1", "team-a").conversation) == 4  # later turns keep it
    assert restored.delete("resp_1", "team-a")  # deleting right after a restart counts too
    assert ResponseStore().load(path) == 0


def test_snapshot_rejects_other_files(tmp_path):
    path = tmp_path / "x"
    path.write_text('{"version": 1, "kind": "semantic"}\n')
    with pytest.raises(ValueError):
        ResponseStore().load(path)


# --- over HTTP ---------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from softmaxx.gateway.app import create_app  # noqa: E402
from softmaxx.gateway.backends import MockBackend  # noqa: E402
from softmaxx.gateway.tenants import TenantLimiter  # noqa: E402


class Recorder(MockBackend):
    """Mock backend that remembers the chat bodies it was sent."""

    def __init__(self):
        super().__init__(time_scale=0)
        self.bodies = []

    def _account(self, body):
        self.bodies.append(body)
        return super()._account(body)


BODY = {"model": "m", "input": "hi", "temperature": 0, "max_output_tokens": 16}


def test_route_shares_cache_with_chat_but_not_ids():
    backend = Recorder()
    client = TestClient(create_app(backend))
    chat = client.post("/v1/chat/completions", json={
        "model": "m", "temperature": 0, "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}]}).json()
    first, second = (client.post("/v1/responses", json=BODY) for _ in range(2))
    assert first.headers["x-softmaxx"] == "hit" and backend.calls == 1
    text = first.json()["output"][0]["content"][0]["text"]
    assert text == chat["choices"][0]["message"]["content"]
    assert first.json()["id"] != second.json()["id"]
    assert first.json()["usage"]["input_tokens_details"]["cached_tokens"] > 0
    stats = client.get("/stats").json()
    assert stats["gateway"]["requests_by_api"] == {"openai": 1, "anthropic": 0, "responses": 2, "completions": 0}
    assert stats["responses"]["stored"] == 2


@pytest.mark.parametrize("stream", [False, True])
def test_previous_response_id_continues_without_old_instructions(stream):
    backend = Recorder()
    client = TestClient(create_app(backend))
    r = client.post("/v1/responses", json={**BODY, "instructions": "be brief", "stream": stream})
    if stream:
        first = json.loads(r.text.strip().split("\n")[-1][len("data: "):])["response"]
    else:
        first = r.json()
    answer = first["output"][0]["content"][0]["text"]
    follow = client.post("/v1/responses", json={
        **BODY, "input": "and then?", "previous_response_id": first["id"]})
    assert follow.status_code == 200 and follow.json()["previous_response_id"] == first["id"]
    assert backend.bodies[-1]["messages"] == [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": answer},
        {"role": "user", "content": "and then?"}]


@pytest.mark.parametrize("stream", [False, True])
def test_item_reference_brings_back_an_earlier_tool_call(stream):
    """What the Vercel AI SDK sends after it ran a tool."""
    class Tools(Recorder):
        async def complete(self, body):
            self._account(body)
            return chat_reply(None, "tool_calls", tool_calls=[CALL], reasoning_content="look it up")

        async def stream(self, body):
            for chunk in response_to_chunks(await self.complete(body)):
                yield chunk

    backend = Tools()
    tenants = TenantLimiter(api_keys={"sk-a": "a", "sk-b": "b"})
    client = TestClient(create_app(backend, tenants=tenants))
    a, b = ({"authorization": f"Bearer sk-{t}"} for t in "ab")
    tools = [{"type": "function", "name": "weather", "parameters": {"type": "object"}}]
    r = client.post("/v1/responses", json={**BODY, "tools": tools, "stream": stream}, headers=a)
    first = json.loads(r.text.strip().split("\n")[-1][len("data: "):])["response"] if stream else r.json()
    follow = {**BODY, "tools": tools, "input": [
        {"role": "user", "content": "hi"},
        *({"type": "item_reference", "id": item["id"]} for item in first["output"]),
        {"type": "function_call_output", "call_id": "c1", "output": "sunny"}]}
    assert client.post("/v1/responses", json=follow, headers=a).status_code == 200
    _, assistant, tool = backend.bodies[-1]["messages"]
    assert assistant["tool_calls"] == [CALL] and assistant["reasoning_content"] == "look it up"
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    stolen = client.post("/v1/responses", json=follow, headers=b)
    assert stolen.status_code == 400 and "not found" in stolen.json()["error"]["message"]


def test_store_false_get_and_delete():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    unsaved = client.post("/v1/responses", json={**BODY, "store": False}).json()
    assert client.get(f"/v1/responses/{unsaved['id']}").status_code == 404
    saved = client.post("/v1/responses", json=BODY).json()
    url = f"/v1/responses/{saved['id']}"
    assert client.get(url).json() == saved
    assert client.delete(url).json()["deleted"] and client.get(url).status_code == 404
    r = client.post("/v1/responses", json={**BODY, "previous_response_id": saved["id"]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "previous_response_not_found"


def test_tenants_cannot_reach_each_others_responses():
    tenants = TenantLimiter(api_keys={"sk-a": "a", "sk-b": "b"})
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=tenants))
    a, b = ({"authorization": f"Bearer sk-{t}"} for t in "ab")
    assert client.post("/v1/responses", json=BODY).status_code == 401
    made = client.post("/v1/responses", json=BODY, headers=a).json()["id"]
    assert client.get(f"/v1/responses/{made}", headers=a).status_code == 200
    assert client.get(f"/v1/responses/{made}", headers=b).status_code == 404
    assert client.delete(f"/v1/responses/{made}", headers=b).status_code == 404
    stolen = client.post("/v1/responses", json={**BODY, "previous_response_id": made}, headers=b)
    assert stolen.status_code == 400


def test_upstream_failure_mid_stream_becomes_a_failed_event():
    class Broken(MockBackend):
        async def stream(self, body):
            yield {"model": "m", "choices": [{"delta": {"content": "par"}, "finish_reason": None}]}
            raise OSError("gone")

    client = TestClient(create_app(Broken(time_scale=0)))
    r = client.post("/v1/responses", json={**BODY, "stream": True})
    assert "event: response.failed" in r.text and "response.completed" not in r.text
    assert client.get("/stats").json()["responses"]["stored"] == 0


def test_official_openai_sdk_talks_to_gateway():
    openai = pytest.importorskip("openai")
    app = create_app(MockBackend(time_scale=0))
    sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1", http_client=TestClient(app))
    first = sdk.responses.create(**BODY)
    assert first.output_text and first.status == "completed"
    with sdk.responses.stream(model="m", input="more", previous_response_id=first.id) as stream:
        deltas = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
        final = stream.get_final_response()
    assert deltas == final.output_text and final.usage.output_tokens > 0
    assert sdk.responses.retrieve(final.id).previous_response_id == first.id
    sdk.responses.delete(final.id)
    with pytest.raises(openai.NotFoundError):
        sdk.responses.retrieve(final.id)
    with pytest.raises(openai.BadRequestError, match="web_search"):
        sdk.responses.create(model="m", input="hi", tools=[{"type": "web_search"}])


def test_sdk_reads_streamed_tool_calls():
    openai = pytest.importorskip("openai")

    class ToolBackend(MockBackend):
        async def stream(self, body):
            for chunk in response_to_chunks(chat_reply(None, "tool_calls", tool_calls=[CALL])):
                yield chunk

    sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1",
                        http_client=TestClient(create_app(ToolBackend(time_scale=0))))
    with sdk.responses.stream(model="m", input="weather?") as stream:
        call = stream.get_final_response().output[0]
    assert (call.type, call.call_id, json.loads(call.arguments)) == ("function_call", "c1", {"city": "SF"})

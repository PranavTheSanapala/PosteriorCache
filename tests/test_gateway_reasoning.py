"""A model's reasoning through the translated APIs, both ways."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from softmaxx.gateway.anthropic import (
    BadMessagesRequest,
    MessageStream,
    chat_to_message,
    messages_to_chat,
    thinking_display,
)
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend, prompt_tokens
from softmaxx.gateway.reasoning import (
    DIALECTS,
    REASONING_FIELDS,
    history_for_upstream,
    reasoning_controls,
)
from softmaxx.gateway.responses import (
    BadResponsesRequest,
    ResponseStream,
    chat_to_response,
    items_to_messages,
)
from softmaxx.gateway.streaming import response_to_chunks

WHY = "2 and 2 make 4"
CALL = {"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a":2}'}}
BOTH = dict.fromkeys(REASONING_FIELDS, WHY)


def reply(finish="stop", **message):
    return {"id": "chatcmpl-1", "model": "m", "created": 1,
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": None, **message}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9}}


class Reasoner(MockBackend):
    """Calls a tool when it has one and no result yet, and always reasons."""

    def __init__(self, field="reasoning_content"):
        super().__init__(time_scale=0)
        self.field, self.bodies = field, []

    def answer(self, body):
        self.bodies.append(body)
        if body.get("tools") and body["messages"][-1]["role"] != "tool":
            return reply("tool_calls", tool_calls=[CALL], **{self.field: WHY})
        return reply(content="It is 4.", **{self.field: WHY})

    async def complete(self, body):
        return self.answer(body)

    async def stream(self, body):
        for chunk in response_to_chunks(self.answer(body)):
            yield chunk


def test_history_keeps_reasoning_only_for_requests_with_tools():
    old = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "4", "reasoning": WHY}]
    kept, dropped = history_for_upstream(old, tools=True), history_for_upstream(old, tools=False)
    assert kept[1] == {"role": "assistant", "content": "4", **BOTH}
    assert dropped[1] == {"role": "assistant", "content": "4"}
    assert old[1]["reasoning"] == WHY and kept[0] is old[0]


def test_earlier_reasoning_counts_as_input_once():
    body = {"messages": [{"role": "assistant", "content": "4"}], "tools": [{"type": "function"}]}
    long = {**body, "messages": [{**body["messages"][0], **dict.fromkeys(REASONING_FIELDS, "r" * 400)}]}
    assert prompt_tokens(long) - prompt_tokens(body) == 100


# --- /v1/messages -----------------------------------------------------------


def message_events(chat, **kwargs):
    stream = MessageStream(**kwargs)
    raw = [e for c in response_to_chunks(chat) for e in stream.feed(c)] + stream.finish()
    return [json.loads(e.decode().split("data: ", 1)[1]) for e in raw]


def assemble(events):
    """The content blocks an SDK would put together from the events."""
    blocks = []
    for e in events:
        if e["type"] == "content_block_start":
            assert e["index"] == len(blocks)
            blocks.append(dict(e["content_block"]))
        elif e["type"] == "content_block_delta":
            assert e["index"] == len(blocks) - 1
            for k, v in e["delta"].items():
                if k != "type":
                    blocks[-1][k] = blocks[-1][k] + v
    return blocks


@pytest.mark.parametrize("fields", [{"reasoning_content": WHY}, {"reasoning": WHY}, BOTH])
@pytest.mark.parametrize("display", ["shown", "omitted", "hidden"])
def test_stream_and_plain_answers_have_the_same_thinking(fields, display):
    chat = reply(content="It is 4.", **fields)
    plain = chat_to_message(chat, thinking=display)["content"]
    assert assemble(message_events(chat, thinking=display)) == plain
    assert plain[-1] == {"type": "text", "text": "It is 4."}
    if display == "hidden":
        assert len(plain) == 1
    else:
        assert plain[0]["type"] == "thinking" and plain[0]["signature"]
        assert plain[0]["thinking"] == (WHY if display == "shown" else "")


@pytest.mark.parametrize("display", ["shown", "omitted"])
def test_thinking_blocks_go_back_with_a_tool_result(display):
    blocks = chat_to_message(reply("tool_calls", tool_calls=[CALL], reasoning=WHY), thinking=display)["content"]
    body = {"model": "m", "max_tokens": 9, "tools": [{"name": "add"}], "messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "4"}]}]}
    assert messages_to_chat(body)["messages"][1] == {
        "role": "assistant", "content": None, "tool_calls": [CALL], **BOTH}


def test_blocks_from_elsewhere_and_damaged_ones():
    def turn(block):
        return messages_to_chat({"model": "m", "max_tokens": 9, "tools": [{"name": "add"}], "messages": [
            {"role": "assistant", "content": [block, {"type": "text", "text": "4"}]}]})["messages"][0]

    plain = {"role": "assistant", "content": "4"}
    assert turn({"type": "redacted_thinking", "data": "x"}) == plain
    assert turn({"type": "thinking", "thinking": "", "signature": "EqQB"}) == plain
    with pytest.raises(BadMessagesRequest, match="signature"):
        turn({"type": "thinking", "thinking": "", "signature": "softmaxx.1.%%"})


def test_thinking_setting_decides_what_is_shown():
    assert thinking_display({}) == "shown"
    assert thinking_display({"thinking": {"type": "enabled", "budget_tokens": 1024}}) == "shown"
    assert thinking_display({"thinking": {"type": "adaptive", "display": "omitted"}}) == "omitted"
    assert thinking_display({"thinking": {"type": "disabled"}}) == "hidden"
    client = TestClient(create_app(Reasoner()))
    body = {"model": "m", "max_tokens": 9, "temperature": 0, "messages": [{"role": "user", "content": "2+2?"}]}
    shown = client.post("/v1/messages", json=body)
    hidden = client.post("/v1/messages", json={**body, "thinking": {"type": "disabled"}})
    # one cached answer, shown two ways
    assert hidden.headers["x-softmaxx"] == "hit"
    assert [b["type"] for b in shown.json()["content"]] == ["thinking", "text"]
    assert [b["type"] for b in hidden.json()["content"]] == ["text"]
    assert client.post("/v1/messages", json={**body, "thinking": "yes"}).status_code == 400


def test_anthropic_sdk_runs_a_tool_loop_with_thinking():
    anthropic = pytest.importorskip("anthropic")
    backend = Reasoner("reasoning")
    sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver",
                              http_client=TestClient(create_app(backend)))
    ask = {"model": "m", "max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024},
           "tools": [{"name": "add", "input_schema": {"type": "object"}}]}
    turns = [{"role": "user", "content": "2+2?"}]
    with sdk.messages.stream(messages=turns, **ask) as stream:
        thought = "".join(e.thinking for e in stream if e.type == "thinking")
        first = stream.get_final_message()
    assert thought == WHY and [b.type for b in first.content] == ["thinking", "tool_use"]
    turns += [{"role": "assistant", "content": first.content},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "4"}]}]
    last = sdk.messages.create(messages=turns, **ask)
    assert [b.type for b in last.content] == ["thinking", "text"]
    assert backend.bodies[-1]["messages"][1]["reasoning"] == WHY


def controls(dialect, **settings):
    body = {"model": "m", "max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}]}
    chat = messages_to_chat({**body, **settings}, dialect)
    return {k: v for k, v in chat.items() if k not in body}


BUDGET = {"type": "enabled", "budget_tokens": 2048}
NONE = {"reasoning_effort": "none"}
VLLM_NONE = {**NONE, "chat_template_kwargs": {"enable_thinking": False}}
OFF = {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize(("settings", "openai", "vllm", "deepseek"), [
    ({}, {}, {}, {}),
    ({"thinking": {"type": "disabled"}}, NONE, VLLM_NONE, OFF),
    ({"thinking": {"type": "between_tools"}}, NONE, VLLM_NONE, OFF),
    ({"thinking": {"type": "adaptive"}}, {}, {}, {"thinking": {"type": "enabled"}}),
    ({"thinking": BUDGET}, {}, {"thinking_token_budget": 2048}, {"thinking": {"type": "enabled"}}),
    ({"output_config": {"effort": "low"}}, *[{"reasoning_effort": "low"}] * 3),
    # off wins over an effort
    ({"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}, NONE, VLLM_NONE, OFF),
])
def test_reasoning_settings_in_each_servers_words(settings, openai, vllm, deepseek):
    assert controls("off", **settings) == {}
    assert controls("openai", **settings) == openai
    assert controls("vllm", **settings) == vllm
    assert controls("deepseek", **settings) == deepseek
    # the words of vLLM, except for the budget
    names = {"thinking_token_budget": "thinking_budget_tokens"}
    assert controls("llamacpp", **settings) == {names.get(k, k): v for k, v in vllm.items()}


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize(("settings", "names"), [
    ({"thinking": {"type": "enable"}}, "thinking.type"),
    ({"thinking": {"type": "enabled", "budget_tokens": 100}}, "budget_tokens"),
    ({"thinking": {"type": "enabled", "budget_tokens": "2048"}}, "budget_tokens"),
    ({"output_config": {"effort": "ultra"}}, "effort"),
    ({"output_config": "low"}, "output_config"),
])
def test_bad_reasoning_settings_are_refused_whatever_the_server(dialect, settings, names):
    with pytest.raises(BadMessagesRequest, match=names):
        controls(dialect, **settings)


def test_unknown_dialect():
    with pytest.raises(ValueError, match="deepseek"):
        reasoning_controls("sglang")


def test_reasoning_setting_reaches_the_server_and_the_cache_key():
    backend = Reasoner()
    client = TestClient(create_app(backend, reasoning_control="vllm"))
    body = {"model": "m", "max_tokens": 4096, "temperature": 0, "messages": [{"role": "user", "content": "2+2?"}]}
    off = {**body, "thinking": {"type": "disabled"}}

    def preview(ask):
        reply = client.post("/v1/messages/count_tokens", json=ask)
        return reply.headers["x-softmaxx-preview"]

    assert client.post("/v1/messages", json=body).headers["x-softmaxx"] == "miss"
    # an answer reasoned about at length is not the answer to a request for none
    assert preview(body) == "hit" and preview(off) == "miss"
    assert client.post("/v1/messages", json=off).headers["x-softmaxx"] == "miss"
    assert [b.get("reasoning_effort") for b in backend.bodies] == [None, "none"]
    assert preview(off) == "hit"
    # how the reasoning is displayed is not the server's business
    shown = {**body, "thinking": {"type": "adaptive", "display": "omitted"}}
    assert client.post("/v1/messages", json=shown).headers["x-softmaxx"] == "hit"


def test_cli_reasoning_control(tmp_path):
    from softmaxx.gateway.__main__ import build_app, parse_args

    config = tmp_path / "gateway.toml"
    config.write_text('reasoning_control = "deepseek"\n')
    assert parse_args(["--config", str(config)]).reasoning_control == "deepseek"
    ask = {"model": "m", "max_tokens": 2048, "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
    low = {**ask, "output_config": {"effort": "low"}}
    for flags, second in (([], "hit"), (["--reasoning-control", "openai"], "miss")):
        client = TestClient(build_app(parse_args(["--mock-time-scale", "0", *flags])))
        assert client.post("/v1/messages", json=ask).headers["x-softmaxx"] == "miss"
        assert client.post("/v1/messages", json=low).headers["x-softmaxx"] == second
    with pytest.raises(ValueError, match="reasoning_control"):
        create_app(Reasoner(), reasoning_control="sglang")


# --- /v1/responses ----------------------------------------------------------


def without_ids(items):
    return [{k: v for k, v in item.items() if k != "id"} for item in items]


@pytest.mark.parametrize("chat", [
    reply(content="It is 4.", reasoning_content=WHY),
    reply(content="It is 4.", **BOTH),
    reply("tool_calls", tool_calls=[CALL], reasoning=WHY),
    reply("tool_calls", content="Adding.", tool_calls=[CALL], reasoning=WHY),
    reply("length", reasoning=WHY),
    reply("length", content="It", reasoning=WHY),
])
def test_response_stream_and_plain_answer_have_the_same_reasoning(chat):
    request = {"model": "m", "input": "2+2?"}
    plain = chat_to_response(chat, request, "resp_1", 0)
    stream = ResponseStream(request, "resp_1", 0)
    raw = [e for c in response_to_chunks(chat) for e in stream.feed(c)] + stream.finish()
    events = [json.loads(e.decode().split("data: ", 1)[1]) for e in raw]
    assert without_ids(events[-1]["response"]["output"]) == without_ids(plain["output"])
    first = plain["output"][0]
    assert first["type"] == "reasoning" and first["content"] == [{"type": "reasoning_text", "text": WHY}]
    assert "".join(e["delta"] for e in events if e["type"] == "response.reasoning_text.delta") == WHY
    added = [e["output_index"] for e in events if e["type"] == "response.output_item.added"]
    done = [e["output_index"] for e in events if e["type"] == "response.output_item.done"]
    assert added == done == list(range(len(plain["output"])))


def test_reasoning_items_join_the_turn_they_belong_to():
    def thought(text):
        return {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": text}]}

    call = {"type": "function_call", "call_id": "c1", "name": "add", "arguments": "{}"}
    messages = items_to_messages([
        thought("cut off"), {"role": "user", "content": "2+2?"},
        thought("a"), call, {"type": "function_call_output", "call_id": "c1", "output": "4"},
        thought("b"), {"role": "assistant", "content": "4"},
        {"type": "reasoning", "summary": [], "encrypted_content": "xyz"}, {"role": "assistant", "content": "!"},
    ])
    assert [(m["role"], m.get("reasoning_content")) for m in messages] == [
        ("user", None), ("assistant", "a"), ("tool", None), ("assistant", "b"), ("assistant", None)]
    with pytest.raises(BadResponsesRequest, match="reasoning"):
        items_to_messages([{"type": "reasoning", "content": "text"}])


@pytest.mark.parametrize("stored", [True, False])
def test_openai_sdk_runs_a_tool_loop_with_reasoning(stored):
    openai = pytest.importorskip("openai")
    backend = Reasoner("reasoning")
    sdk = openai.OpenAI(api_key="x", base_url="http://testserver/v1",
                        http_client=TestClient(create_app(backend)))
    tools = [{"type": "function", "name": "add", "parameters": {"type": "object"}, "strict": False}]
    with sdk.responses.stream(model="m", input="2+2?", tools=tools) as stream:
        thought = "".join(e.delta for e in stream if e.type == "response.reasoning_text.delta")
        first = stream.get_final_response()
    assert thought == WHY and [i.type for i in first.output] == ["reasoning", "function_call"]
    result = {"type": "function_call_output", "call_id": "c1", "output": "4"}
    if stored:
        follow = {"input": [result], "previous_response_id": first.id}
    else:
        follow = {"input": [{"role": "user", "content": "2+2?"},
                            *(i.model_dump(exclude_none=True) for i in first.output), result]}
    last = sdk.responses.create(model="m", tools=tools, **follow)
    assert last.output_text == "It is 4." and last.output[0].content[0].text == WHY
    assert backend.bodies[-1]["messages"][1] == {
        "role": "assistant", "content": None, "tool_calls": [CALL], **BOTH}


def test_stored_reasoning_is_not_sent_without_tools():
    backend = Reasoner()
    client = TestClient(create_app(backend))
    first = client.post("/v1/responses", json={"model": "m", "input": "2+2?"}).json()
    client.post("/v1/responses", json={"model": "m", "input": "sure?", "previous_response_id": first["id"]})
    assert backend.bodies[-1]["messages"][1] == {"role": "assistant", "content": "It is 4."}


@pytest.mark.parametrize(("dialect", "none"), [("off", NONE), ("openai", NONE), ("vllm", VLLM_NONE),
                                               ("llamacpp", VLLM_NONE), ("deepseek", OFF)])
def test_responses_effort_in_each_servers_words(dialect, none):
    backend = Reasoner()
    client = TestClient(create_app(backend, reasoning_control=dialect))
    for effort in ("none", "low"):
        ask = {"model": "m", "input": "hi", "reasoning": {"effort": effort}}
        assert client.post("/v1/responses", json=ask).status_code == 200
    sent = [{k: b[k] for k in ("reasoning_effort", "thinking", "chat_template_kwargs") if k in b} for b in backend.bodies]
    assert sent == [none, {"reasoning_effort": "low"}]

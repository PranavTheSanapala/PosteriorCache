import json
import uuid

import httpx
import pytest

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
OFF = {"type": "disabled"}
SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def ask(text, fresh=True):
    """One question, in words no earlier run has cached."""
    note = f" (request {uuid.uuid4().hex[:8]})" if fresh else ""
    return [{"role": "user", "content": text + note}]


def test_a_repeat_is_answered_from_the_cache_with_the_same_words(openai_client, model):
    create = openai_client.chat.completions.with_raw_response.create
    request = dict(model=model, messages=ask("Name three colors."), temperature=0, max_tokens=30,
                   extra_body=NO_THINKING)
    first, second = create(**request), create(**request)
    assert [r.headers["x-softmaxx"] for r in (first, second)] == ["miss", "hit"]
    first, second = first.parse(), second.parse()
    assert first.choices[0].message.content == second.choices[0].message.content != ""
    assert first.usage.completion_tokens == second.usage.completion_tokens
    assert second.usage.prompt_tokens_details.cached_tokens == first.usage.prompt_tokens


def test_a_stream_and_its_replay_say_the_same(openai_client, model):
    def words():
        chunks = list(openai_client.chat.completions.create(
            model=model, messages=messages, temperature=0, max_tokens=30, stream=True,
            stream_options={"include_usage": True}, extra_body=NO_THINKING))
        assert chunks[-1].usage.completion_tokens > 0
        return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)

    messages = ask("Count to five.")
    assert words() == words() != ""


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls(openai_client, model, stream):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city", "parameters": CITY}}]
    reply = openai_client.chat.completions.create(
        model=model, messages=ask("What is the weather in Paris? Use the tool."), tools=tools,
        temperature=0, max_tokens=150, stream=stream, extra_body=NO_THINKING)
    if stream:
        calls = [t.function for c in reply if c.choices for t in c.choices[0].delta.tool_calls or []]
        name = "".join(c.name or "" for c in calls)
        arguments = "".join(c.arguments or "" for c in calls)
    else:
        call = reply.choices[0].message.tool_calls[0].function
        name, arguments = call.name, call.arguments
    assert name == "get_weather" and "city" in json.loads(arguments)


def test_json_schema(openai_client, model):
    reply = openai_client.chat.completions.create(
        model=model, messages=ask("Invent a person, as JSON."), temperature=0, max_tokens=80,
        extra_body=NO_THINKING,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "person", "strict": True, "schema": SCHEMA}})
    assert set(json.loads(reply.choices[0].message.content)) == {"name", "age"}


def test_completions(openai_client, model):
    reply = openai_client.completions.create(
        model=model, prompt=["The sky is", "Water is"], max_tokens=6, temperature=0)
    assert [c.index for c in reply.choices] == [0, 1] and all(c.text for c in reply.choices)


def test_responses_remember_the_conversation(openai_client, model):
    first = openai_client.responses.create(
        model=model, input="My name is Zed. Just say hi.", max_output_tokens=400)
    second = openai_client.responses.create(
        model=model, input="And now?", previous_response_id=first.id, max_output_tokens=16)
    assert second.usage.input_tokens > first.usage.input_tokens


def test_messages_without_thinking_spend_their_tokens_on_the_answer(anthropic_client, model):
    # vLLM 0.19.1 reasoned anyway and the reply was empty.
    reply = anthropic_client.messages.create(
        model=model, max_tokens=40, messages=ask("Name three colors."), thinking=OFF)
    assert [b.type for b in reply.content] == ["text"] and reply.content[0].text.strip()
    with anthropic_client.messages.stream(
            model=model, max_tokens=40, messages=ask("Name three colors."), thinking=OFF) as stream:
        assert stream.get_final_text().strip()


def test_messages_with_thinking_show_it(anthropic_client, model):
    reply = anthropic_client.messages.create(model=model, max_tokens=60, messages=ask("What is 2+2?"))
    assert reply.content[0].type == "thinking" and reply.content[0].thinking


def test_a_thinking_budget_leaves_room_for_the_answer(anthropic_client, model, dialect):
    if dialect == "vllm":
        pytest.skip("vLLM 0.19.1 takes a budget only with --reasoning-config")
    # Left to itself the model thinks about this one past 1,400 tokens.
    puzzle = ("Find all integer solutions of x^3 + y^3 + z^3 = 42 with |x|,|y|,|z| < 100, "
              "or prove there are none. Check carefully.")
    reply = anthropic_client.messages.create(
        model=model, max_tokens=1100, messages=ask(puzzle, fresh=False),
        thinking={"type": "enabled", "budget_tokens": 1024}, extra_body={"temperature": 0})
    assert [b.type for b in reply.content] == ["thinking", "text"] and reply.content[1].text.strip()


def test_a_tool_loop_over_messages(anthropic_client, model):
    tools = [{"name": "get_weather", "description": "Current weather in a city", "input_schema": CITY}]
    messages = ask("What is the weather in Paris? Use the tool.")
    request = dict(model=model, max_tokens=500, tools=tools, thinking=OFF)
    first = anthropic_client.messages.create(messages=messages, **request)
    call = next(b for b in first.content if b.type == "tool_use")
    messages += [
        {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in first.content]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": "18C and sunny"}]},
    ]
    second = anthropic_client.messages.create(messages=messages, **request)
    assert "18" in "".join(b.text for b in second.content if b.type == "text")


@pytest.mark.parametrize("text", [
    "Hi.", "The quick brown fox jumps over the lazy dog. " * 40, json.dumps(list(range(0, 9999, 77))),
    "今天天气很好，我们去公园散步吧。" * 20,
], ids=["short", "prose", "numbers", "chinese"])
def test_token_counts_are_the_servers_own(gateway, upstream, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    ours = httpx.post(f"{gateway}/v1/messages/count_tokens", json=body, timeout=30)
    used = httpx.post(f"{upstream}/v1/chat/completions", json={**body, "max_tokens": 1}, timeout=60)
    assert ours.headers["x-softmaxx-token-count"] == "exact"
    assert ours.json()["input_tokens"] == used.json()["usage"]["prompt_tokens"]


def test_the_servers_errors_reach_the_client(gateway, upstream, model, dialect):
    bad = [{"model": model, "messages": ask("hi " * 50_000)}]
    if dialect == "vllm":  # llama.cpp answers with the model it has, whatever the name
        bad.append({"model": "no-such-model", "messages": ask("hi")})
    for body in bad:
        ours, theirs = (httpx.post(f"{url}/v1/chat/completions", json=body, timeout=60)
                        for url in (gateway, upstream))
        assert ours.status_code == theirs.status_code >= 400
        assert ours.json()["error"]["message"] == theirs.json()["error"]["message"]


def test_the_router_counts_what_the_server_had_cached(routing_gateway, model):
    """vLLM needs ``--enable-prompt-tokens-details`` for this; llama.cpp always tells."""
    guide = f"Guide {uuid.uuid4().hex}. " + "Answer politely and keep it short. " * 60
    for question in ("What is a cache?", "What is a queue?", "What is a stream?"):
        messages = [{"role": "system", "content": guide}, *ask(question)]
        httpx.post(f"{routing_gateway}/v1/chat/completions", timeout=60, json={
            "model": model, "messages": messages, "max_tokens": 2}).raise_for_status()
    router = httpx.get(f"{routing_gateway}/stats").json()["router"]
    warm, idle = sorted(router["replicas"], key=lambda r: -r["requests"])
    assert (warm["requests"], idle["requests"]) == (3, 0)
    # Two of the three found the guide, less the block it ends in the middle of.
    assert 0.4 < warm["cached_tokens"] / warm["prompt_tokens"] < 0.67
    assert warm["cached_tokens"] <= warm["expected_cached_tokens"] * 1.1

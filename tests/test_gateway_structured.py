"""Structured outputs on /v1/messages: the schema has to reach the model server."""

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from posteriorcache.gateway.anthropic import BadMessagesRequest, chat_to_message, messages_to_chat
from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.streaming import response_to_chunks

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "seats": {"type": "integer"}},
    "required": ["name", "seats"],
    "additionalProperties": False,
}
FORMAT = {"type": "json_schema", "schema": SCHEMA}


def body(**extra):
    return {"model": "m", "max_tokens": 64, "temperature": 0,
            "messages": [{"role": "user", "content": "Ada wants 3 seats"}], **extra}


class JsonBackend(MockBackend):
    """Records each request and answers with fixed JSON when a schema is set."""

    def __init__(self):
        super().__init__(time_scale=0)
        self.seen = []

    async def complete(self, request):
        self.seen.append(request)
        out = await super().complete(request)
        if "response_format" in request:
            out["choices"][0]["message"]["content"] = '{"name": "Ada", "seats": 3}'
        return out


def test_format_becomes_strict_response_format():
    chat = messages_to_chat(body(output_config={"format": FORMAT, "effort": "low"}))
    assert chat["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": SCHEMA, "strict": True},
    }
    assert "output_config" not in chat


def test_beta_name_means_the_same():
    assert messages_to_chat(body(output_format=FORMAT)) == messages_to_chat(
        body(output_config={"format": FORMAT}))


@pytest.mark.parametrize("extra", [{}, {"output_config": {}}, {"output_config": {"format": None}}])
def test_no_format_sends_none(extra):
    assert "response_format" not in messages_to_chat(body(**extra))


@pytest.mark.parametrize("extra, message", [
    ({"output_config": {"format": "json"}}, "output_config.format.type"),
    ({"output_config": {"format": {"type": "json_object"}}}, "output_config.format.type"),
    ({"output_config": {"format": {"type": "json_schema"}}}, "output_config.format.schema"),
    ({"output_format": {"type": "json_schema", "schema": "x"}}, "output_format.schema"),
    ({"output_format": FORMAT, "output_config": {"format": FORMAT}}, "not both"),
    ({"output_config": {"format": FORMAT},
      "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "{"}]}, "prefilled"),
])
def test_unusable_formats_are_refused(extra, message):
    with pytest.raises(BadMessagesRequest, match=message):
        messages_to_chat(body(**extra))


def test_strict_tools_stay_strict():
    tool = {"name": "book", "input_schema": SCHEMA}
    tools = messages_to_chat(body(tools=[{**tool, "strict": True}, tool]))["tools"]
    assert tools[0]["function"]["strict"] is True
    assert "strict" not in tools[1]["function"]


def test_schema_is_part_of_the_cache_key():
    backend = JsonBackend()
    client = TestClient(create_app(backend))
    outcome = lambda **extra: client.post(
        "/v1/messages", json=body(**extra)).headers["X-PosteriorCache"]
    other = {"type": "json_schema", "schema": {**SCHEMA, "required": ["name"]}}
    assert outcome() == "miss"
    assert outcome(output_config={"format": FORMAT}) == "miss"
    assert outcome(output_config={"format": other}) == "miss"
    assert outcome(output_config={"format": FORMAT}) == "hit"
    assert len(backend.seen) == 3


def test_bad_format_is_a_400_in_anthropic_shape():
    client = TestClient(create_app(JsonBackend()))
    bad = client.post("/v1/messages", json=body(output_config={"format": {"type": "xml"}}))
    assert bad.status_code == 400
    assert bad.json()["error"]["type"] == "invalid_request_error"


def test_anthropic_sdk_parse_returns_the_model():
    anthropic = pytest.importorskip("anthropic")
    pydantic = pytest.importorskip("pydantic")

    class Order(pydantic.BaseModel):
        name: str
        seats: int

    backend = JsonBackend()
    sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver",
                              http_client=TestClient(create_app(backend)))
    request = {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "Ada, 3"}]}
    message = sdk.messages.parse(**request, output_format=Order)
    assert message.parsed_output == Order(name="Ada", seats=3)
    sent = backend.seen[0]["response_format"]["json_schema"]["schema"]
    assert sent["required"] == ["name", "seats"]
    assert json.loads(message.content[0].text) == {"name": "Ada", "seats": 3}


class RefusingBackend(MockBackend):
    """Declines the way OpenAI does under a schema: no content, a ``refusal``
    and an ordinary ``stop``."""

    async def complete(self, request):
        out = await super().complete(request)
        out["choices"][0]["message"] |= {"content": None, "refusal": "I can't help with that."}
        return out

    async def stream(self, request):
        for chunk in response_to_chunks(await self.complete(request)):
            yield chunk


@pytest.mark.parametrize("first", ["plain", "stream"])
def test_refusals_are_not_mistaken_for_answers(first):
    """Sent both ways, so the second request replays the cached refusal."""
    anthropic = pytest.importorskip("anthropic")
    app = create_app(RefusingBackend(time_scale=0))
    sdk = anthropic.Anthropic(api_key="x", base_url="http://testserver", http_client=TestClient(app))
    request = {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "x"}],
               "output_config": {"format": FORMAT}, "extra_body": {"temperature": 0}}

    def plain():
        return sdk.messages.create(**request)

    def stream():
        with sdk.messages.stream(**request) as events:
            return events.get_final_message()

    for call in (plain, stream) if first == "plain" else (stream, plain):
        message = call()
        assert message.stop_reason == "refusal"
        assert [b.text for b in message.content] == ["I can't help with that."]
    assert app.state.cache.hits == 1


def test_a_cut_off_refusal_keeps_its_stop_reason():
    choice = {"message": {"content": None, "refusal": "I can"}, "finish_reason": "length"}
    assert chat_to_message({"choices": [choice]})["stop_reason"] == "max_tokens"

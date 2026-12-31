"""Upstream failures as clients see them: real statuses and messages, in JSON
replies and in streams, without the replica's address."""

import json

import anthropic
import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend, OpenAICompatibleBackend
from softmaxx.gateway.errors import UpstreamStreamError, describe_failure
from softmaxx.gateway.router import ReplicaRouter, is_replica_fault

HOST = "gpu-7.internal"
TOO_LONG = {
    "message": "maximum context length is 4096 tokens",
    "type": "invalid_request_error",
    "param": "messages",
    "code": "context_length_exceeded",
}
CHUNK = {
    "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None}],
}


def upstream(handler) -> OpenAICompatibleBackend:
    backend = OpenAICompatibleBackend(f"http://{HOST}/v1")
    backend.client = httpx.AsyncClient(
        base_url=f"http://{HOST}/v1", transport=httpx.MockTransport(handler)
    )
    return backend


def refusing(status, error=None, headers=None):
    payload = {"json": {"error": error}} if error else {"text": "<html>oops</html>"}
    return upstream(lambda _req: httpx.Response(status, headers=headers, **payload))


def breaking(*events, then=None):
    """An upstream that streams ``events`` and then fails with ``then``."""

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for item in events:
                yield b"data: " + json.dumps(item).encode() + b"\n\n"
            if then is not None:
                raise then

    return upstream(lambda _req: httpx.Response(200, stream=Body()))


def ask(client, stream=False, **extra):
    body = {"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}
    return client.post("/v1/chat/completions", json=body | extra)


def events_of(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("temperature", [0, 1])  # shared miss, private bypass
def test_client_sees_the_upstreams_own_error(stream, temperature):
    client = TestClient(create_app(refusing(400, TOO_LONG)))
    r = ask(client, stream, temperature=temperature)
    assert r.status_code == 400
    assert r.json() == {"error": TOO_LONG}
    assert r.headers["X-Softmaxx"] == "upstream_error"
    assert r.headers["content-type"] == "application/json"
    stats = client.get("/stats").json()["gateway"]
    assert stats["requests_upstream_error"] == 1
    assert stats["requests_miss"] == stats["requests_bypass"] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_rate_limit_keeps_its_retry_after(stream):
    client = TestClient(create_app(refusing(429, {"message": "slow down"}, {"Retry-After": "7"})))
    r = ask(client, stream)
    assert (r.status_code, r.headers["Retry-After"]) == (429, "7")
    assert r.json()["error"] == {"message": "slow down", "type": "upstream_error"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "backend, status, code",
    [
        (refusing(401, {"message": "Incorrect API key sk-secret"}), 502, "upstream_auth"),
        (breaking(then=httpx.ConnectError(f"no route to {HOST}")), 502, "upstream_unreachable"),
        (breaking(then=httpx.ReadTimeout(f"{HOST} timed out")), 504, "upstream_timeout"),
        (refusing(503), 503, None),
    ],
)
def test_gateway_side_failures_do_not_leak_details(backend, status, code, stream, caplog):
    r = ask(TestClient(create_app(backend)), stream)
    assert r.status_code == status
    assert r.json()["error"].get("code") == code
    assert HOST not in r.text and "sk-secret" not in r.text
    assert HOST in caplog.text  # the operator still gets the address


def test_flat_vllm_error_is_understood():
    flat = {"object": "error", "message": "bad top_p", "type": "BadRequestError", "code": 400}
    backend = upstream(lambda _req: httpx.Response(400, json=flat))
    r = ask(TestClient(create_app(backend)))
    assert r.json()["error"] == {"message": "bad top_p", "type": "BadRequestError", "code": 400}


@pytest.mark.parametrize("temperature", [0, 1])
def test_stream_that_breaks_midway_ends_with_an_error_event(temperature):
    client = TestClient(create_app(breaking(CHUNK, then=httpx.ReadError(HOST))))
    r = ask(client, True, temperature=temperature)
    assert r.status_code == 200
    first, last = events_of(r.text)
    assert first["choices"][0]["delta"]["content"] == "Hel"
    assert last["error"]["code"] == "upstream_unreachable"
    assert "[DONE]" not in r.text and HOST not in r.text
    # nothing partial was cached
    assert ask(client, True, temperature=temperature).headers["X-Softmaxx"] != "hit"


def test_error_event_inside_an_upstream_stream():
    oom = {"message": "engine died", "type": "InternalServerError", "code": 500}
    r = ask(TestClient(create_app(breaking({"error": oom}))), True)
    assert (r.status_code, r.json()["error"]) == (500, oom)
    r = ask(TestClient(create_app(breaking(CHUNK, {"error": oom}))), True)
    assert events_of(r.text)[-1] == {"error": oom}
    assert "[DONE]" not in r.text


def test_in_band_errors_count_against_the_replica_only_when_it_is_at_fault():
    assert is_replica_fault(UpstreamStreamError({"message": "x", "code": 500}))
    assert is_replica_fault(UpstreamStreamError("no code"))
    assert not is_replica_fault(UpstreamStreamError({"message": "x", "code": 400}))
    assert describe_failure(UpstreamStreamError("no code")).status == 502


def test_router_retries_a_stream_that_fails_before_its_first_chunk():
    router = ReplicaRouter(
        [breaking({"error": {"message": "dead", "code": 500}}), MockBackend(time_scale=0)],
        policy="round_robin",
    )
    r = ask(TestClient(create_app(router)), True)
    assert r.status_code == 200 and r.text.endswith("data: [DONE]\n\n")
    assert "error" not in r.text and router.retries == 1


def test_messages_api_translates_stream_failures():
    ask_message = {
        "model": "m", "max_tokens": 5, "stream": True, "messages": [{"role": "user", "content": "hi"}]
    }
    r = TestClient(create_app(refusing(400, TOO_LONG))).post("/v1/messages", json=ask_message)
    assert r.status_code == 400
    assert r.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": TOO_LONG["message"]},
    }
    broken = create_app(breaking(CHUNK, then=httpx.ReadError(HOST)))
    r = TestClient(broken).post("/v1/messages", json=ask_message)
    assert "event: error\n" in r.text and "message_stop" not in r.text
    assert events_of(r.text)[-1]["type"] == "error"


def test_responses_api_translates_stream_failures():
    body = {"model": "m", "input": "hi", "stream": True}
    r = TestClient(create_app(refusing(400, TOO_LONG))).post("/v1/responses", json=body)
    assert (r.status_code, r.json()["error"]) == (400, TOO_LONG)
    broken = create_app(breaking(CHUNK, then=httpx.ReadError(HOST)))
    r = TestClient(broken).post("/v1/responses", json=body)
    last = events_of(r.text)[-1]
    assert last["type"] == "response.failed"
    assert last["response"]["error"]["message"] == "could not reach the upstream"


def test_sdks_raise_their_own_exceptions():
    def sdk(cls, backend, **kwargs):
        http = TestClient(create_app(backend))
        return cls(api_key="k", http_client=http, max_retries=0, **kwargs)

    chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    client = sdk(openai.OpenAI, refusing(400, TOO_LONG), base_url="http://testserver/v1")
    with pytest.raises(openai.BadRequestError) as err:
        client.chat.completions.create(**chat, stream=True)
    assert err.value.code == "context_length_exceeded"

    client = sdk(
        openai.OpenAI, breaking(CHUNK, then=httpx.ReadError("x")), base_url="http://testserver/v1"
    )
    with pytest.raises(openai.APIError, match="could not reach the upstream"):
        list(client.chat.completions.create(**chat, stream=True))

    client = sdk(
        anthropic.Anthropic, breaking(CHUNK, then=httpx.ReadError("x")), base_url="http://testserver"
    )
    with pytest.raises(anthropic.APIStatusError, match="could not reach the upstream"):
        list(client.messages.create(**chat, max_tokens=5, stream=True))


@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/v1/embeddings", "/v1/lint", "/v1/batches"]
)
@pytest.mark.parametrize("raw", [b"{not json", b"[]", b"\xff"])
def test_malformed_bodies_are_a_400_and_never_reach_the_backend(path, raw):
    backend = MockBackend(time_scale=0)
    r = TestClient(create_app(backend)).post(path, content=raw)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert backend.calls == backend.embed_calls == 0


@pytest.mark.parametrize("messages", [None, "hi", ["hi"]])
def test_unreadable_messages_are_a_400(messages):
    r = TestClient(create_app(MockBackend(time_scale=0))).post(
        "/v1/chat/completions", json={"model": "m", "messages": messages}
    )
    assert r.status_code == 400 and "'messages'" in r.json()["error"]["message"]


@pytest.mark.parametrize("deadline", ["soon", "nan", "inf"])
@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/embeddings", {"input": "hi"}),
        ("/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_bad_deadline_header_is_a_400(path, body, deadline):
    client = TestClient(create_app(MockBackend(time_scale=0)))
    headers = {"X-Softmaxx-Deadline-Ms": deadline}
    r = client.post(path, json={"model": "m"} | body, headers=headers)
    assert r.status_code == 400 and "deadline-ms" in r.json()["error"]["message"]


FINISHED = CHUNK | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}


def not_an_answer(kind, stream):
    if kind == "empty stream":
        return httpx.Response(200, text="")
    if kind == "broken json":
        return httpx.Response(200, text='data: {"id": "x", "choi\n\n' if stream else '{"id": "x", "choi')
    return httpx.Response(200, text="<html>Sign in</html>")


@pytest.mark.parametrize("kind,stream", [
    ("empty stream", True), ("broken json", True), ("broken json", False), ("web page", True), ("web page", False),
])
def test_a_200_that_is_not_an_answer_is_a_502(kind, stream):
    client = TestClient(create_app(upstream(lambda _req: not_an_answer(kind, stream))))
    r = ask(client, stream, temperature=0)
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "upstream_bad_reply"
    assert client.get("/stats").json()["cache"]["entries"] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_a_200_that_is_not_an_answer_is_retried_on_another_replica(stream):
    broken = upstream(lambda _req: not_an_answer("web page", stream))
    router = ReplicaRouter([broken, MockBackend(time_scale=0)], policy="round_robin")
    r = ask(TestClient(create_app(router)), stream)
    assert r.status_code == 200
    assert router.stats()["retries"] == 1


def test_a_stream_that_just_stops_is_reported_and_not_cached():
    client = TestClient(create_app(breaking(CHUNK)))
    text = ask(client, True, temperature=0).text
    assert events_of(text)[-1]["error"]["code"] == "upstream_bad_reply"
    assert "[DONE]" not in text
    assert client.get("/stats").json()["cache"]["entries"] == 0


def test_a_stream_may_leave_out_done_once_it_has_finished():
    text = ask(TestClient(create_app(breaking(CHUNK, FINISHED))), True).text
    assert text.endswith("data: [DONE]\n\n")
    assert not any("error" in e for e in events_of(text))

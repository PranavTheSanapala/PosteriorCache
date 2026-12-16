import asyncio

import httpx

from posteriorcache.gateway.backends import (
    MockBackend,
    OpenAICompatibleBackend,
    approx_tokens,
    prompt_text,
)

BODY = {"model": "m", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 4}


def test_prompt_text_handles_content_parts():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert prompt_text(body) == "user: hi"
    assert approx_tokens("x" * 40) == 10


def test_mock_backend_is_deterministic():
    b = MockBackend(time_scale=0)
    r1 = asyncio.run(b.complete(BODY))
    r2 = asyncio.run(b.complete(BODY))
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]
    assert r1["usage"]["completion_tokens"] == 4
    assert b.calls == 2


def test_openai_backend_posts_to_chat_completions():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": []})

    backend = OpenAICompatibleBackend("http://upstream/v1", api_key="k")
    backend.client = httpx.AsyncClient(
        base_url="http://upstream/v1",
        headers=backend.client.headers,
        transport=httpx.MockTransport(handler),
    )
    assert asyncio.run(backend.complete(BODY)) == {"choices": []}
    assert seen == {"path": "/v1/chat/completions", "auth": "Bearer k"}


def _collect(agen):
    async def run():
        return [c async for c in agen]

    return asyncio.run(run())


def test_mock_stream_rebuilds_to_the_complete_response():
    from posteriorcache.gateway.streaming import StreamAccumulator

    b = MockBackend(time_scale=0)
    full = asyncio.run(b.complete(BODY))
    acc = StreamAccumulator()
    for chunk in _collect(b.stream(BODY)):
        assert chunk["object"] == "chat.completion.chunk"
        acc.add(chunk)
    rebuilt = acc.response()
    assert acc.complete and b.calls == 2
    assert rebuilt["choices"][0]["message"] == full["choices"][0]["message"]
    assert rebuilt["usage"] == full["usage"] and rebuilt["id"] == full["id"]


def test_openai_backend_relays_sse_stream():
    from posteriorcache.gateway.streaming import DONE, sse

    seen = {}
    chunks = [
        {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "hel"}}]},
        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["body"] = json.loads(request.content)
        payload = b": keep-alive\n\n" + b"".join(sse(c) for c in chunks) + DONE
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    backend = OpenAICompatibleBackend("http://upstream/v1")
    backend.client = httpx.AsyncClient(
        base_url="http://upstream/v1", transport=httpx.MockTransport(handler)
    )
    assert _collect(backend.stream(BODY)) == chunks
    assert seen["body"]["stream"] is True
    assert seen["body"]["stream_options"] == {"include_usage": True}

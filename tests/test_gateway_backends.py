import asyncio

import httpx

from posteriorcache.gateway.backends import (
    MockBackend,
    OpenAICompatibleBackend,
    approx_tokens,
    prompt_text,
    prompt_tokens,
)

BODY = {"model": "m", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 4}


def test_prompt_text_handles_content_parts():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert prompt_text(body) == "user: hi"
    assert approx_tokens("x" * 40) == 10


def test_prompt_tokens_counts_tool_definitions():
    plain = {"messages": [{"role": "user", "content": "x" * 400}]}
    assert prompt_tokens(plain) == approx_tokens(prompt_text(plain)) == 101
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    with_tools = {**plain, "tools": [tool] * 4}
    assert prompt_tokens(with_tools) > prompt_tokens(plain) + 4 * 10
    reordered = {**plain, "tools": [{"function": tool["function"], "type": "function"}] * 4}
    assert prompt_tokens(reordered) == prompt_tokens(with_tools)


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


def test_prefix_blocks_are_chained():
    from posteriorcache.gateway.backends import prefix_blocks

    a = prefix_blocks("x" * 64 + "a" * 64)
    b = prefix_blocks("x" * 64 + "b" * 64)
    assert len(a) == 2 and a[0] == b[0] and a[1] != b[1]
    assert prefix_blocks("short") == []


def test_mock_prefix_cache_skips_prefill_for_shared_prefix():
    system = {"role": "system", "content": "You are a helpful assistant. " * 40}

    def body(q):
        return {"messages": [system, {"role": "user", "content": q}], "max_tokens": 1}

    b = MockBackend(time_scale=0, prefix_cache_blocks=1000)
    asyncio.run(b.complete(body("first question")))
    first = b.prompt_tokens_processed
    asyncio.run(b.complete(body("second question")))
    assert b.prefix_tokens_reused > 0.8 * first
    assert b.prompt_tokens_processed - first < 0.2 * first


def test_mock_prefix_cache_is_bounded_lru():
    b = MockBackend(time_scale=0, prefix_cache_blocks=4)
    for i in range(3):
        asyncio.run(b.complete({"messages": [{"role": "user", "content": str(i) * 400}]}))
    assert len(b._blocks) == 4
    no_cache = MockBackend(time_scale=0)
    asyncio.run(no_cache.complete(BODY))
    asyncio.run(no_cache.complete(BODY))
    assert no_cache.prefix_tokens_reused == 0

"""``POST /v1/completions`` through the whole gateway."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from settling import settle
from test_gateway_batches import run_batch
from test_gateway_completions import ASK, LOGPROBS, REPLY, Upstream, backend_for

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.cascade import CascadeBackend
from posteriorcache.gateway.scheduler import DeadlineScheduler
from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.tenants import TenantLimiter

URL = "/v1/completions"


def client_for(backend=None, **options):
    backend = backend or MockBackend(time_scale=0)
    return TestClient(create_app(backend, **options)), backend


def events(reply):
    lines = [line[6:] for line in reply.text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


def test_reply_is_cached_and_shared_with_streams():
    upstream = Upstream()
    client, _ = client_for(backend_for(upstream))
    first = client.post(URL, json=ASK)
    assert first.headers["X-PosteriorCache"] == "miss"
    data = first.json()
    assert data["object"] == "text_completion"
    assert data["choices"] == REPLY["choices"]
    assert data["choices"][0]["logprobs"] == LOGPROBS
    again = client.post(URL, json={**ASK, "stream": True})
    assert again.headers["X-PosteriorCache"] == "hit"
    chunks = events(again)
    assert "".join(c["choices"][0]["text"] for c in chunks) == "def add"
    assert all(c["choices"] for c in chunks)  # no usage chunk unless asked for
    assert upstream.seen == [("/v1/completions", ASK)]
    assert client.get("/stats").json()["gateway"]["requests_by_api"]["completions"] == 2


def test_streamed_miss_fills_the_cache():
    upstream = Upstream()
    client, _ = client_for(backend_for(upstream))
    ask = {**ASK, "stream": True, "stream_options": {"include_usage": True}}
    chunks = events(client.post(URL, json=ask))
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] == 2
    plain = client.post(URL, json=ASK)
    assert plain.headers["X-PosteriorCache"] == "hit"
    assert plain.json()["choices"][0]["text"] == "def add"
    assert len(upstream.seen) == 1


def test_each_prompt_of_a_list_is_cached_on_its_own():
    client, backend = client_for()
    one = client.post(URL, json={**ASK, "prompt": "b"}).json()
    both = client.post(URL, json={**ASK, "prompt": ["a", "b", [1, 2]]})
    assert both.headers["X-PosteriorCache"] == "partial"
    assert backend.calls == 3
    data = both.json()
    assert [c["index"] for c in data["choices"]] == [0, 1, 2]
    assert data["choices"][1]["text"] == one["choices"][0]["text"]
    assert len({c["text"] for c in data["choices"]}) == 3
    usage = data["usage"]["posteriorcache"]
    assert usage["source"] == "partial"
    assert usage["saved_tokens"] == one["usage"]["total_tokens"]
    assert both.headers["X-PosteriorCache-Saved-Tokens"] == str(usage["saved_tokens"])
    again = client.post(URL, json={**ASK, "prompt": ["a", "b"]})
    assert again.headers["X-PosteriorCache"] == "hit" and "Age" in again.headers


def test_several_answers_per_prompt_are_numbered_like_openai():
    client, _ = client_for()
    data = client.post(URL, json={**ASK, "prompt": ["a", "b"], "n": 2}).json()
    assert [c["index"] for c in data["choices"]] == [0, 1, 2, 3]


def test_a_long_list_does_not_shed_itself_and_counts_as_one_request():
    scheduler = DeadlineScheduler(2, max_queue=1)
    client, _ = client_for(scheduler=scheduler, tenants=TenantLimiter(rps=0.001, burst=1))
    ask = {**ASK, "prompt": [f"p{i}" for i in range(20)]}
    assert len(client.post(URL, json=ask).json()["choices"]) == 20
    assert client.post(URL, json=ask).status_code == 429  # the second request


def test_identical_prompts_in_flight_share_a_call():
    class Gated(MockBackend):
        def __init__(self):
            super().__init__(time_scale=0)
            self.gate = asyncio.Event()

        async def complete(self, body):
            await self.gate.wait()
            return await super().complete(body)

    async def run():
        backend = Gated()
        transport = httpx.ASGITransport(app=create_app(backend))
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
            calls = [asyncio.create_task(c.post(URL, json=ASK)) for _ in range(3)]
            await settle()
            backend.gate.set()
            return backend, await asyncio.gather(*calls)

    backend, replies = asyncio.run(run())
    assert backend.calls == 1
    assert sorted(r.headers["X-PosteriorCache"] for r in replies) == ["coalesced", "coalesced", "miss"]


def test_similar_code_is_never_answered_from_the_semantic_cache():
    client, backend = client_for(semantic=SemanticCache(threshold=0.1))
    client.post(URL, json={**ASK, "prompt": "def add(first, second):"})
    near = client.post(URL, json={**ASK, "prompt": "def sub(first, second):"})
    assert near.headers["X-PosteriorCache"] == "miss" and backend.calls == 2


def test_a_chat_request_cannot_carry_a_raw_prompt():
    client, _ = client_for()
    body = {"model": "m", "messages": [], "posteriorcache_prompt": "x"}
    assert client.post("/v1/chat/completions", json=body).status_code == 400
    assert client.post(URL, json={**ASK, "posteriorcache_prompt": "x"}).status_code == 400


@pytest.mark.parametrize("change", [{"prompt": None}, {"prompt": ["a", "b"], "stream": True}, {"logprobs": "x"}])
def test_bad_requests_are_400(change):
    client, backend = client_for()
    reply = client.post(URL, json={**ASK, **change})
    assert reply.status_code == 400 and reply.json()["error"]["message"]
    assert backend.calls == 0


@pytest.mark.parametrize("change", [{}, {"stream": True}, {"prompt": ["a", "b"]}])
def test_the_model_servers_refusal_reaches_the_client(change):
    def refuse(request):
        return httpx.Response(400, json={"error": {"message": "prompt too long", "code": 400}})

    client, _ = client_for(backend_for(refuse))
    reply = client.post(URL, json={**ASK, **change})
    assert reply.status_code == 400
    assert reply.json()["error"]["message"] == "prompt too long"


def test_a_stream_that_breaks_ends_with_an_error_event():
    def break_off(request):
        start = {**REPLY, "choices": [{"index": 0, "text": "def", "finish_reason": None}]}
        parts = [start, {"error": {"message": "out of memory"}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(p)}\n\n" for p in parts))

    client, _ = client_for(backend_for(break_off))
    reply = client.post(URL, json={**ASK, "stream": True})
    last = [line for line in reply.text.splitlines() if line.startswith("data: ")][-1]
    assert json.loads(last[6:])["error"]["message"] == "out of memory"


@pytest.mark.parametrize("good, calls", [(1.0, 0), (0.0, 1)])
def test_the_cascade_judges_completions(good, calls):
    small, large = MockBackend(time_scale=0, quality=lambda _: good), MockBackend(time_scale=0)
    client, _ = client_for(CascadeBackend(small, large, policy="cascade", time_large=0))
    reply = client.post(URL, json={**ASK, "model": "auto"}).json()
    assert large.calls == calls
    assert reply["choices"][0]["logprobs"] is None  # the client did not ask


def test_the_cascade_reads_an_echoed_prompt():
    """The first token of an echoed prompt has no logprob."""
    client, _ = client_for(CascadeBackend(backend_for(Upstream()), MockBackend(time_scale=0), policy="cascade"))
    reply = client.post(URL, json={**ASK, "model": "auto", "echo": True, "logprobs": 1})
    assert reply.json()["choices"][0]["text"] == "def add"


def test_batches_of_completions():
    backend = MockBackend(time_scale=0)
    lines = [json.dumps({"custom_id": c, "method": "POST", "url": URL, "body": {**ASK, "prompt": c}}) for c in "ab"]
    batch, out, errors = asyncio.run(
        run_batch(create_app(backend), "\n".join(lines).encode(), spec={"endpoint": URL})
    )
    assert batch["status"] == "completed" and errors == []
    assert [r["response"]["body"]["object"] for r in out] == ["text_completion"] * 2


def test_openai_sdk_reads_replies_and_streams():
    openai = pytest.importorskip("openai")

    async def run():
        app = create_app(backend_for(Upstream()))
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
        client = openai.AsyncOpenAI(api_key="k", base_url="http://gw/v1", http_client=http)
        reply = await client.completions.create(**ASK, suffix="\n", logprobs=2)
        assert reply.choices[0].logprobs.text_offset == [0, 3]
        stream = await client.completions.create(**ASK, stream=True)
        return reply.choices[0].text, "".join([c.choices[0].text async for c in stream])

    assert asyncio.run(run()) == ("def add", "def add")

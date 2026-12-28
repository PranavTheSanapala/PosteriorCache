"""Prompt lengths counted by the model server's own tokenizer."""

import asyncio
import functools
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import (
    MockBackend,
    OpenAICompatibleBackend,
    count_prompt,
    prompt_tokens,
)
from softmaxx.gateway.cascade import CascadeBackend
from softmaxx.gateway.completions import PROMPT_FIELD
from softmaxx.gateway.router import ReplicaRouter

CHAT = {"model": "m", "messages": [{"role": "user", "content": "Name three primary colors."}]}


def runs_async(test):
    return functools.wraps(test)(lambda *args, **kwargs: asyncio.run(test(*args, **kwargs)))


class Server:
    """The part of vLLM that counts tokens."""

    def __init__(self, reply=None, base_url="http://up/v1/"):
        self.asked = []
        self.reply = reply or (lambda request: httpx.Response(200, json={"count": 13, "tokens": []}))
        self.backend = OpenAICompatibleBackend(base_url)
        self.backend.client = httpx.AsyncClient(
            transport=httpx.MockTransport(self.handle), base_url=base_url
        )

    def handle(self, request):
        self.asked.append((str(request.url), json.loads(request.content)))
        return self.reply(request)


def answer(status, body=None):
    return lambda request: httpx.Response(status, json=body or {"detail": "Not Found"})


@pytest.mark.parametrize("base_url", ["http://up/v1", "http://up/v1/", "http://up"])
@runs_async
async def test_the_server_counts_what_shapes_the_prompt_and_nothing_else(base_url):
    server = Server(base_url=base_url)
    shaped = {**CHAT, "tools": [{"type": "function"}], "chat_template_kwargs": {"enable_thinking": False}}
    assert await count_prompt(server.backend, {**shaped, "temperature": 0, "stream": True}) == (13, True)
    assert server.asked == [("http://up/tokenize", shaped)]


@runs_async
async def test_a_server_without_a_tokenizer_endpoint_is_asked_once():
    server = Server(answer(404))
    for _ in range(3):
        assert await count_prompt(server.backend, CHAT) == (prompt_tokens(CHAT), False)
    assert len(server.asked) == 1


@runs_async
async def test_an_unknown_model_does_not_stop_the_counting_of_others():
    server = Server(answer(404, {"error": {"message": "no such model", "param": "model", "code": 404}}))
    assert (await count_prompt(server.backend, CHAT))[1] is False
    server.reply = answer(200, {"count": 13})
    assert await count_prompt(server.backend, CHAT) == (13, True)


class LlamaCpp(Server):
    """Answers as llama.cpp b12359 did: its ``/tokenize`` reads ``content`` only."""

    def __init__(self, counts_chats=True):
        super().__init__(self.count)
        self.counts_chats = counts_chats

    def count(self, request):
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": body.get("content", "").split()})
        if not self.counts_chats:
            return httpx.Response(404, json={"error": {"code": 404, "message": "File Not Found"}})
        return httpx.Response(200, json={"input_tokens": 13, "object": "response.input_tokens"})


@runs_async
async def test_llama_cpp_counts_chats_and_prompts_elsewhere():
    server = LlamaCpp()
    shaped = {**CHAT, "chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(2):
        assert await count_prompt(server.backend, {**shaped, "temperature": 0}) == (13, True)
    count = ("http://up/v1/chat/completions/input_tokens", shaped)
    assert server.asked == [("http://up/tokenize", shaped), count, count]  # found out once
    assert await count_prompt(server.backend, {"model": "m", PROMPT_FIELD: "the sky is"}) == (3, True)


@runs_async
async def test_an_older_llama_cpp_that_cannot_count_chats_is_left_alone():
    server = LlamaCpp(counts_chats=False)
    for _ in range(3):
        assert await count_prompt(server.backend, CHAT) == (prompt_tokens(CHAT), False)
    assert len(server.asked) == 2


@runs_async
async def test_another_server_at_the_address_of_a_llama_cpp():
    server = LlamaCpp()
    await count_prompt(server.backend, CHAT)
    server.reply = answer(500)
    assert (await count_prompt(server.backend, CHAT))[1] is False
    server.reply = answer(200, {"count": 21})
    assert await count_prompt(server.backend, CHAT) == (21, True)


def refuse(request):
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "reply", [refuse, answer(500), answer(400), answer(200, {"count": "13"}), answer(200, [1])],
    ids=["timeout", "500", "400", "not-a-number", "not-an-object"],
)
@runs_async
async def test_anything_else_falls_back_to_the_estimate(reply):
    server = Server(reply)
    assert await count_prompt(server.backend, CHAT) == (prompt_tokens(CHAT), False)
    server.reply = answer(200, {"count": 13})
    assert await count_prompt(server.backend, CHAT) == (13, True)


@runs_async
async def test_images_are_estimated():
    server = Server()
    image = {"type": "image_url", "image_url": {"url": "https://x/y.png"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [image]}]}
    assert await count_prompt(server.backend, body) == (prompt_tokens(body), False)
    assert server.asked == []


@runs_async
async def test_through_a_router_and_a_cascade():
    first, second = Server(), Server()
    router = ReplicaRouter([first.backend, second.backend])
    assert await count_prompt(router, CHAT) == (13, True)
    assert len(first.asked) + len(second.asked) == 1

    cascade = CascadeBackend(first.backend, second.backend, small_model="s", large_model="l", alias="auto")
    first.asked, second.asked = [], []
    assert await count_prompt(cascade, {**CHAT, "model": "auto"}) == (13, True)
    assert [body["model"] for _, body in second.asked] == ["l"] and first.asked == []
    await count_prompt(cascade, {**CHAT, "model": "s"})
    assert [body["model"] for _, body in first.asked] == ["s"]


@runs_async
async def test_backends_that_cannot_count_are_estimated():
    for backend in (MockBackend(), ReplicaRouter([MockBackend(), MockBackend()]),
                    CascadeBackend(MockBackend(), MockBackend())):
        assert await count_prompt(backend, CHAT) == (prompt_tokens(CHAT), False)


@pytest.mark.parametrize(("reply", "n", "exact"), [
    (answer(200, {"count": 13}), 13, True), (answer(404), prompt_tokens(CHAT), False),
], ids=["exact", "estimate"])
def test_clients_are_told_which_it_is(reply, n, exact):
    client = TestClient(create_app(Server(reply).backend))
    counted = client.post("/v1/messages/count_tokens", json=CHAT)
    assert counted.json() == {"input_tokens": n}
    assert counted.headers["x-softmaxx-token-count"] == ("exact" if exact else "estimate")
    quote = client.post("/v1/chat/completions/quote", json=CHAT).json()
    assert (quote["prompt_tokens"], quote["prompt_tokens_exact"]) == (n, exact)

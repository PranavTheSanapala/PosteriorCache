"""The older Completions API (``/v1/completions``, a raw ``prompt``)."""

import asyncio
import json

import httpx
import pytest

from posteriorcache.gateway.backends import (
    MockBackend,
    OpenAICompatibleBackend,
    prompt_text,
    prompt_tokens,
)
from posteriorcache.gateway.completions import (
    CompletionStream,
    join_replies,
    reply_from_chat,
    reply_to_chat,
    split_prompts,
    to_chat,
    upstream_body,
)
from posteriorcache.gateway.errors import BadRequest
from posteriorcache.gateway.response_cache import request_key
from posteriorcache.gateway.streaming import StreamAccumulator, response_to_chunks

ASK = {"model": "m", "prompt": "def add(a, b):", "max_tokens": 8, "temperature": 0}
LOGPROBS = {
    "tokens": ["def", " add"],
    "token_logprobs": [None, -0.25],
    "top_logprobs": [None, {" add": -0.25, " sub": -1.5}],
    "text_offset": [0, 3],
}
REPLY = {
    "id": "cmpl-1", "object": "text_completion", "created": 5, "model": "m", "system_fingerprint": "fp",
    "choices": [
        {"index": 0, "text": "def add", "logprobs": LOGPROBS, "finish_reason": "stop", "stop_reason": 42}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize("prompt, expected", [
    ("a", ["a"]), ("", [""]), ([1, 2], [[1, 2]]), (["a"], ["a"]), (["a", "b"], ["a", "b"]),
    ([[1], [2, 3]], [[1], [2, 3]]),
])
def test_split_prompts(prompt, expected):
    assert split_prompts({"prompt": prompt}) == expected


@pytest.mark.parametrize("prompt", [None, [], 3, {"a": 1}, ["a", 1], [[]], [True], ["a"] * 2049])
def test_split_prompts_refuses_what_is_not_a_prompt(prompt):
    with pytest.raises(BadRequest):
        split_prompts({"prompt": prompt})


@pytest.mark.parametrize("logprobs", [0, 1, 5])
def test_the_model_server_gets_the_request_the_client_sent(logprobs):
    ask = {**ASK, "suffix": "\n", "echo": True, "best_of": 2, "logprobs": logprobs}
    assert upstream_body(to_chat(ask, ask["prompt"])) == ask


def test_logprobs_flag_and_nonsense():
    assert "logprobs" not in upstream_body(to_chat({**ASK, "logprobs": None}, "p"))
    # what the model cascade adds to judge a reply
    assert upstream_body({**to_chat(ASK, "p"), "logprobs": True})["logprobs"] == 1
    with pytest.raises(BadRequest):
        to_chat({**ASK, "logprobs": "five"}, "p")


def test_a_raw_prompt_never_shares_a_key_with_a_chat():
    chat = {"model": "m", "messages": [], "max_tokens": 8, "temperature": 0}
    keys = {request_key(chat), request_key(to_chat(ASK, "1 2")), request_key(to_chat(ASK, [1, 2]))}
    assert len(keys) == 3


def test_prompt_size_and_text():
    assert prompt_text(to_chat(ASK, "abc")) == "abc"  # no role in front of it
    assert prompt_tokens(to_chat(ASK, [5, 6, 7])) == 3


def test_reply_survives_the_chat_shape():
    assert reply_from_chat(reply_to_chat(REPLY)) == REPLY


def test_reply_survives_streaming():
    """Cached as a chat reply, replayed as chunks, read by a completions client."""
    stream = CompletionStream()
    sent = [stream.feed(c) for c in response_to_chunks(reply_to_chat(REPLY))]
    sent = [c for c in sent if c is not None]
    assert all(c["object"] == "text_completion" for c in sent)
    assert "".join(ch["text"] for c in sent for ch in c["choices"]) == "def add"
    lps = [ch["logprobs"] for c in sent for ch in c["choices"] if ch["logprobs"]]
    assert [t for lp in lps for t in lp["tokens"]] == LOGPROBS["tokens"]
    assert [o for lp in lps for o in lp["text_offset"]] == LOGPROBS["text_offset"]
    last = [c for c in sent if c["choices"]][-1]["choices"][0]
    assert (last["finish_reason"], last["stop_reason"]) == ("stop", 42)


def test_missing_offsets_are_counted_across_chunks():
    stream = CompletionStream()

    def feed(token, index=0):
        lp = {"content": [{"token": token, "logprob": -0.1}]}
        chunk = {"choices": [{"index": index, "delta": {"content": token}, "logprobs": lp}]}
        return stream.feed(chunk)["choices"][0]["logprobs"]

    assert feed("red")["text_offset"] == [0]
    assert feed("blue", index=1)["text_offset"] == [0]
    second = feed(" ink")
    assert second["text_offset"] == [3]
    assert second["top_logprobs"] is None


def test_join_replies_numbers_answers_and_sums_usage():
    def reply(source, n):
        usage = {"total_tokens": n, "posteriorcache": {"source": source, "saved_tokens": n}}
        return {"id": source, "choices": [{"index": 0, "text": "a"}, {"index": 1, "text": "b"}], "usage": usage}

    out = join_replies([reply("hit", 3), reply("miss", 4)], 2)
    assert [c["index"] for c in out["choices"]] == [0, 1, 2, 3]
    assert out["usage"] == {"total_tokens": 7, "posteriorcache": {"source": "partial", "saved_tokens": 7}}


class Upstream:
    """A model server that only serves ``/completions``."""

    def __init__(self):
        self.seen = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.seen.append((request.url.path, body))
        if not body.get("stream"):
            return httpx.Response(200, json=REPLY)
        pieces = [("def", None), (" add", None), ("", "stop")]
        chunks = [
            {**REPLY, "usage": None, "choices": [{"index": 0, "text": t, "logprobs": None, "finish_reason": f}]}
            for t, f in pieces
        ]
        chunks.append({**REPLY, "choices": []})
        text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


def backend_for(upstream):
    backend = OpenAICompatibleBackend("http://model/v1")
    backend.client = httpx.AsyncClient(base_url="http://model/v1", transport=httpx.MockTransport(upstream))
    return backend


def test_backend_calls_the_completions_endpoint():
    upstream = Upstream()
    backend = backend_for(upstream)
    reply = asyncio.run(backend.complete(to_chat(ASK, ASK["prompt"])))
    assert upstream.seen == [("/v1/completions", ASK)]
    assert reply["choices"][0]["message"]["content"] == "def add"


def test_backend_streams_the_completions_endpoint():
    upstream = Upstream()

    async def run():
        acc = StreamAccumulator()
        async for chunk in backend_for(upstream).stream(to_chat(ASK, ASK["prompt"])):
            acc.add(chunk)
        return acc

    acc = asyncio.run(run())
    path, body = upstream.seen[0]
    assert path == "/v1/completions" and "messages" not in body
    assert body["stream_options"] == {"include_usage": True}
    assert acc.complete and acc.generated_text() == "def add"
    assert acc.usage == REPLY["usage"]


def test_mock_backend_echoes():
    reply = asyncio.run(MockBackend(time_scale=0).complete(to_chat({**ASK, "echo": True}, "abc")))
    assert reply["choices"][0]["message"]["content"].startswith("abcmock reply")

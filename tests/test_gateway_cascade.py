import asyncio

import pytest
from cascades import cascade_with_bar

from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.cascade import (
    current_category,
    default_accept,
    mean_logprob,
)


def body(q: str, model: str = "auto") -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": q}],
        "max_tokens": 4,
        "temperature": 0,
    }


def run(cascade, bodies, category="default"):
    async def go():
        current_category.set(category)
        return [await cascade.complete(b) for b in bodies]

    return asyncio.run(go())


def pair(small_quality: float):
    small = MockBackend(time_scale=0, quality=lambda _p: small_quality)
    large = MockBackend(time_scale=0)
    return small, large


def test_mock_logprobs_follow_quality():
    good = asyncio.run(MockBackend(time_scale=0).complete({**body("x"), "logprobs": True}))
    assert mean_logprob(good) == pytest.approx(-0.05)
    bad = MockBackend(time_scale=0, quality=lambda _p: 0.0)
    reply = asyncio.run(bad.complete({**body("x"), "logprobs": True}))
    assert mean_logprob(reply) == pytest.approx(-2.5)
    assert "logprobs" not in asyncio.run(bad.complete(body("x")))["choices"][0]


def test_default_accept_rules():
    ok = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    assert default_accept(ok)
    assert not default_accept({"choices": []})
    assert not default_accept({"choices": [{"message": {"content": "hi"}, "finish_reason": "length"}]})
    assert not default_accept({"choices": [{"message": {"content": " "}, "finish_reason": "stop"}]})
    unsure = {"choices": [{**ok["choices"][0], "logprobs": {"content": [{"logprob": -3.0}]}}]}
    assert not default_accept(unsure, min_logprob=-1.0)
    assert default_accept(unsure)  # without a bar, logprobs decide nothing


def test_rejects_bad_config():
    small, large = pair(1.0)
    with pytest.raises(ValueError):
        cascade_with_bar(small, large, policy="random")
    with pytest.raises(ValueError):
        cascade_with_bar(small, large, cost_ratio=1.5)


def test_good_small_model_answers_everything():
    small, large = pair(1.0)
    c = cascade_with_bar(small, large, small_model="s", large_model="l")
    replies = run(c, [body(f"q{i}") for i in range(20)])
    assert large.calls == 0 and small.calls == 20
    assert all(r["model"] == "s" for r in replies)
    assert "logprobs" not in replies[0]["choices"][0]  # client did not ask for them
    assert c.cascade_stats()["acceptance"]["default"] > 0.9


def test_posterior_stops_trying_a_useless_small_model():
    small, large = pair(0.0)
    c = cascade_with_bar(small, large, cost_ratio=0.2)
    run(c, [body(f"q{i}") for i in range(200)])
    st = c.cascade_stats()
    assert large.calls == 200
    assert st["small_tried"] < 40  # explores a little, then goes straight to large
    assert st["direct_large"] > 160
    # the always-try cascade wastes a small call on every request
    small2, large2 = pair(0.0)
    run(cascade_with_bar(small2, large2, policy="cascade"), [body(f"q{i}") for i in range(200)])
    assert small2.calls == 200


def test_posteriors_are_per_category():
    small = MockBackend(time_scale=0, quality=lambda p: 1.0 if "easy" in p else 0.0)
    large = MockBackend(time_scale=0)
    c = cascade_with_bar(small, large, cost_ratio=0.2)
    run(c, [body(f"easy {i}") for i in range(100)], category="faq")
    run(c, [body(f"hard {i}") for i in range(100)], category="code")
    acc = c.cascade_stats()["acceptance"]
    assert acc["faq"] > 0.9 and acc["code"] < 0.2
    assert large.calls < 130


def test_named_models_pass_through():
    small, large = pair(1.0)
    c = cascade_with_bar(small, large, small_model="s", large_model="l")
    run(c, [body("a", model="l"), body("b", model="s"), body("c", model="gpt-x")])
    assert small.calls == 1 and large.calls == 2
    assert c.counts["passthrough"] == 3


def test_baseline_policies():
    small, large = pair(0.0)
    run(cascade_with_bar(small, large, policy="large"), [body("a"), body("b")])
    assert small.calls == 0 and large.calls == 2
    small, large = pair(0.0)
    run(cascade_with_bar(small, large, policy="small"), [body("a"), body("b")])
    assert small.calls == 2 and large.calls == 0


def test_relative_cost_counts_small_tokens_cheaply():
    small, large = pair(1.0)
    c = cascade_with_bar(small, large, cost_ratio=0.1)
    run(c, [body("q")])
    assert c.relative_cost() == pytest.approx(0.1 * c.small_tokens)


def test_stream_replays_accepted_small_reply_or_relays_large():
    async def collect(c, b):
        return [chunk async for chunk in c.stream({**b, "stream": True})]

    small, large = pair(1.0)
    c = cascade_with_bar(small, large)
    chunks = asyncio.run(collect(c, body("q")))
    assert chunks and small.calls == 1 and large.calls == 0
    small, large = pair(0.0)
    c = cascade_with_bar(small, large, policy="cascade")
    chunks = asyncio.run(collect(c, body("q")))
    assert chunks and small.calls == 1 and large.calls == 1
    assert c.counts["escalated"] == 1
    # Streamed large replies are billed too (from the final usage chunk).
    assert c.large_tokens == chunks[-1]["usage"]["total_tokens"]


def _stream(c, b, category="default"):
    async def go():
        current_category.set(category)
        return [chunk async for chunk in c.stream({**b, "stream": True})]

    return asyncio.run(go())


def _text(chunks):
    return "".join(
        (ch.get("delta") or {}).get("content") or ""
        for c in chunks
        for ch in c.get("choices") or []
    )


def test_early_commit_relays_confident_small_stream():
    small, large = pair(1.0)
    c = cascade_with_bar(small, large, stream_commit_tokens=2)
    b = {**body("q"), "max_tokens": 8}
    chunks = _stream(c, b)
    assert _text(chunks).startswith("mock reply") and large.calls == 0
    assert c.counts["stream_committed"] == 1 and c.counts["small_accepted"] == 1
    # Logprobs were requested upstream for judging but not by the client.
    assert all("logprobs" not in ch for c_ in chunks for ch in c_.get("choices") or [])
    assert c.small_tokens > 0


def test_early_commit_aborts_unsure_small_stream_and_escalates():
    small, large = pair(0.0)
    c = cascade_with_bar(small, large, policy="cascade", stream_commit_tokens=2)
    chunks = _stream(c, {**body("q"), "max_tokens": 64})
    assert small.calls == 1 and large.calls == 1
    assert c.counts["escalated"] == 1 and c.counts["stream_aborted"] == 1
    # Only the large stream reached the client: one role chunk, one finish.
    assert sum(1 for c_ in chunks for ch in c_["choices"] if ch.get("finish_reason")) == 1
    # Cut off after ~2 of 64 output tokens, so few small tokens are billed.
    assert c.small_tokens < approx_tokens_of(body("q")) + 64
    assert c.posteriors["default"].mean < 0.5


def approx_tokens_of(b):
    from softmaxx.gateway.backends import approx_tokens, prompt_text

    return approx_tokens(prompt_text(b))


def test_early_commit_judges_short_replies_whole():
    small, large = pair(1.0)
    c = cascade_with_bar(small, large, stream_commit_tokens=100)
    chunks = _stream(c, body("q"))  # 4 tokens < 100: judged at the end
    assert chunks and large.calls == 0 and c.counts["stream_committed"] == 0
    assert c.counts["small_accepted"] == 1


def test_early_commit_cuts_first_token_latency():
    import time

    from softmaxx.costmodel import CostModel

    async def ttft(c):
        start = time.perf_counter()
        async for chunk in c.stream({**body("q"), "max_tokens": 200, "stream": True}):
            if any((ch.get("delta") or {}).get("content") for ch in chunk.get("choices") or []):
                return time.perf_counter() - start

    def make(n):
        small = MockBackend(CostModel(), time_scale=0.5, quality=lambda _p: 1.0)
        return cascade_with_bar(small, MockBackend(time_scale=0), stream_commit_tokens=n)

    buffered = asyncio.run(ttft(make(0)))
    early = asyncio.run(ttft(make(4)))
    assert early < buffered / 2


def test_rejects_negative_commit_tokens():
    with pytest.raises(ValueError):
        cascade_with_bar(*pair(1.0), stream_commit_tokens=-1)


# -- gateway integration ----------------------------------------------------
from fastapi.testclient import TestClient  # noqa: E402

from softmaxx.gateway.__main__ import build_app, build_parser  # noqa: E402
from softmaxx.gateway.app import create_app  # noqa: E402


def test_gateway_uses_category_header_and_reports_cascade():
    small = MockBackend(time_scale=0, quality=lambda p: 1.0 if "easy" in p else 0.0)
    large = MockBackend(time_scale=0)
    cascade = cascade_with_bar(small, large, cost_ratio=0.2)
    client = TestClient(create_app(cascade))
    for i in range(30):
        client.post("/v1/chat/completions", json=body(f"easy {i}"),
                    headers={"X-Softmaxx-Category": "faq"})
        client.post("/v1/chat/completions", json=body(f"hard {i}"),
                    headers={"X-Softmaxx-Category": "code"})
    st = client.get("/stats").json()["cascade"]
    assert st["acceptance"]["faq"] > 0.8 and st["acceptance"]["code"] < 0.3
    assert st["small_accepted"] == 30
    text = client.get("/metrics").text
    assert 'softmaxx_cascade_total{route="small_accepted"} 30' in text
    assert 'softmaxx_cascade_acceptance{category="faq"}' in text
    # a repeat is a cache hit: no model is called again
    before = small.calls + large.calls
    r = client.post("/v1/chat/completions", json=body("easy 0"),
                    headers={"X-Softmaxx-Category": "faq"})
    assert r.headers["x-softmaxx"] == "hit" and small.calls + large.calls == before


def test_cli_builds_mock_cascade():
    app = build_app(build_parser().parse_args(
        ["--cascade-small", "mock", "--cascade-min-logprob", "-1", "--mock-time-scale", "0", "--cascade-cost-ratio", "0.2"]
    ))
    client = TestClient(app)
    r = client.post("/v1/chat/completions", json=body("hello"))
    assert r.status_code == 200
    st = client.get("/stats").json()["cascade"]
    assert st["requests"] == 1 and st["cost_ratio"] == 0.2
    assert "cascade" not in TestClient(build_app(build_parser().parse_args([]))).get("/stats").json()


def test_cli_early_commit_streams_through_gateway():
    app = build_app(build_parser().parse_args([
        "--cascade-small", "mock", "--cascade-min-logprob", "-1", "--mock-time-scale", "0",
        "--mock-small-quality", "1.0", "--cascade-stream-commit", "2",
        # Always try the small model: the default posterior policy draws from an
        # unseeded Beta(1, 1) and skips it ~10% of the time on a first request.
        "--cascade-policy", "cascade",
    ]))
    client = TestClient(app)
    r = client.post("/v1/chat/completions", json={**body("hi"), "max_tokens": 16, "stream": True})
    assert r.status_code == 200 and '"content":" reply"' in r.text and r.text.rstrip().endswith("[DONE]")
    st = client.get("/stats").json()["cascade"]
    assert st["stream_commit_tokens"] == 2 and st["stream_committed"] == 1
    assert 'softmaxx_cascade_stream_total{outcome="committed"} 1' in client.get("/metrics").text


def test_cascade_passes_embeddings_to_a_tier_not_through_the_cascade():
    small, large = pair(0.9)
    c = cascade_with_bar(small, large, small_model="s", large_model="L", alias="auto")
    asyncio.run(c.embed({"model": "auto", "input": ["a", "b"]}))
    asyncio.run(c.embed({"model": "s", "input": ["a"]}))
    asyncio.run(c.embed({"model": "text-embedding-3-small", "input": ["a"]}))
    assert large.embed_calls == 2 and small.embed_calls == 1
    stats = c.cascade_stats()
    assert stats["embed_large"] == 2 and stats["embed_small"] == 1
    assert stats["requests"] == 0  # embeddings are not cascade decisions


def test_cascade_has_no_embed_when_no_tier_serves_it():
    class ChatOnly:
        async def complete(self, body):
            raise AssertionError

    c = cascade_with_bar(ChatOnly(), ChatOnly())
    assert not hasattr(c, "embed")
    small, large = pair(0.9)
    only_small = cascade_with_bar(small, ChatOnly())
    asyncio.run(only_small.embed({"model": "x", "input": "a"}))
    assert small.embed_calls == 1


def mixed_pair(unsure_every: int):
    """A small model that is unsure (-2.5) of one question in ``unsure_every``."""
    def quality(prompt: str) -> float:
        return 0.0 if int(prompt.split("q")[-1]) % unsure_every == 0 else 1.0

    return MockBackend(time_scale=0, quality=quality), MockBackend(time_scale=0)


@pytest.mark.parametrize("commit", [0, 2])
def test_stats_show_how_sure_the_small_model_usually_is(commit):
    c = cascade_with_bar(*mixed_pair(5), policy="cascade", stream_commit_tokens=commit)
    assert c.cascade_stats()["small_logprob"] is None
    for i in range(20):
        _stream(c, {**body(f"q{i}"), "stream": True})
    stats = c.cascade_stats()
    assert stats["small_logprob"]["p10"] == pytest.approx(-2.5)
    assert stats["small_logprob"]["p30"] == pytest.approx(-0.05)
    assert stats["min_logprob"] == -1.0 and stats["escalated"] == 4


@pytest.mark.parametrize("bar, warned", [(-3.0, 1), (-1.0, 0)])
def test_warns_once_about_a_bar_that_stops_nothing(bar, warned, caplog):
    c = cascade_with_bar(*mixed_pair(5), policy="cascade", min_logprob=bar)
    run(c, [body(f"q{i}") for i in range(450)])
    found = [r for r in caplog.records if "--cascade-min-logprob" in r.getMessage()]
    assert len(found) == warned
    if warned:
        assert "lowest was -2.500" in found[0].getMessage()


def test_model_servers_behind_a_cascade_are_reported():
    """A server that is down must show up, on the dashboard too, which reads /stats."""
    app = build_app(build_parser().parse_args([
        "--mock-replicas", "2", "--mock-time-scale", "0", "--cascade-small", "mock",
        "--cascade-small-model", "small", "--cascade-large-model", "large",
    ]))
    client = TestClient(app)
    for q in ("one", "two"):
        assert client.post("/v1/chat/completions", json=body(q, "large")).status_code == 200
    replicas = client.get("/stats").json()["router"]["replicas"]
    assert len(replicas) == 2 and sum(r["requests"] for r in replicas) == 2
    assert "softmaxx_router_retries_total 0" in client.get("/metrics").text

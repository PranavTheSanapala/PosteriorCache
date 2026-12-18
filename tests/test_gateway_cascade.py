import asyncio

import pytest

from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.cascade import (
    CascadeBackend,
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
    assert not default_accept(unsure)


def test_rejects_bad_config():
    small, large = pair(1.0)
    with pytest.raises(ValueError):
        CascadeBackend(small, large, policy="random")
    with pytest.raises(ValueError):
        CascadeBackend(small, large, cost_ratio=1.5)


def test_good_small_model_answers_everything():
    small, large = pair(1.0)
    c = CascadeBackend(small, large, small_model="s", large_model="l")
    replies = run(c, [body(f"q{i}") for i in range(20)])
    assert large.calls == 0 and small.calls == 20
    assert all(r["model"] == "s" for r in replies)
    assert "logprobs" not in replies[0]["choices"][0]  # client did not ask for them
    assert c.cascade_stats()["acceptance"]["default"] > 0.9


def test_posterior_stops_trying_a_useless_small_model():
    small, large = pair(0.0)
    c = CascadeBackend(small, large, cost_ratio=0.2)
    run(c, [body(f"q{i}") for i in range(200)])
    st = c.cascade_stats()
    assert large.calls == 200
    assert st["small_tried"] < 40  # explores a little, then goes straight to large
    assert st["direct_large"] > 160
    # the always-try cascade wastes a small call on every request
    small2, large2 = pair(0.0)
    run(CascadeBackend(small2, large2, policy="cascade"), [body(f"q{i}") for i in range(200)])
    assert small2.calls == 200


def test_posteriors_are_per_category():
    small = MockBackend(time_scale=0, quality=lambda p: 1.0 if "easy" in p else 0.0)
    large = MockBackend(time_scale=0)
    c = CascadeBackend(small, large, cost_ratio=0.2)
    run(c, [body(f"easy {i}") for i in range(100)], category="faq")
    run(c, [body(f"hard {i}") for i in range(100)], category="code")
    acc = c.cascade_stats()["acceptance"]
    assert acc["faq"] > 0.9 and acc["code"] < 0.2
    assert large.calls < 130


def test_named_models_pass_through():
    small, large = pair(1.0)
    c = CascadeBackend(small, large, small_model="s", large_model="l")
    run(c, [body("a", model="l"), body("b", model="s"), body("c", model="gpt-x")])
    assert small.calls == 1 and large.calls == 2
    assert c.counts["passthrough"] == 3


def test_baseline_policies():
    small, large = pair(0.0)
    run(CascadeBackend(small, large, policy="large"), [body("a"), body("b")])
    assert small.calls == 0 and large.calls == 2
    small, large = pair(0.0)
    run(CascadeBackend(small, large, policy="small"), [body("a"), body("b")])
    assert small.calls == 2 and large.calls == 0


def test_relative_cost_counts_small_tokens_cheaply():
    small, large = pair(1.0)
    c = CascadeBackend(small, large, cost_ratio=0.1)
    run(c, [body("q")])
    assert c.relative_cost() == pytest.approx(0.1 * c.small_tokens)


def test_stream_replays_accepted_small_reply_or_relays_large():
    async def collect(c, b):
        return [chunk async for chunk in c.stream({**b, "stream": True})]

    small, large = pair(1.0)
    c = CascadeBackend(small, large)
    chunks = asyncio.run(collect(c, body("q")))
    assert chunks and small.calls == 1 and large.calls == 0
    small, large = pair(0.0)
    c = CascadeBackend(small, large, policy="cascade")
    chunks = asyncio.run(collect(c, body("q")))
    assert chunks and small.calls == 1 and large.calls == 1
    assert c.counts["escalated"] == 1


# -- gateway integration ----------------------------------------------------
from fastapi.testclient import TestClient  # noqa: E402

from posteriorcache.gateway.__main__ import build_app, build_parser  # noqa: E402
from posteriorcache.gateway.app import create_app  # noqa: E402


def test_gateway_uses_category_header_and_reports_cascade():
    small = MockBackend(time_scale=0, quality=lambda p: 1.0 if "easy" in p else 0.0)
    large = MockBackend(time_scale=0)
    cascade = CascadeBackend(small, large, cost_ratio=0.2)
    client = TestClient(create_app(cascade))
    for i in range(30):
        client.post("/v1/chat/completions", json=body(f"easy {i}"),
                    headers={"X-PosteriorCache-Category": "faq"})
        client.post("/v1/chat/completions", json=body(f"hard {i}"),
                    headers={"X-PosteriorCache-Category": "code"})
    st = client.get("/stats").json()["cascade"]
    assert st["acceptance"]["faq"] > 0.8 and st["acceptance"]["code"] < 0.3
    assert st["small_accepted"] == 30
    text = client.get("/metrics").text
    assert 'posteriorcache_cascade_total{route="small_accepted"} 30' in text
    assert 'posteriorcache_cascade_acceptance{category="faq"}' in text
    # a repeat is a cache hit: no model is called again
    before = small.calls + large.calls
    r = client.post("/v1/chat/completions", json=body("easy 0"),
                    headers={"X-PosteriorCache-Category": "faq"})
    assert r.headers["x-posteriorcache"] == "hit" and small.calls + large.calls == before


def test_cli_builds_mock_cascade():
    app = build_app(build_parser().parse_args(
        ["--cascade-small", "mock", "--mock-time-scale", "0", "--cascade-cost-ratio", "0.2"]
    ))
    client = TestClient(app)
    r = client.post("/v1/chat/completions", json=body("hello"))
    assert r.status_code == 200
    st = client.get("/stats").json()["cascade"]
    assert st["requests"] == 1 and st["cost_ratio"] == 0.2
    assert "cascade" not in TestClient(build_app(build_parser().parse_args([]))).get("/stats").json()

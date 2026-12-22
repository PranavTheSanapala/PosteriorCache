import json

from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache


def body(text="hi", **extra):
    return {"model": "m", "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": text}], **extra}


def stream_usage(client, payload) -> tuple[str, dict]:
    with client.stream("POST", "/v1/chat/completions", json={**payload, "stream": True}) as r:
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: {")]
        outcome = r.headers["x-posteriorcache"]
    chunks = [json.loads(ln[len("data: "):]) for ln in lines]
    return outcome, next(c["usage"] for c in chunks if c.get("usage"))


def test_hit_bills_nothing_and_cache_keeps_original_usage():
    cache = ResponseCache()
    client = TestClient(create_app(MockBackend(time_scale=0), cache, dollars_per_mtok=1.0))
    miss = client.post("/v1/chat/completions", json=body())
    hit = client.post("/v1/chat/completions", json=body())
    mu, hu = miss.json()["usage"], hit.json()["usage"]
    assert mu["posteriorcache"]["billed_tokens"] == mu["total_tokens"]
    assert "prompt_tokens_details" not in mu
    assert hu["prompt_tokens_details"]["cached_tokens"] == hu["prompt_tokens"]
    assert hu["posteriorcache"] == {
        "source": "hit", "billed_tokens": 0, "saved_tokens": hu["total_tokens"],
        "billed_dollars": 0.0, "saved_dollars": hu["total_tokens"] / 1e6,
    }
    assert hit.headers["x-posteriorcache-billed-tokens"] == "0"
    assert int(hit.headers["x-posteriorcache-saved-tokens"]) == hu["total_tokens"]
    assert miss.headers["x-posteriorcache-saved-tokens"] == "0"
    # The stored entry is the backend's response, not the rewritten one.
    ((_, stored, _, _),) = cache._entries.values()
    assert "posteriorcache" not in stored["usage"]


def test_streamed_hit_reports_cached_usage():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    outcome, usage = stream_usage(client, body("stream me"))
    assert outcome == "miss" and usage["posteriorcache"]["saved_tokens"] == 0
    outcome, usage = stream_usage(client, body("stream me"))
    assert outcome == "hit"
    assert usage["posteriorcache"]["billed_tokens"] == 0
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
    # A third (plain) request still hits an entry without the extension baked in.
    third = client.post("/v1/chat/completions", json=body("stream me")).json()["usage"]
    assert third["posteriorcache"]["source"] == "hit"


def test_anthropic_hit_reports_cache_read_tokens():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    first = client.post("/v1/messages", json=body()).json()["usage"]
    again = client.post("/v1/messages", json=body()).json()["usage"]
    assert first["cache_read_input_tokens"] == 0 and first["input_tokens"] > 0
    assert again["input_tokens"] == 0
    assert again["cache_read_input_tokens"] == first["input_tokens"]
    assert again["output_tokens"] == first["output_tokens"]


def test_raw_usage_replays_original():
    client = TestClient(create_app(MockBackend(time_scale=0), honest_usage=False))
    miss = client.post("/v1/chat/completions", json=body())
    hit = client.post("/v1/chat/completions", json=body())
    assert hit.json() == miss.json()
    assert "x-posteriorcache-billed-tokens" not in hit.headers


def test_cli_raw_usage_flag():
    from posteriorcache.gateway.__main__ import build_app, build_parser

    client = TestClient(build_app(build_parser().parse_args(["--raw-usage"])))
    client.post("/v1/chat/completions", json=body())
    hit = client.post("/v1/chat/completions", json=body())
    assert "posteriorcache" not in hit.json()["usage"]

import json

import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.response_cache import ResponseCache


def body(text="hi", **extra):
    return {"model": "m", "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": text}], **extra}


def stream_usage(client, payload) -> tuple[str, dict]:
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    with client.stream("POST", "/v1/chat/completions", json=payload) as r:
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


@pytest.mark.parametrize("options", [None, {}, {"include_usage": False}])
@pytest.mark.parametrize("temperature", [0, 1])
def test_usage_chunk_only_goes_to_clients_that_asked(options, temperature):
    """Common client code reads ``choices[0]`` of every chunk, and the usage
    chunk has no choices. The call is billed either way."""
    ledger = SpendLedger(prices={"m": (1.0, 1.0)})
    client = TestClient(create_app(MockBackend(time_scale=0), ledger=ledger))
    req = body("quiet", temperature=temperature, stream=True, stream_options=options)
    for _ in range(2):  # a miss, then (at temperature 0) a hit
        text = client.post("/v1/chat/completions", json=req).text
        assert text.endswith("data: [DONE]\n\n") and '"finish_reason":"stop"' in text
        chunks = [json.loads(ln[6:]) for ln in text.splitlines() if ln.startswith("data: {")]
        assert all(c["choices"] for c in chunks) and not any("usage" in c for c in chunks)
    (row,) = ledger.query("default")["data"]
    assert row["billed_output_tokens"] == (16 if temperature == 0 else 32)


class NoUsage(MockBackend):
    """A model server that ignores ``stream_options``: reasoning, then a call."""

    async def stream(self, body):
        self.calls += 1
        call = {"index": 0, "id": "c1", "function": {"name": "find", "arguments": "x" * 36}}
        for delta, finish in [
            ({"reasoning": "r" * 400, "reasoning_content": "r" * 400}, None),
            ({"tool_calls": [call]}, "tool_calls"),
        ]:
            yield {"id": "x", "model": "m",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.mark.parametrize("temperature", [0, 1])
def test_stream_without_usage_is_billed_for_reasoning_and_calls(temperature):
    ledger = SpendLedger(prices={"m": (1.0, 1.0)})
    client = TestClient(create_app(NoUsage(time_scale=0), ledger=ledger))
    client.post("/v1/chat/completions", json=body(temperature=temperature, stream=True))
    (row,) = ledger.query("default")["data"]
    # 400 characters of reasoning (sent under two names) and 40 of the call
    assert row["billed_output_tokens"] == 110


def test_translated_streams_still_end_with_usage():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    sent = client.post("/v1/messages", json=body(stream=True)).text
    assert '"output_tokens":16' in sent
    asked = {"model": "m", "input": "hi", "max_output_tokens": 16, "stream": True}
    assert '"output_tokens":16' in client.post("/v1/responses", json=asked).text

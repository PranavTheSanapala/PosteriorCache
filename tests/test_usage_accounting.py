from posteriorcache.gateway.anthropic import chat_to_message
from posteriorcache.gateway.usage import (
    accounting,
    partial_usage,
    served_response,
    served_usage,
    usage_headers,
)

USAGE = {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}


def test_hit_reports_prompt_as_cached_and_bills_nothing():
    out = served_usage(USAGE, "hit", dollars_per_mtok=2.0)
    assert out["prompt_tokens_details"]["cached_tokens"] == 30
    assert out["prompt_tokens"] == 30 and out["total_tokens"] == 42  # counts unchanged
    pc = out["posteriorcache"]
    assert pc["source"] == "hit"
    assert pc["billed_tokens"] == 0 and pc["saved_tokens"] == 42
    assert pc["saved_dollars"] == 42 * 2.0 / 1e6
    assert pc["billed_dollars"] == 0


def test_miss_bills_everything_and_leaves_cached_tokens_alone():
    upstream = {**USAGE, "prompt_tokens_details": {"cached_tokens": 8}}
    out = served_usage(upstream, "miss")
    assert out["prompt_tokens_details"]["cached_tokens"] == 8  # backend's own prefix cache
    assert out["posteriorcache"] == {"source": "miss", "billed_tokens": 42, "saved_tokens": 0}


def test_original_usage_is_not_mutated():
    cached = {"id": "x", "usage": dict(USAGE)}
    served_response(cached, "semantic")
    assert cached["usage"] == USAGE


def test_missing_usage_passes_through():
    assert served_usage(None, "hit") is None
    resp = {"id": "x", "choices": []}
    assert served_response(resp, "hit") is resp


def test_coalesced_is_free_and_bypass_is_billed():
    assert accounting(USAGE, "coalesced")["billed_tokens"] == 0
    assert accounting(USAGE, "bypass")["billed_tokens"] == 42


def test_headers():
    assert usage_headers(USAGE, "hit") == {
        "X-PosteriorCache-Billed-Tokens": "0", "X-PosteriorCache-Saved-Tokens": "42"
    }


def test_anthropic_translation_reads_hit_as_cache_read():
    resp = {
        "id": "chatcmpl-1", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                     "finish_reason": "stop"}],
        "usage": USAGE,
    }
    msg = chat_to_message(served_response(resp, "hit"))
    assert msg["usage"]["input_tokens"] == 0
    assert msg["usage"]["cache_read_input_tokens"] == 30
    assert msg["usage"]["output_tokens"] == 12


def test_partial_usage_counts_relayed_text_and_marks_estimate():
    u = partial_usage(20, "x" * 41)
    assert u == {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30, "estimated": True}
    assert partial_usage(20, "")["completion_tokens"] == 0
    # per-token logprobs give an exact count of generated tokens
    assert partial_usage(5, "abc", generated=3)["total_tokens"] == 8

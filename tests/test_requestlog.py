import gzip
import io
import json

import pytest

from softmaxx import requestlog
from softmaxx.gateway.response_cache import request_key
from softmaxx.requestlog import read_log

ASK = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "How do refunds work?"}]}
ANSWER = {
    "created": 1_767_000_000,
    "choices": [{"message": {"role": "assistant", "content": "Within 30 days."}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
}


def read(*records, sep="\n"):
    lines = (r if isinstance(r, str) else json.dumps(r) for r in records)
    return read_log(["-"], io.StringIO(sep.join(lines)))


def only(record):
    log = read(record)
    assert not log.skipped
    return log.requests[0]


SHAPES = {
    "as sent": ASK,
    "nested": {"request": ASK, "response": ANSWER},
    "openai batch": {"custom_id": "1", "method": "POST", "url": "/v1/chat/completions", "body": ASK},
    "helicone": {"request_body": json.dumps(ASK), "response_body": ANSWER, "request_id": "r1"},
    "http": {"request": {"method": "POST", "headers": {}, "body": ASK}},
    "litellm": {
        "id": "x", "call_type": "acompletion", "model": "m", "messages": ASK["messages"],
        "model_parameters": {"temperature": 0}, "status": "success", "error_str": None,
    },
    "flat with log fields": {**ASK, "id": "abc", "trace": "t-91", "timestamp": 1_767_000_000},
}


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_gives_the_request_the_gateway_would_have_seen(shape):
    assert request_key(only(SHAPES[shape]).body) == request_key(ASK)


def test_fields_left_out_of_a_flat_record_are_reported():
    log = read(SHAPES["flat with log fields"], SHAPES["flat with log fields"])
    assert log.left_out == {"trace": 2}


def test_a_nested_request_is_kept_whole():
    # The gateway makes an option it does not know part of the key.
    assert only({"request": {**ASK, "my_option": 1}}).body["my_option"] == 1


def test_usage_comes_from_the_log_and_is_estimated_without_it():
    known = only({"request": ASK, "response": ANSWER})
    assert (known.prompt_tokens, known.completion_tokens, known.tokens_known) == (12, 5, True)
    litellm = only({**SHAPES["litellm"], "prompt_tokens": 9, "completion_tokens": 4, "response_cost": 0.25})
    assert (litellm.tokens, litellm.dollars, litellm.tokens_known) == (13, 0.25, True)
    claude = {"input_tokens": 3, "cache_read_input_tokens": 100, "output_tokens": 7}
    assert only({"request": ASK, "response": {"usage": claude}}).tokens == 110
    guess = only({"request": ASK, "response": {"choices": ANSWER["choices"]}})
    assert not guess.tokens_known
    assert guess.prompt_tokens > 0 and guess.completion_tokens == len("Within 30 days.") // 4


@pytest.mark.parametrize("when", [
    1_767_000_000, 1_767_000_000_000, "1767000000", "2025-12-29T09:20:00Z", "2025-12-29 09:20:00",
    "2025-12-29T10:20:00.0000001+01:00", "2025-12-29 09:20:00.12 UTC",
])
def test_times_are_read_in_the_usual_spellings(when):
    assert only({**ASK, "timestamp": when}).started == pytest.approx(1_767_000_000, abs=0.2)


def test_latency_from_milliseconds_or_from_two_times():
    assert only({**ASK, "timestamp": 10, "latency_ms": 1500}).seconds == 1.5
    assert only({**SHAPES["litellm"], "startTime": 10.0, "endTime": 12.5}).seconds == 2.5


def test_what_cannot_be_replayed_is_counted_by_reason():
    hidden = {**ASK, "messages": [{"role": "user", "content": "redacted-by-litellm"}]}
    log = read(
        ASK, "{oops", {"request": ASK, "response_status": 500}, {**ASK, "status": "failure"},
        {"body": {"model": "e", "input": "embed me"}}, hidden, 7,
    )
    assert len(log.requests) == 1
    assert log.skipped == {
        requestlog.UNREADABLE: 1, requestlog.FAILED: 2, requestlog.NOT_CHAT: 2, requestlog.NO_TEXT: 1,
    }


def test_lists_single_objects_and_gzip(tmp_path):
    assert len(read(json.dumps([ASK, ASK], indent=1)).requests) == 2
    assert len(read(json.dumps(ASK, indent=1)).requests) == 1
    path = tmp_path / "log.jsonl.gz"
    path.write_bytes(gzip.compress((json.dumps(ASK) + "\n\n" + json.dumps(ASK)).encode()))
    assert len(read_log([str(path)]).requests) == 2


def test_requests_are_put_in_order_of_time_only_if_all_have_one():
    late, early = {**ASK, "timestamp": 20, "seed": 2}, {**ASK, "timestamp": 10, "seed": 1}
    assert [r.body["seed"] for r in read(late, early).in_order()] == [1, 2]
    log = read(late, early, {**ASK, "seed": 3})
    assert not log.timed
    assert [r.body["seed"] for r in log.in_order()] == [2, 1, 3]

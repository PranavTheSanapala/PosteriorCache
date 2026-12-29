import json

import pytest
from fastapi.testclient import TestClient

from softmaxx.demo import demo_workload
from softmaxx.estimate import CacheSettings, estimate, main, replay, report
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.response_cache import ResponseCache
from softmaxx.gateway.semantic import SemanticCache
from softmaxx.requestlog import RequestLog


def ask(text="hi", at=None, temperature=0, tokens=(10, 5), model="m", ms=0, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    if temperature is not None:
        body["temperature"] = temperature
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    record = {"request": body, "usage": usage, "latency_ms": ms, **extra}
    return record if at is None else {**record, "timestamp": 1_767_000_000 + at}


def log_of(*records):
    log = RequestLog()
    for record in records:
        log.add(record)
    return log


def outcomes(log, **settings):
    requests = log.in_order()
    found = replay(requests, CacheSettings(**settings), [0.0] * len(requests), log.timed)
    return dict(found.outcomes)


def test_repeats_are_saved_until_the_answer_expires():
    log = log_of(ask(at=0), ask(at=50), ask(at=101), ask("other", at=102))
    assert outcomes(log, ttl=100) == {"miss": 3, "hit": 1}


def test_age_counts_from_the_end_of_the_call_and_repeats_before_it_join():
    log = log_of(ask(at=0, ms=10_000), ask(at=5), ask(at=105), ask(at=111))
    assert outcomes(log, ttl=100) == {"miss": 2, "coalesced": 1, "hit": 1}


def test_a_full_cache_forgets_the_oldest():
    log = log_of(ask("a", at=0), ask("b", at=1), ask("a", at=2))
    assert outcomes(log, max_entries=1) == {"miss": 3}


def test_without_times_nothing_expires_and_the_report_says_so():
    log = log_of(ask(at=0), ask(at=9e6), ask())
    e = estimate(log)
    assert e.as_sent.outcomes == {"miss": 1, "hit": 2}
    assert "file order" in report(e)


def test_second_column_shows_what_temperature_zero_would_bring():
    e = estimate(log_of(ask(temperature=None), ask(temperature=0.7), ask(temperature=0.7), ask()))
    assert e.as_sent.answered == 0
    assert e.uncached_because == {"temperature above 0": 2, "no temperature set": 1}
    assert e.at_temperature_zero.answered == 3
    assert "at temperature 0" in report(e)
    assert estimate(log_of(ask(), ask())).at_temperature_zero is None


def test_dollars_from_the_log_or_from_prices():
    log = log_of(ask(cost=0.5), ask(cost=0.25), ask("new"))
    e = estimate(log)
    assert (e.dollars, e.as_sent.saved_dollars, e.unpriced) == (0.75, 0.25, 1)
    e = estimate(log, model_prices={"m": (1.0, 2.0)})
    assert e.as_sent.saved_dollars == pytest.approx((10 * 1 + 5 * 2) / 1e6)
    e = estimate(log, model_prices={"gpt": (1.0, 2.0)})
    assert (e.dollars, e.unpriced) == (0, 3)
    assert estimate(log_of(ask())).dollars is None


def test_what_another_cache_answered_is_not_claimed():
    e = estimate(log_of(ask(cost=1.0), ask(cost=1.0, cache_hit=True), ask(cost=1.0)))
    assert (e.as_sent.saved_tokens, e.as_sent.saved_dollars) == (15, 1.0)
    assert (e.tokens, e.dollars, e.already_cached) == (30, 2.0, 1)


@pytest.mark.parametrize("semantic", [None, 0.9])
def test_agrees_with_the_gateway_on_every_request(semantic):
    workload = demo_workload(150, seed=3)
    for i, item in enumerate(workload):
        if i % 5 == 0:
            del item.body["temperature"]
    cache = SemanticCache(threshold=semantic) if semantic else None
    app = create_app(MockBackend(time_scale=0), cache=ResponseCache(), semantic=cache)
    log = log_of()
    with TestClient(app) as client:
        for item in workload:
            reply = client.post("/v1/chat/completions", json=item.body)
            assert reply.status_code == 200
            log.add({"request": item.body})
    expected = {k: n for k, n in app.state.metrics.by_outcome.items() if n}
    assert outcomes(log, semantic_threshold=semantic) == expected
    assert expected["hit"] > 50 and expected["bypass"] == 30


def test_command_prints_a_report_or_json(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (ask(at=0), ask(at=60), {"input": "x"})))
    main([str(path), "--model-prices", "m=1000/2000"])
    out = capsys.readouterr().out
    assert "2 chat requests replayed, 2025-12-29 09:20 to 2025-12-29 09:21 UTC" in out
    assert "1 (50.0%)" in out and "skipped: 1 not chat requests" in out and "$0.0200" in out
    main([str(path), "--json"])
    assert json.loads(capsys.readouterr().out)["as_sent"]["answered_without_model"] == 1


def test_command_fails_on_an_empty_or_missing_log(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    path.write_text("")
    for name in (path, tmp_path / "none.jsonl"):
        with pytest.raises(SystemExit) as exc:
            main([str(name)])
        assert exc.value.code

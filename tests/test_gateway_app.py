import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from settling import settle

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.ledger import SpendLedger
from softmaxx.gateway.metrics import LatencyHistogram
from softmaxx.gateway.response_cache import ResponseCache


def body(text="hi", temperature=0):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": temperature}


def test_miss_then_hit():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    r1 = client.post("/v1/chat/completions", json=body())
    r2 = client.post("/v1/chat/completions", json=body())
    assert r1.headers["x-softmaxx"] == "miss"
    assert r2.headers["x-softmaxx"] == "hit"
    assert r1.json()["choices"] == r2.json()["choices"]
    assert r1.json()["id"] == r2.json()["id"]
    assert backend.calls == 1


def test_sampling_requests_bypass_cache():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    for _ in range(2):
        r = client.post("/v1/chat/completions", json=body(temperature=0.8))
        assert r.headers["x-softmaxx"] == "bypass"
    assert backend.calls == 2


def test_concurrent_identical_requests_are_coalesced():
    backend = MockBackend(time_scale=0)
    backend_delay = asyncio.Event()

    original = backend.complete

    async def slow_complete(b):
        await backend_delay.wait()
        return await original(b)

    backend.complete = slow_complete
    app = create_app(backend)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            tasks = [
                asyncio.create_task(client.post("/v1/chat/completions", json=body("same")))
                for _ in range(5)
            ]
            await settle()
            backend_delay.set()
            return await asyncio.gather(*tasks)

    responses = asyncio.run(scenario())
    outcomes = sorted(r.headers["x-softmaxx"] for r in responses)
    assert outcomes == ["coalesced"] * 4 + ["miss"]
    assert backend.calls == 1


def test_stats_endpoint_reports_savings():
    client = TestClient(create_app(MockBackend(time_scale=0), ResponseCache()))
    for _ in range(3):
        client.post("/v1/chat/completions", json=body())
    stats = client.get("/stats").json()
    assert stats["gateway"]["requests_hit"] == 2
    assert stats["gateway"]["saved_tokens"] > 0
    assert stats["cache"]["hit_rate"] > 0.6
    assert client.get("/healthz").json() == {"status": "ok"}


def test_category_header_drives_admission():
    ticks = iter(range(10_000))
    # Each cache call advances a fake clock by 1 s, so unseen keys expire fast.
    cache = ResponseCache(admission_threshold=0.5, horizon=5, clock=lambda: next(ticks))
    client = TestClient(create_app(MockBackend(time_scale=0), cache))
    for i in range(30):
        client.post(
            "/v1/chat/completions",
            json=body(f"job {i}"),
            headers={"X-Softmaxx-Category": "batch"},
        )
    assert cache.rejected > 0


def test_gateway_cli_builds_mock_app_with_admission():
    from softmaxx.gateway.__main__ import build_app, build_parser

    app = build_app(build_parser().parse_args(["--admission-threshold", "0.4", "--ttl", "60"]))
    assert app.state.cache.admission_threshold == 0.4
    assert app.state.cache.ttl_s == 60
    assert isinstance(app.state.backend, MockBackend)


def test_prometheus_metrics():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    client.post("/v1/chat/completions", json=body())
    client.post("/v1/chat/completions", json=body())
    text = client.get("/metrics").text
    assert 'softmaxx_requests_total{outcome="hit"} 1' in text
    assert "softmaxx_backend_calls_total 1" in text
    assert "# TYPE softmaxx_saved_tokens_total counter" in text


def test_semantic_cache_serves_rewordings():
    from softmaxx.gateway.semantic import SemanticCache

    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend, semantic=SemanticCache(threshold=0.85)))
    r1 = client.post("/v1/chat/completions", json=body("How do I reset my password?"))
    r2 = client.post("/v1/chat/completions", json=body("how do i reset my password"))
    r3 = client.post("/v1/chat/completions", json=body("What is the capital of France?"))
    assert [r.headers["x-softmaxx"] for r in (r1, r2, r3)] == ["miss", "semantic", "miss"]
    assert r2.json()["choices"] == r1.json()["choices"]
    assert backend.calls == 2


def test_gateway_cli_semantic_flag():
    from softmaxx.gateway.__main__ import build_app, build_parser

    app = build_app(build_parser().parse_args(["--semantic-threshold", "0.9"]))
    assert app.state.semantic.threshold == 0.9
    assert build_app(build_parser().parse_args([])).state.semantic is None


def test_lint_endpoint_and_counter():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    bad = {
        "model": "m",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Now: 2026-12-14T10:00:00Z"},
            {"role": "user", "content": "hi"},
        ],
    }
    r = client.post("/v1/lint", json=bad).json()
    assert r["cache_friendly"] is False
    assert r["findings"][0]["rule"] == "dynamic-content-early"
    client.post("/v1/chat/completions", json=bad)
    assert client.get("/stats").json()["gateway"]["lint_findings"] == 1
    assert "softmaxx_lint_findings_total 1" in client.get("/metrics").text


def test_latency_histogram_and_dollars_saved():
    client = TestClient(create_app(MockBackend(time_scale=0), dollars_per_mtok=10.0))
    for _ in range(3):
        client.post("/v1/chat/completions", json=body("price check"))
    stats = client.get("/stats").json()["gateway"]
    assert stats["saved_dollars"] == pytest.approx(stats["saved_tokens"] * 10 / 1e6)
    assert set(stats["mean_latency_s"]) == set(stats["latency_within_s"]) == {"hit", "miss"}
    text = client.get("/metrics").text
    assert 'softmaxx_request_seconds_count{outcome="hit"} 2' in text
    assert 'softmaxx_request_seconds_bucket{outcome="miss",le="+Inf"} 1' in text
    assert "softmaxx_saved_dollars_total" in text


def test_config_file_with_flag_override(tmp_path):
    from softmaxx.gateway.__main__ import parse_args

    cfg = tmp_path / "gw.toml"
    cfg.write_text('[gateway]\nupstream = "mock"\nport = 9000\nadmission_threshold = 0.3\n')
    args = parse_args(["--config", str(cfg), "--port", "9100"])
    assert args.upstream == "mock" and args.admission_threshold == 0.3
    assert args.port == 9100


def test_example_config_parses_and_unknown_keys_fail(tmp_path):
    from pathlib import Path

    from softmaxx.gateway.__main__ import parse_args

    example = Path(__file__).parent.parent / "examples" / "gateway.toml"
    parsed = parse_args(["--config", str(example)])
    assert parsed.admission_threshold == 0.3
    assert parsed.semantic_threshold is None  # can serve wrong answers: a choice to make
    bad = tmp_path / "bad.toml"
    bad.write_text("colour = 'blue'\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(bad)])


def _gated_backend():
    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()
    original = backend.complete

    async def slow_complete(b):
        await gate.wait()
        return await original(b)

    backend.complete = slow_complete
    return backend, gate


def test_scheduler_sheds_when_queue_is_full_but_hits_skip_it():
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    scheduler = DeadlineScheduler(1, max_queue=1)
    app = create_app(backend, scheduler=scheduler)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            gate.set()
            await client.post("/v1/chat/completions", json=body("warm"))
            gate.clear()
            tasks = [
                asyncio.create_task(client.post("/v1/chat/completions", json=body(f"q{i}")))
                for i in range(3)
            ]
            await settle()
            hit = await client.post("/v1/chat/completions", json=body("warm"))
            gate.set()
            return hit, await asyncio.gather(*tasks)

    hit, responses = asyncio.run(scenario())
    assert hit.headers["x-softmaxx"] == "hit"
    shed = [r for r in responses if r.status_code == 429]
    assert len(shed) == 1
    assert shed[0].headers["x-softmaxx"] == "shed"
    assert shed[0].json()["error"]["code"] == "queue_full"
    assert sorted(r.headers["x-softmaxx"] for r in responses) == ["miss", "miss", "shed"]
    assert scheduler.active == 0


def test_deadline_header_orders_queued_requests(arrivals):
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    order = []
    inner = backend.complete

    async def record(b):
        order.append(b["messages"][0]["content"])
        return await inner(b)

    backend.complete = record
    scheduler = DeadlineScheduler(1)
    arrived = arrivals(scheduler)
    app = create_app(backend, scheduler=scheduler, default_slo_s=60)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            first = asyncio.create_task(client.post("/v1/chat/completions", json=body("first")))
            await arrived(1)
            relaxed = asyncio.create_task(client.post("/v1/chat/completions", json=body("relaxed")))
            await arrived(2)
            urgent = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=body("urgent"),
                    headers={"X-Softmaxx-Deadline-Ms": "5000"},
                )
            )
            await arrived(3)
            gate.set()
            return await asyncio.gather(first, relaxed, urgent)

    responses = asyncio.run(scenario())
    assert all(r.status_code == 200 for r in responses)
    assert order == ["first", "urgent", "relaxed"]


def test_scheduler_metrics_and_cli_flags():
    from softmaxx.gateway.__main__ import build_app, build_parser

    app = build_app(
        build_parser().parse_args(
            ["--max-concurrency", "4", "--max-queue", "16", "--slo-ms", "2000", "--mock-time-scale", "0"]
        )
    )
    assert app.state.scheduler.max_concurrency == 4
    client = TestClient(app)
    client.post("/v1/chat/completions", json=body())
    assert client.get("/stats").json()["scheduler"]["admitted"] == 1
    text = client.get("/metrics").text
    assert 'softmaxx_shed_total{reason="deadline"} 0' in text
    assert "softmaxx_queue_depth 0" in text
    assert build_app(build_parser().parse_args([])).state.scheduler is None


def _sse_text(resp) -> tuple[str, list[dict]]:
    import json

    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    text = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
    )
    return text, chunks


def test_streamed_miss_is_cached_and_replayed_to_both_client_kinds():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    req = {**body("stream me"), "stream": True, "stream_options": {"include_usage": True}}
    r1 = client.post("/v1/chat/completions", json=req)
    assert r1.headers["x-softmaxx"] == "miss"
    assert r1.headers["content-type"].startswith("text/event-stream")
    text, chunks = _sse_text(r1)
    assert chunks[-1]["usage"]["completion_tokens"] == 32

    r2 = client.post("/v1/chat/completions", json=req)
    assert r2.headers["x-softmaxx"] == "hit"
    assert _sse_text(r2)[0] == text
    plain = client.post("/v1/chat/completions", json=body("stream me"))
    assert plain.headers["x-softmaxx"] == "hit"
    assert plain.json()["choices"][0]["message"]["content"] == text
    assert backend.calls == 1

    stats = client.get("/stats").json()["gateway"]
    assert stats["streams"] == 2 and stats["streams_aborted"] == 0
    assert stats["saved_tokens"] > 0 and set(stats["mean_ttft_s"]) == {"miss", "hit"}
    prom = client.get("/metrics").text
    assert 'softmaxx_ttft_seconds_count{outcome="hit"} 1' in prom
    assert 'softmaxx_streams_total{state="started"} 2' in prom


def test_sampled_stream_bypasses_cache():
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend))
    req = {**body("x", temperature=0.9), "stream": True}
    for _ in range(2):
        r = client.post("/v1/chat/completions", json=req)
        assert r.headers["x-softmaxx"] == "bypass"
        assert _sse_text(r)[0].startswith("mock reply")
    assert backend.calls == 2


def test_stream_holds_scheduler_slot_and_sheds_before_first_byte():
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()
    inner = backend.stream

    async def gated_stream(b):
        await gate.wait()
        async for chunk in inner(b):
            yield chunk

    backend.stream = gated_stream
    scheduler = DeadlineScheduler(1, max_queue=0)
    app = create_app(backend, scheduler=scheduler)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            first = asyncio.create_task(
                client.post("/v1/chat/completions", json={**body("a", 0.5), "stream": True})
            )
            for _ in range(500):  # a fixed sleep is flaky on a loaded machine
                if scheduler.active:
                    break
                await asyncio.sleep(0.01)
            assert scheduler.active == 1
            second = await client.post(
                "/v1/chat/completions", json={**body("b", 0.5), "stream": True}
            )
            gate.set()
            return await first, second

    first, second = asyncio.run(scenario())
    assert second.status_code == 429 and second.headers["x-softmaxx"] == "shed"
    assert first.status_code == 200 and _sse_text(first)[0]
    assert scheduler.active == 0


def test_incomplete_stream_is_not_cached():
    backend = MockBackend(time_scale=0)
    inner = backend.stream

    async def truncated(b):
        async for chunk in inner(b):
            if chunk["choices"] and chunk["choices"][0]["finish_reason"]:
                return
            yield chunk

    backend.stream = truncated
    cache = ResponseCache()
    client = TestClient(create_app(backend, cache=cache))
    r = client.post("/v1/chat/completions", json={**body("cut"), "stream": True})
    assert r.headers["x-softmaxx"] == "miss"
    assert cache.stats()["entries"] == 0


def _gated_backend():
    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()
    inner_stream, inner_complete = backend.stream, backend.complete

    async def gated_stream(b):
        backend.stream_calls = getattr(backend, "stream_calls", 0) + 1
        await gate.wait()
        async for chunk in inner_stream(b):
            yield chunk

    async def gated_complete(b):
        await gate.wait()
        return await inner_complete(b)

    backend.stream, backend.complete = gated_stream, gated_complete
    return backend, gate


def test_concurrent_identical_streams_share_one_upstream_stream():
    backend, gate = _gated_backend()
    cache = ResponseCache()
    app = create_app(backend, cache=cache)
    req = {**body("fan out"), "stream": True}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            tasks = [asyncio.create_task(client.post("/v1/chat/completions", json=req)) for _ in range(4)]
            await settle()
            plain = asyncio.create_task(client.post("/v1/chat/completions", json=body("fan out")))
            await settle()
            gate.set()
            return await asyncio.gather(*tasks), await plain

    streams, plain = asyncio.run(scenario())
    assert sorted(r.headers["x-softmaxx"] for r in streams) == ["coalesced"] * 3 + ["miss"]
    texts = {_sse_text(r)[0] for r in streams}
    assert len(texts) == 1 and all(_sse_text(r)[1] for r in streams)
    assert plain.headers["x-softmaxx"] == "coalesced"
    assert plain.json()["choices"][0]["message"]["content"] == texts.pop()
    assert backend.stream_calls == 1 and cache.stats()["entries"] == 1
    stats = app.state.metrics.as_dict()
    assert stats["backend_calls"] == 1 and stats["saved_tokens"] > 0


def test_stream_joins_inflight_plain_request():
    backend, gate = _gated_backend()
    app = create_app(backend)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            plain = asyncio.create_task(client.post("/v1/chat/completions", json=body("mixed")))
            await settle()
            streamed = asyncio.create_task(
                client.post("/v1/chat/completions", json={**body("mixed"), "stream": True})
            )
            await settle()
            gate.set()
            return await plain, await streamed

    plain, streamed = asyncio.run(scenario())
    assert plain.headers["x-softmaxx"] == "miss"
    assert streamed.headers["x-softmaxx"] == "coalesced"
    assert _sse_text(streamed)[0] == plain.json()["choices"][0]["message"]["content"]
    assert backend.calls == 1 and not hasattr(backend, "stream_calls")


def test_streamed_fanout_failure_reaches_every_waiter_and_is_not_cached():
    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()

    async def broken(b):
        await gate.wait()
        yield {"id": "x", "object": "chat.completion.chunk", "model": "m",
               "choices": [{"index": 0, "delta": {"role": "assistant", "content": "par"}, "finish_reason": None}]}
        raise ConnectionError("upstream reset")

    backend.stream = broken
    cache = ResponseCache()
    app = create_app(backend, cache=cache)
    req = {**body("boom"), "stream": True}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            async def attempt():
                try:
                    r = await client.post("/v1/chat/completions", json=req)
                    return r.text
                except ConnectionError:
                    return "error"

            tasks = [asyncio.create_task(attempt()) for _ in range(3)]
            await settle()
            gate.set()
            return await asyncio.gather(*tasks)

    results = asyncio.run(scenario())
    assert all("[DONE]" not in r for r in results)
    assert cache.stats()["entries"] == 0
    assert app.state.metrics.streams_aborted == 3
    # the failed key is no longer in flight: the next request goes upstream again
    gate.set()
    client = TestClient(app)
    assert client.post("/v1/chat/completions", json=body("boom")).headers["x-softmaxx"] == "miss"


def test_stream_coalescing_can_be_disabled():
    backend, gate = _gated_backend()
    app = create_app(backend, coalesce_streams=False)
    req = {**body("solo"), "stream": True}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            tasks = [asyncio.create_task(client.post("/v1/chat/completions", json=req)) for _ in range(3)]
            await settle()
            gate.set()
            return await asyncio.gather(*tasks)

    outcomes = [r.headers["x-softmaxx"] for r in asyncio.run(scenario())]
    assert outcomes == ["miss"] * 3 and backend.stream_calls == 3


def test_batch_priority_yields_to_interactive_and_skips_default_slo():
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    order = []
    inner = backend.complete

    async def record(b):
        order.append(b["messages"][0]["content"])
        return await inner(b)

    backend.complete = record
    # A 150 ms default SLO would shed anything queued behind the gate, but
    # batch work carries no deadline unless it sends one.
    app = create_app(backend, scheduler=DeadlineScheduler(1), default_slo_s=0.15)
    batch = {"X-Softmaxx-Priority": "batch"}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            post = client.post
            first = asyncio.create_task(post("/v1/chat/completions", json=body("first")))
            await settle()
            bulk = asyncio.create_task(post("/v1/chat/completions", json=body("bulk"), headers=batch))
            await settle()
            chat = asyncio.create_task(
                post(
                    "/v1/chat/completions",
                    json=body("chat"),
                    headers={"X-Softmaxx-Deadline-Ms": "5000"},
                )
            )
            await settle()
            await asyncio.sleep(0.3)  # past the default SLO
            gate.set()
            return await asyncio.gather(first, bulk, chat)

    responses = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert order == ["first", "chat", "bulk"]
    stats = TestClient(app).get("/stats").json()
    assert stats["gateway"]["requests_by_priority"] == {"interactive": 2, "batch": 1}
    assert stats["scheduler"]["admitted_batch"] == 1


def test_unknown_priority_is_a_400():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.post(
        "/v1/chat/completions", json=body(), headers={"X-Softmaxx-Priority": "urgent"}
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_priority"


def test_batch_reserve_cli_flags_and_metrics():
    from softmaxx.gateway.__main__ import build_app, build_parser

    args = ["--max-concurrency", "4", "--batch-reserve", "1", "--max-batch-queue", "8"]
    app = build_app(build_parser().parse_args(args + ["--mock-time-scale", "0"]))
    assert app.state.scheduler.batch_reserve == 1
    assert app.state.scheduler.max_batch_queue == 8
    assert app.state.scheduler.batch_min_slots == 0  # 4 slots are too few to give one away
    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions", json=body(), headers={"X-Softmaxx-Priority": "Batch"}
    )
    assert r.status_code == 200
    text = client.get("/metrics").text
    assert 'softmaxx_priority_requests_total{priority="batch"} 1' in text
    assert "softmaxx_batch_active 0" in text
    assert "softmaxx_batch_queue_depth 0" in text
    assert "softmaxx_batch_oldest_wait_seconds 0.0" in text
    assert "softmaxx_batch_overdue_total 0" in text

    for more, slots in (([], 1), (["--batch-min-slots", "3"], 3), (["--batch-min-slots", "0"], 0)):
        app = build_app(build_parser().parse_args(["--max-concurrency", "16", *more]))
        assert app.state.scheduler.batch_min_slots == slots
        assert app.state.scheduler.batch_beside_chat == 4
        assert app.state.scheduler.batch_chat_tokens == 2048
    app = build_app(build_parser().parse_args(["--max-concurrency", "16", "--batch-beside-chat", "2"]))
    assert app.state.scheduler.batch_beside_chat == 2
    app = build_app(build_parser().parse_args(["--max-concurrency", "16", "--batch-chat-tokens", "512"]))
    assert app.state.scheduler.batch_chat_tokens == 512


@pytest.mark.parametrize("waiter_streams", [False, True])
def test_waiters_get_the_answer_when_the_first_caller_is_cancelled(waiter_streams):
    """A timeout around the first caller must not strand the requests that
    joined its upstream call."""
    backend = MockBackend(time_scale=0)
    gate = asyncio.Event()
    original = backend.complete

    async def slow_complete(b):
        await gate.wait()
        return await original(b)

    backend.complete = slow_complete
    ledger = SpendLedger(prices={"m": (1.0, 2.0)})
    app = create_app(backend, ledger=ledger)
    url = "/v1/chat/completions"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            first = asyncio.create_task(client.post(url, json=body("same")))
            await settle()
            joined = asyncio.create_task(
                client.post(url, json=body("same") | {"stream": waiter_streams})
            )
            await settle()
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            gate.set()
            answer = await asyncio.wait_for(joined, 2)
            return answer, await client.post(url, json=body("same"))

    answer, later = asyncio.run(scenario())
    assert answer.status_code == 200
    assert answer.headers["x-softmaxx"] == "coalesced"
    assert later.headers["x-softmaxx"] == "hit"
    assert backend.calls == 1
    spent = sum(row.billed_input_tokens + row.billed_output_tokens for row in ledger.rows.values())
    assert spent == later.json()["usage"]["total_tokens"]  # the cancelled caller still pays, once


BATCH = {"X-Softmaxx-Priority": "batch"}


@pytest.mark.parametrize("extra", [{}, {"stream": True}, {"temperature": 1}, {"temperature": 1, "stream": True}])
def test_batch_prompts_are_weighed_by_length_while_chat_runs(extra):
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    scheduler = DeadlineScheduler(8, batch_chat_tokens=500)
    app = create_app(backend, scheduler=scheduler)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            def send(text, headers=None):
                req = client.post("/v1/chat/completions", json=body(text) | extra, headers=headers)
                return asyncio.create_task(req)

            tasks = [send("a chat " + "word " * 2000)]  # chat itself is not weighed
            await settle()
            tasks += [send(f"{i} " + "word " * 300, BATCH) for i in range(3)]
            await settle()
            assert scheduler.active_batch == 1 and scheduler.batch_queue_depth == 2
            assert 300 <= scheduler.active_batch_tokens <= 500
            gate.set()
            return await asyncio.gather(*tasks)

    assert [r.status_code for r in asyncio.run(scenario())] == [200] * 4
    assert scheduler.active == scheduler.active_batch == scheduler.active_batch_tokens == 0


@pytest.mark.parametrize("joiner_streams", [False, True])
def test_interactive_joiner_lifts_a_queued_batch_call(joiner_streams, arrivals):
    """A chat request identical to a queued batch line must not wait behind
    the rest of the batch job."""
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    order, inner = [], backend.complete

    async def record(b):
        order.append(b["messages"][0]["content"])
        return await inner(b)

    backend.complete = record
    scheduler = DeadlineScheduler(1)
    arrived = arrivals(scheduler)
    app = create_app(backend, scheduler=scheduler)
    url = "/v1/chat/completions"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            calls = []
            for text, headers in [("running", {}), ("bulk", BATCH), ("shared", BATCH)]:
                calls.append(asyncio.create_task(client.post(url, json=body(text), headers=headers)))
                await arrived(len(calls))
            chat = body("shared") | {"stream": joiner_streams}
            calls.append(asyncio.create_task(client.post(url, json=chat)))
            await arrived(4)
            gate.set()
            return await asyncio.wait_for(asyncio.gather(*calls), 5)

    responses = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200] * 4
    assert order == ["running", "shared", "bulk"]
    assert responses[3].headers["x-softmaxx"] == "coalesced"
    text = TestClient(app).get("/metrics").text
    assert "softmaxx_batch_promoted_total 1" in text


@pytest.mark.parametrize("joiner_streams", [False, True])
def test_joiner_is_not_shed_on_the_first_callers_deadline_and_pays_instead(joiner_streams, arrivals):
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    ledger = SpendLedger(prices={"m": (1.0, 2.0)})
    scheduler = DeadlineScheduler(1)
    arrived = arrivals(scheduler)
    app = create_app(backend, scheduler=scheduler, ledger=ledger)
    url = "/v1/chat/completions"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            running = asyncio.create_task(client.post(url, json=body("running")))
            await arrived(1)
            hurried = {"X-Softmaxx-Deadline-Ms": "50"}
            first = asyncio.create_task(client.post(url, json=body("same"), headers=hurried))
            await arrived(2)
            patient = body("same") | {"stream": joiner_streams}
            joined = asyncio.create_task(client.post(url, json=patient))
            await arrived(3)
            await asyncio.sleep(0.1)  # past the first caller's deadline
            gate.set()
            return await asyncio.wait_for(asyncio.gather(running, first, joined), 5)

    running, first, joined = asyncio.run(scenario())
    assert (running.status_code, first.status_code, joined.status_code) == (200, 429, 200)
    assert joined.headers["x-softmaxx"] == "miss"
    assert backend.calls == 2
    billed = sum(row.billed_input_tokens + row.billed_output_tokens for row in ledger.rows.values())
    again = TestClient(app).post(url, json=body("same"))
    assert again.headers["x-softmaxx"] == "hit"
    both = running.json()["usage"]["total_tokens"] + again.json()["usage"]["total_tokens"]
    assert billed == both


def _queued_stream_race(arrivals, first_headers, joiners):
    """One slot, held by another request; a stream queues behind it, then
    ``joiners`` (stream flags) ask for the same answer before it starts."""
    from softmaxx.gateway.scheduler import DeadlineScheduler

    backend, gate = _gated_backend()
    ledger = SpendLedger(prices={"m": (1.0, 2.0)})
    scheduler = DeadlineScheduler(1)
    arrived = arrivals(scheduler)
    app = create_app(backend, scheduler=scheduler, ledger=ledger)
    url = "/v1/chat/completions"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            requests = [("running", False, {}), ("bulk", False, BATCH), ("same", True, first_headers)]
            requests += [("same", streams, {}) for streams in joiners]
            calls = []
            for text, streams, headers in requests:
                post = client.post(url, json=body(text) | {"stream": streams}, headers=headers)
                calls.append(asyncio.create_task(post))
                await arrived(len(calls))
            await asyncio.sleep(0.1)  # past any 50 ms deadline
            gate.set()
            return await asyncio.wait_for(asyncio.gather(*calls), 5)

    replies = asyncio.run(scenario())
    client = TestClient(app)
    again = client.post(url, json=body("same"))
    assert again.headers["x-softmaxx"] == "hit"
    billed = sum(row.billed_input_tokens + row.billed_output_tokens for row in ledger.rows.values())
    owed = sum(r.json()["usage"]["total_tokens"] for r in (*replies[:2], again))
    assert billed == owed  # each upstream call is paid for exactly once
    scheduler = client.get("/stats").json()["scheduler"]
    assert (scheduler["active"], scheduler["active_batch"]) == (0, 0)
    return replies, backend


def test_identical_streams_share_a_call_that_is_still_queued(arrivals):
    replies, backend = _queued_stream_race(arrivals, {}, [True, False, True])
    assert [r.status_code for r in replies] == [200] * 6
    outcomes = [r.headers["x-softmaxx"] for r in replies[2:]]
    assert outcomes == ["miss", "coalesced", "coalesced", "coalesced"]
    assert backend.calls == 3


@pytest.mark.parametrize("joiner_streams", [False, True])
def test_queued_stream_outlives_its_shed_first_caller(joiner_streams, arrivals):
    replies, backend = _queued_stream_race(arrivals, {"X-Softmaxx-Deadline-Ms": "50"}, [joiner_streams])
    assert [r.status_code for r in replies] == [200, 200, 429, 200]
    assert replies[3].headers["x-softmaxx"] == "miss"
    assert backend.calls == 3


def test_latency_within_is_the_bucket_most_requests_stayed_under():
    h = LatencyHistogram(buckets=(0.1, 1, 10))
    for seconds in [0.05] * 90 + [0.5] * 8 + [60] * 2:
        h.observe(seconds)
    assert (h.within(0.5), h.within(0.95), h.within(0.99)) == (0.1, 1, None)

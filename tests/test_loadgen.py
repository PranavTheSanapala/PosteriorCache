import asyncio
import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from posteriorcache.calibrate import point_from_vllm_result
from posteriorcache.loadgen import (
    LoadConfig,
    RequestResult,
    run_load,
    shared_prefix_prompts,
    summarize,
)


def fake_server(fail_every: int = 0) -> FastAPI:
    """Streams max_tokens one-word chunks, then a usage chunk and [DONE]."""
    app = FastAPI()
    calls = {"n": 0}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        calls["n"] += 1
        if fail_every and calls["n"] % fail_every == 0:
            return StreamingResponse(iter([b"boom"]), status_code=500)
        body = await request.json()
        n = body["max_tokens"]

        async def gen():
            for i in range(n):
                await asyncio.sleep(0.001)
                chunk = {"choices": [{"index": 0, "delta": {"content": f"w{i} "}}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            usage = {"prompt_tokens": 100, "completion_tokens": n, "total_tokens": 100 + n}
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def run(cfg, prompts, app):
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            return await run_load(cfg, prompts, client=client)

    return asyncio.run(go())


def test_streaming_request_is_timed():
    cfg = LoadConfig(base_url="http://x", max_tokens=8, concurrency=2)
    results, duration = run(cfg, shared_prefix_prompts(4), fake_server())
    assert len(results) == 4 and all(r.ok for r in results)
    for r in results:
        assert r.output_tokens == 8 and r.prompt_tokens == 100
        assert 0 < r.ttft_s <= r.e2e_s
        assert r.tpot_s > 0
    assert duration > 0


def test_summary_feeds_calibration():
    cfg = LoadConfig(base_url="http://x", max_tokens=5, concurrency=3)
    results, duration = run(cfg, shared_prefix_prompts(6), fake_server())
    summary = summarize(results, cfg, duration)
    assert summary["completed"] == 6 and summary["failed"] == 0
    point = point_from_vllm_result(summary)
    assert point.input_len == 100 and point.output_len == 5
    assert point.concurrency == 3 and point.ttft_s > 0 and point.tpot_s > 0


def test_http_errors_are_counted_not_raised():
    cfg = LoadConfig(base_url="http://x", max_tokens=3, concurrency=1)
    results, duration = run(cfg, shared_prefix_prompts(4), fake_server(fail_every=2))
    summary = summarize(results, cfg, duration)
    assert summary["completed"] == 2 and summary["failed"] == 2
    assert any(r.error == "HTTP 500" for r in results)


def test_open_loop_rate_spreads_arrivals():
    cfg = LoadConfig(base_url="http://x", max_tokens=1, concurrency=16, rate=200.0)
    results, duration = run(cfg, shared_prefix_prompts(20), fake_server())
    assert all(r.ok for r in results)
    assert duration > 0.03  # ~20 arrivals at 200/s take ~0.1 s


def test_shared_prefix_prompts_reuse_prefixes():
    prompts = shared_prefix_prompts(50, prefix_tokens=20, n_prefixes=3, seed=1)
    systems = {p[0]["content"] for p in prompts}
    assert len(systems) == 3
    assert len({p[1]["content"] for p in prompts}) == 50


def test_tpot_single_token():
    assert RequestResult(ok=True, output_tokens=1, ttft_s=0.1, e2e_s=0.1).tpot_s == 0.0


def test_cli_sweep_writes_json_lines(tmp_path, monkeypatch):
    from posteriorcache import loadgen

    seen = []

    async def fake_run_load(cfg, prompts, client=None):
        seen.append(cfg.concurrency)
        return [RequestResult(ok=True, prompt_tokens=50, output_tokens=4,
                              ttft_s=0.02, e2e_s=0.05)] * len(prompts), 1.0

    monkeypatch.setattr(loadgen, "run_load", fake_run_load)
    out = tmp_path / "sweep.jsonl"
    loadgen.main(["--base-url", "http://x", "--num-prompts", "3",
                  "--concurrency", "1", "4", "--out", str(out)])
    assert seen == [1, 4]
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["max_concurrency"] for line in lines] == [1, 4]
    assert abs(point_from_vllm_result(lines[0]).tpot_s - 0.01) < 1e-9

import asyncio
import json
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from posteriorcache import compare as kit
from posteriorcache.compare import DIRECT, GATEWAY, Plan, changes, report, running_gateway, traffic


def plan(**kw) -> Plan:
    return Plan(**{"model": "m", "requests": 20, "prefix_tokens": 8, "unique_tokens": 4, **kw})


def texts(prompts) -> list[str]:
    return [json.dumps(p) for p in prompts]


@pytest.mark.parametrize("share, distinct", [(0.0, 20), (0.3, 14), (0.95, 1)])
def test_traffic_repeats_the_share_asked_for(share, distinct):
    assert len(set(texts(traffic(plan(), share, seed=1, tag="a")))) == distinct


def test_tags_separate_runs_from_the_first_word_and_change_nothing_else():
    a, b = traffic(plan(), 0.3, 1, "aaaa"), traffic(plan(), 0.3, 1, "bbbb")
    assert all(p[0]["content"].startswith("[run aaaa] ") for p in a)
    assert not set(texts(a)) & set(texts(b))
    assert [t.replace("aaaa", "bbbb") for t in texts(a)] == texts(b)


def test_paths_take_turns_and_never_share_a_prompt(monkeypatch):
    seen: list[tuple[str, set[str]]] = []

    async def fake_measure(url, plan, prompts):
        seen.append((url, set(texts(prompts))))
        return {"completed": len(prompts)}

    monkeypatch.setattr(kit, "measure", fake_measure)
    p = plan(rounds=2, repeat_shares=(0.0, 0.5))
    runs = asyncio.run(kit.compare(p, {DIRECT: "d", GATEWAY: "g"}))
    assert [url for url, _ in seen[2:]] == ["d", "g", "g", "d", "g", "d", "d", "g"]
    assert len(runs) == 8
    prompts = [prompts for _, prompts in seen]
    assert len(set().union(*prompts)) == sum(map(len, prompts))


def run_of(path, round_=0, share=0.0, **kw) -> dict:
    return {
        "round": round_, "repeat_share": share, "path": path, "completed": 10, "failed": 0,
        "first_failure": "", "served_by_gateway": 0, "joined_running_call": 0,
        "request_throughput": 1.0,
        "output_throughput": 100.0, "median_ttft_ms": 50.0, "p99_ttft_ms": 90.0,
        "median_e2el_ms": 500.0, **kw,
    }


SETUP = {
    "model": "m", "hardware": "1 x Test GPU", "server": "", "requests": 10, "concurrency": 2,
    "rounds": 2, "prefix_tokens": 8, "unique_tokens": 4, "max_tokens": 16, "gpu_price": 3.6,
}


def test_changes_are_taken_within_a_round():
    # The server got 10x slower between rounds; the gateway is 2x in each.
    runs = [run_of(DIRECT, 0, request_throughput=10.0), run_of(GATEWAY, 0, request_throughput=20.0),
            run_of(DIRECT, 1, request_throughput=1.0), run_of(GATEWAY, 1, request_throughput=2.0)]
    assert changes(runs, 0.0, "request_throughput") == [2.0, 2.0]


def test_a_failed_run_is_not_compared():
    runs = [run_of(DIRECT), run_of(GATEWAY, completed=0, failed=10, first_failure="HTTP 500")]
    assert changes(runs, 0.0, "request_throughput") == []
    text = report(SETUP, runs)
    assert "n/a" in text
    assert "0 direct, 10 through the gateway. First failure: HTTP 500" in text


def test_report_shows_cost_and_says_when_rounds_disagree():
    runs = [run_of(DIRECT, 0), run_of(GATEWAY, 0, median_ttft_ms=55.0, request_throughput=2.0),
            run_of(DIRECT, 1), run_of(GATEWAY, 1, median_ttft_ms=45.0, request_throughput=3.0)]
    text = report(SETUP, runs)
    assert "| 0% | direct |  |  | 1.00 | 100 | 50 | 90 | 500 | 10.00 |" in text
    assert "2.50x (2.00 to 3.00)" in text
    assert "1.00x (0.90 to 1.10, no clear change)" in text
    assert "Failed" not in text and "1 x Test GPU" in text


@pytest.fixture
def model_server():
    """A streaming model server on a real port that counts its chat calls."""
    app = FastAPI()
    app.state.calls = []

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "tiny", "object": "model"}]}

    @app.get("/version")
    async def version():
        return {"version": "9.9"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        app.state.calls.append(body)

        async def gen():
            for word in ("a ", "b "):
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': word}}]})}\n\n"
            end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            usage = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
            yield f"data: {json.dumps(end)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", app
    server.should_exit = True
    thread.join()


def test_end_to_end_with_a_real_gateway_process(model_server, tmp_path, monkeypatch, capsys):
    url, app = model_server
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    out = tmp_path / "results"
    args = ["--base-url", f"{url}/v1", "--requests", "20", "--rounds", "1", "--repeats", "0", "0.5",
            "--concurrency", "4", "--prefix-tokens", "8", "--ignore-eos", "--hardware", "none",
            "--out", str(out)]
    kit.main(args)
    saved = json.loads((out / "runs.json").read_text())
    assert saved["setup"]["model"] == "tiny" and saved["setup"]["server"] == "vLLM 9.9"
    served = {(r["path"], r["repeat_share"]): r["served_by_gateway"] for r in saved["runs"]}
    assert served == {(DIRECT, 0.0): 0, (GATEWAY, 0.0): 0, (DIRECT, 0.5): 0, (GATEWAY, 0.5): 10}
    # 2 warmups of 4, then 20 per run less the 10 the gateway answered.
    assert len(app.state.calls) == 8 + 4 * 20 - 10
    assert all(call["ignore_eos"] is True for call in app.state.calls)
    assert "| 50% | gateway | 50% |" in (out / "report.md").read_text()
    for file in out.iterdir():
        assert "secret-key" not in file.read_text() and url not in file.read_text()

    capsys.readouterr()
    with pytest.raises(SystemExit):  # never overwrites a paid-for run
        kit.main(args)
    assert "choose another --out" in capsys.readouterr().err


def test_gateway_that_does_not_start_shows_why():
    with pytest.raises(RuntimeError, match="unrecognized arguments: --nope"):
        with running_gateway("http://127.0.0.1:9", extra_args=["--nope"]):
            pass


@pytest.mark.parametrize("args", ["--api-keys sk-1=a,sk-2=b", "--api-keys='sk-1=a, sk-2=b'"])
def test_report_hides_api_keys(args):
    assert "sk-" not in kit._shareable(args + " --ttl 60")
    assert kit._shareable(args + " --ttl 60").endswith("*** --ttl 60")


def test_unreachable_server_is_one_line(tmp_path):
    with pytest.raises(SystemExit, match="Could not list the models"):
        kit.main(["--base-url", "http://127.0.0.1:9", "--out", str(tmp_path)])

"""Readiness and graceful drain, checked in process and on real processes."""

import json
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.__main__ import parse_args
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.drain import make_server

BODY = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}


def test_readyz_fails_while_draining_but_healthz_and_requests_do_not():
    app = create_app(MockBackend(time_scale=0))
    with TestClient(app) as client:
        assert client.get("/readyz").json() == {"status": "ready"}
        r = client.post("/v1/chat/completions", json=BODY)
        assert "connection" not in r.headers

        app.state.drain.begin()
        r = client.get("/readyz")
        assert r.status_code == 503 and r.json() == {"status": "draining", "in_flight": 0}
        assert client.get("/healthz").status_code == 200
        r = client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 200 and r.headers["connection"] == "close"

        assert client.get("/stats").json()["drain"] == {
            "draining": True,
            "in_flight": 0,
            "served_while_draining": 1,
        }
        metrics = client.get("/metrics").text
        assert "softmaxx_draining 1" in metrics
        assert "softmaxx_http_in_flight 0" in metrics


def test_make_server_rejects_bad_settings():
    app = create_app(MockBackend(time_scale=0))
    with pytest.raises(ValueError):
        make_server(app, drain_delay=-1)
    with pytest.raises(ValueError):
        make_server(app, drain_timeout=0)


def test_idle_connections_outlive_those_of_clients_and_load_balancers():
    """Whoever closes first must be the client, or it can lose a request."""
    app = create_app(MockBackend(time_scale=0))
    assert make_server(app).config.timeout_keep_alive > 60
    assert make_server(app, timeout_keep_alive=9).config.timeout_keep_alive == 9


def test_cli_defaults():
    args = parse_args([])
    assert args.drain_delay == 0 and args.drain_timeout == 20


@pytest.fixture
def gateway():
    """Start real gateway processes; yields start(*flags) -> (process, url)."""
    procs = []

    def start(*flags):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cmd = [sys.executable, "-m", "softmaxx.gateway", "--upstream=mock", f"--port={port}", *flags]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(proc)
        url = f"http://127.0.0.1:{port}"
        wait_for(lambda: status(url) == 200, 30)
        return proc, url

    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


def status(url):
    """/readyz status on a fresh connection, or None if refused."""
    try:
        return httpx.get(url + "/readyz", timeout=5).status_code
    except httpx.TransportError:
        return None


def wait_for(condition, timeout):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_sigterm_keeps_serving_for_the_delay_then_saves_the_snapshot(gateway, tmp_path):
    snap = tmp_path / "cache.jsonl"
    proc, url = gateway("--drain-delay=2", f"--cache-snapshot={snap}", "--mock-time-scale=0")
    proc.send_signal(signal.SIGTERM)
    wait_for(lambda: status(url) == 503, 2)
    r = httpx.post(url + "/v1/chat/completions", json=BODY)  # a balancer that has not noticed yet
    assert r.status_code == 200 and r.headers["connection"] == "close"
    proc.wait(timeout=15)
    assert status(url) is None
    assert snap.exists()


@pytest.mark.parametrize("second", [signal.SIGTERM, signal.SIGINT])
def test_second_signal_skips_the_delay(gateway, second):
    proc, url = gateway("--drain-delay=60")
    proc.send_signal(signal.SIGTERM)
    wait_for(lambda: status(url) == 503, 5)
    proc.send_signal(second)
    proc.wait(timeout=15)


def test_ctrl_c_exits_at_once_and_cleanly(gateway):
    proc, _ = gateway("--drain-delay=60")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=15) == 0


def test_timeout_cuts_an_endless_stream_and_still_saves(gateway, tmp_path):
    snap, ledger = tmp_path / "cache.jsonl", tmp_path / "ledger.json"
    proc, url = gateway(
        "--drain-timeout=1", f"--cache-snapshot={snap}", f"--usage-ledger={ledger}"
    )
    body = {**BODY, "stream": True, "max_tokens": 100_000}
    with httpx.stream("POST", url + "/v1/chat/completions", json=body, timeout=30) as r:
        chunks = r.iter_bytes()  # keep a reference: collecting it closes the stream
        next(chunks)
        start = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        assert time.monotonic() - start >= 1  # it did wait for the stream
    assert snap.exists()
    json.loads(ledger.read_text())


def test_kill_dash_nine_does_not_reset_a_daily_cap(gateway, tmp_path):
    ledger = tmp_path / "ledger.json"
    flags = (
        f"--usage-ledger={ledger}", "--ledger-interval=0.05",
        "--price-per-mtok=1000", "--tenant-daily-dollars=0.001",
    )
    proc, url = gateway(*flags)
    assert httpx.post(url + "/v1/chat/completions", json=BODY).status_code == 200
    journal = tmp_path / "ledger.json.journal"
    wait_for(journal.exists, 10)
    proc.kill()
    proc.wait(timeout=15)
    assert not ledger.exists()

    _, url = gateway(*flags)
    other = {**BODY, "messages": [{"role": "user", "content": "something else"}]}
    r = httpx.post(url + "/v1/chat/completions", json=other)
    assert r.status_code == 429 and r.json()["error"]["code"] == "spend_cap"
    assert httpx.get(url + "/stats").json()["ledger_journal"]["replayed_rows"] == 1
    assert "softmaxx_ledger_journal_flushes_total" in httpx.get(url + "/metrics").text

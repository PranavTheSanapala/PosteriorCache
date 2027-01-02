import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import softmaxx.demo
from softmaxx.demo import FAQ, demo_workload, format_report, local_client, main, run_demo
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.tenants import TenantLimiter


def test_workload_is_deterministic_and_mixed():
    a = demo_workload(300, seed=1)
    b = demo_workload(300, seed=1)
    assert [r.body for r in a] == [r.body for r in b]
    kinds = {r.kind for r in a}
    assert kinds == {"faq", "paraphrase", "unique"}
    assert any(r.body.get("stream") for r in a)
    faq = [r for r in a if r.kind == "faq"]
    assert all(r.body["messages"][1]["content"] in FAQ for r in faq)
    assert all(r.body["temperature"] == 0 for r in a)


def test_demo_avoids_most_backend_calls():
    workload = demo_workload(120, seed=0)
    with local_client(time_scale=0) as client:
        res = run_demo(client, workload)
    assert res.requests == 120 and res.errors == 0
    assert sum(res.outcomes.values()) == 120
    assert res.outcomes["hit"] > res.outcomes["miss"]
    assert res.outcomes["semantic"] > 0
    # every unique question must miss, and repeats must not
    unique = sum(r.kind == "unique" for r in workload)
    calls = res.stats["gateway"]["backend_calls"]
    assert unique <= calls == res.answered - res.avoided
    assert res.avoided_frac > 0.5
    assert res.stats["gateway"]["saved_tokens"] > 0
    report = format_report(res)
    assert "never reached the model" in report and "| hit |" in report


def test_cli_runs_in_process(capsys):
    main(["--requests", "40", "--time-scale", "0"])
    out = capsys.readouterr().out
    assert "Sent 40 chat requests" in out
    assert "dollars saved" in out


def keyed_gateway(*_, **__):
    return TestClient(create_app(
        MockBackend(time_scale=0), tenants=TenantLimiter(api_keys={"sk-a": "a"})))


def test_a_refused_demo_does_not_claim_savings(monkeypatch, capsys):
    monkeypatch.setattr(softmaxx.demo, "local_client", keyed_gateway)
    with pytest.raises(SystemExit) as stopped:
        main(["--requests", "5"])
    out = capsys.readouterr().out
    assert stopped.value.code == 1
    assert "(5 errors)" in out and "HTTP 401" in out and "never reached" not in out


def test_an_ordinary_key_gets_its_own_numbers_without_stats():
    with keyed_gateway() as client:
        res = run_demo(client, demo_workload(60, seed=0), api_key="sk-a")
    misses = res.outcomes["miss"]
    assert misses > 0 and res.avoided == 60 - misses
    report = format_report(res)
    assert f"{60 - misses} of 60 answers" in report and "may not read /stats" in report


def test_a_second_demo_counts_only_its_own_savings():
    with local_client(time_scale=0) as client:
        first = run_demo(client, demo_workload(40, seed=0))
        second = run_demo(client, demo_workload(40, seed=0))
    total = second.stats["gateway"]["saved_tokens"]
    assert 0 < second.saved("saved_tokens") == total - first.saved("saved_tokens")


def test_the_demo_prints_nothing_but_its_report():
    """In a process of its own, as a user runs it: no warnings from the libraries below,
    and a local connection that does not wait for Nagle's algorithm (40 ms a hit)."""
    run = subprocess.run(
        [sys.executable, "-m", "softmaxx.demo", "--requests", "60"],
        capture_output=True, text=True, timeout=60, check=True,
    )
    assert run.stderr == ""
    assert run.stdout.startswith("Sent 60 chat requests")
    hit = re.search(r"\| hit \| \d+ \| \d+% \| ([\d.]+) ms", run.stdout)
    assert float(hit.group(1)) < 35

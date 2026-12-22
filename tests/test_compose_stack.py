"""The docker-compose example must stay in step with the CLI and the metrics
endpoint: its gateway flags parse, the app it describes builds and serves
/metrics, and Prometheus scrapes the right target."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
from fastapi.testclient import TestClient  # noqa: E402

from posteriorcache.gateway.__main__ import build_app, parse_args  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load(name):
    return yaml.safe_load((EXAMPLES / name).read_text())


def test_gateway_command_builds_a_working_app(tmp_path):
    compose = load("docker-compose.yml")
    cmd = compose["services"]["gateway"]["command"]
    assert cmd[0] == "posteriorcache-gateway"
    args = parse_args(cmd[1:])
    assert args.host == "0.0.0.0" and args.port == 8080
    assert args.mock_replicas == 2 and args.route == "cache_aware"
    grace = compose["services"]["gateway"]["stop_grace_period"]
    assert int(grace.removesuffix("s")) > args.drain_delay + args.drain_timeout
    args.cache_snapshot = str(tmp_path / "cache.jsonl")  # /data only exists in the container
    assert args.batch_state_dir == "/data/batches"
    args.batch_state_dir = str(tmp_path / "batches")
    with TestClient(build_app(args)) as client:
        body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
        for _ in range(3):
            assert client.post("/v1/chat/completions", json=body).status_code == 200
        metrics = client.get("/metrics").text
    assert "posteriorcache_requests_total" in metrics


def test_prometheus_scrapes_the_gateway():
    compose = load("docker-compose.yml")
    prom = load("prometheus.yml")
    job = prom["scrape_configs"][0]
    assert job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["gateway:8080"]
    assert "8080:8080" in compose["services"]["gateway"]["ports"]


def test_demo_service_targets_the_gateway():
    compose = load("docker-compose.yml")
    demo = compose["services"]["demo"]
    assert demo["command"][0] == "posteriorcache-demo"
    assert "--url=http://gateway:8080" in demo["command"]
    assert demo["depends_on"]["gateway"]["condition"] == "service_healthy"
    pyproject = (EXAMPLES.parent / "pyproject.toml").read_text()
    assert 'posteriorcache-demo = "posteriorcache.entrypoints:demo"' in pyproject

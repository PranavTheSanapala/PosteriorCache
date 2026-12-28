"""Tests against a real model server, run only when one is named:

    SOFTMAXX_REAL_UPSTREAM=http://localhost:8000/v1 pytest tests/real_server

The server must serve one reasoning model that can call tools. CI starts vLLM and
llama.cpp on a CPU with Qwen3-0.6B (.github/workflows/real-model.yml). The checks are about the
protocol, not about how clever a small model's answers are.
"""

import contextlib
import os
import socket
import subprocess
import sys
import time

import httpx
import pytest

UPSTREAM = os.environ.get("SOFTMAXX_REAL_UPSTREAM", "").rstrip("/")


def pytest_collection_modifyitems(items):
    if not UPSTREAM:
        skip = pytest.mark.skip(reason="SOFTMAXX_REAL_UPSTREAM is not set")
        for item in items:
            if "real_server" in str(item.path):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def upstream():
    """The model server's address without /v1."""
    return UPSTREAM.removesuffix("/v1")


@pytest.fixture(scope="session")
def served():
    return httpx.get(f"{UPSTREAM}/models", timeout=30).json()["data"][0]


@pytest.fixture(scope="session")
def model(served):
    return served["id"]


@pytest.fixture(scope="session")
def dialect(served):
    """The ``--reasoning-control`` for this server."""
    return "llamacpp" if served.get("owned_by") == "llamacpp" else "vllm"


@contextlib.contextmanager
def running_gateway(*flags):
    """A gateway in a process of its own, started as a user would."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, "-m", "softmaxx.gateway", "--port", str(port), *flags]
    process = subprocess.Popen(command)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                httpx.get(f"{url}/healthz").raise_for_status()
                break
            except httpx.HTTPError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=30)


@pytest.fixture(scope="session")
def gateway(dialect):
    with running_gateway("--upstream", UPSTREAM, "--reasoning-control", dialect) as url:
        yield url


@pytest.fixture
def routing_gateway():
    """A gateway that takes the one server for two replicas."""
    with running_gateway("--upstream", f"{UPSTREAM},{UPSTREAM}") as url:
        yield url


@pytest.fixture(scope="session")
def openai_client(gateway):
    openai = pytest.importorskip("openai")
    return openai.OpenAI(base_url=f"{gateway}/v1", api_key="x", max_retries=0, timeout=120)


@pytest.fixture(scope="session")
def anthropic_client(gateway):
    anthropic = pytest.importorskip("anthropic")
    return anthropic.Anthropic(base_url=gateway, api_key="x", max_retries=0, timeout=120)

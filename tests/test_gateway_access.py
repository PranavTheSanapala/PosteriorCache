"""Who may read /stats and /metrics, and how large a request may be."""

import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.__main__ import build_app, parse_args
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.tenants import TenantLimiter

KEYS = {"sk-a": "team-a", "sk-ops": "ops"}


def make(keys=None, **settings):
    tenants = TenantLimiter(api_keys=keys) if keys else None
    return TestClient(create_app(MockBackend(time_scale=0), tenants=tenants, **settings))


def key(value):
    return {"Authorization": f"Bearer {value}"} if value else {}


@pytest.mark.parametrize("page", ["/stats", "/metrics"])
@pytest.mark.parametrize(("settings", "opens", "closed"), [
    ({}, [None, "anything"], []),
    ({"metrics_token": "t"}, ["t"], [None, "x"]),
    ({"keys": KEYS}, [], [None, "sk-a", "sk-ops", "x"]),
    ({"keys": KEYS, "ledger_admins": ["ops"]}, ["sk-ops"], [None, "sk-a", "x"]),
    ({"keys": KEYS, "metrics_token": "t"}, ["t"], [None, "sk-a", "x"]),
], ids=["no-keys", "token", "keys", "keys+admin", "keys+token"])
def test_operator_pages(page, settings, opens, closed):
    client = make(**settings)
    assert [client.get(page, headers=key(k)).status_code for k in opens] == [200] * len(opens)
    assert [client.get(page, headers=key(k)).status_code for k in closed] == [401] * len(closed)
    assert client.get("/healthz").status_code == client.get("/readyz").status_code == 200


def chat(size):
    return {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "x" * size}]}


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_a_large_body_is_refused_and_a_small_one_is_not(path, chunked):
    client = make(max_body_bytes=10_000)

    def post(size):
        content = client.build_request("POST", path, json=chat(size)).content
        parts = (content[i : i + 1000] for i in range(0, len(content), 1000))
        return client.post(path, content=parts if chunked else content,
                           headers={"content-type": "application/json"})

    assert post(5_000).status_code == 200
    refused = post(50_000)
    assert refused.status_code == 413
    assert "0.01 MB" in refused.json()["error"]["message"]
    assert (refused.json().get("type") == "error") == (path == "/v1/messages")
    assert post(5_000).status_code == 200


def test_flags():
    client = TestClient(build_app(parse_args(
        ["--upstream", "mock", "--metrics-token", "t", "--max-body-mb", "0.001"])))
    assert client.get("/stats").status_code == 401
    assert client.get("/stats", headers=key("t")).status_code == 200
    assert client.post("/v1/chat/completions", json=chat(2_000)).status_code == 413

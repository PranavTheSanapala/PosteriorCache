import pytest
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.tenants import TenantLimiter

URL = "/v1/chat/completions"


def body(text="hi", **extra):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, **extra}


def as_tenant(name):
    return {"X-PosteriorCache-Tenant": name}


def client_for(scope, cache=None, semantic=None):
    backend = MockBackend(time_scale=0)
    app = create_app(backend, cache, semantic, tenants=TenantLimiter(), cache_scope=scope)
    return TestClient(app), backend


def test_shared_scope_reuses_across_tenants_and_records_owner():
    client, backend = client_for("shared")
    assert client.post(URL, json=body(), headers=as_tenant("a")).headers["x-posteriorcache"] == "miss"
    assert client.post(URL, json=body(), headers=as_tenant("b")).headers["x-posteriorcache"] == "hit"
    assert backend.calls == 1
    assert client.get("/stats").json()["cache"]["owners"] == {"a": 1}


@pytest.mark.parametrize("stream", [False, True])
def test_tenant_scope_isolates_answers(stream):
    client, backend = client_for("tenant")
    outcomes = [
        client.post(URL, json=body(stream=stream), headers=as_tenant(t)).headers["x-posteriorcache"]
        for t in ("a", "b", "a", "b")
    ]
    assert outcomes == ["miss", "miss", "hit", "hit"]
    assert client.get("/stats").json()["gateway"]["backend_calls"] == 2
    assert client.get("/stats").json()["cache"]["owners"] == {"a": 1, "b": 1}


def test_tenant_scope_isolates_semantic_cache():
    semantic = SemanticCache(threshold=0.5)
    client, _ = client_for("tenant", semantic=semantic)
    client.post(URL, json=body("what is the capital of france"), headers=as_tenant("a"))
    near = body("what is the capital of france?")
    assert client.post(URL, json=near, headers=as_tenant("b")).headers["x-posteriorcache"] == "miss"
    assert client.post(URL, json=near, headers=as_tenant("a")).headers["x-posteriorcache"] in ("hit", "semantic")


def test_fair_share_keeps_quiet_tenant_cached_under_flood():
    cache = ResponseCache(max_entries=4, fair_share=True)
    client, _ = client_for("shared", cache=cache)
    client.post(URL, json=body("quiet"), headers=as_tenant("quiet"))
    for i in range(20):
        client.post(URL, json=body(f"flood {i}"), headers=as_tenant("noisy"))
    assert client.post(URL, json=body("quiet"), headers=as_tenant("quiet")).headers["x-posteriorcache"] == "hit"
    text = client.get("/metrics").text
    assert 'posteriorcache_cache_owner_entries{owner="quiet"} 1' in text
    assert "posteriorcache_cache_evicted_total 17" in text


def test_bad_scope_and_cli_flags():
    from posteriorcache.gateway.__main__ import build_app, build_parser

    with pytest.raises(ValueError):
        create_app(MockBackend(time_scale=0), cache_scope="global")
    app = build_app(build_parser().parse_args(["--cache-scope", "tenant", "--cache-fair-share"]))
    assert app.state.cache.fair_share is True
    assert build_app(build_parser().parse_args([])).state.cache.fair_share is False

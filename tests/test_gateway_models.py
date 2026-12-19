import asyncio

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import (
    MockBackend,
    OpenAICompatibleBackend,
    list_models,
)
from posteriorcache.gateway.cascade import CascadeBackend
from posteriorcache.gateway.router import ReplicaRouter


def ids(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    payload = r.json()
    assert payload["object"] == "list"
    assert all(m["object"] == "model" for m in payload["data"])
    return [m["id"] for m in payload["data"]]


def test_mock_backend_lists_its_model():
    client = TestClient(create_app(MockBackend(time_scale=0, model_id="tiny")))
    assert ids(client) == ["tiny"]
    assert client.get("/v1/models/tiny").json()["id"] == "tiny"


def test_unknown_model_is_404_like_openai():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    r = client.get("/v1/models/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_pinned_models_override_backend():
    client = TestClient(create_app(MockBackend(time_scale=0), models=["a", "b", "a"]))
    assert ids(client) == ["a", "b"]


def test_model_ids_with_slashes():
    client = TestClient(create_app(MockBackend(time_scale=0, model_id="Qwen/Qwen3-8B")))
    assert client.get("/v1/models/Qwen/Qwen3-8B").status_code == 200


def test_cascade_lists_alias_then_pinned_and_listed_models():
    small, large = MockBackend(time_scale=0, model_id="s"), MockBackend(time_scale=0, model_id="L")
    cascade = CascadeBackend(small, large, small_model="small-8b", alias="auto")
    client = TestClient(create_app(cascade))
    assert ids(client) == ["auto", "small-8b", "L"]


def test_router_merges_replicas_and_skips_down_ones():
    class Down(MockBackend):
        async def models(self):
            raise httpx.ConnectError("down")

    replicas = [MockBackend(time_scale=0, model_id="m"), Down(time_scale=0)]
    router = ReplicaRouter(replicas + [MockBackend(time_scale=0, model_id="n")])
    client = TestClient(create_app(router))
    assert ids(client) == ["m", "n"]


def test_backend_without_models_lists_nothing():
    class Bare:
        async def complete(self, body):
            return {}

    assert asyncio.run(list_models(Bare())) == []


def test_openai_backend_proxies_upstream_models():
    upstream = FastAPI()

    @upstream.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "llama", "object": "model"}]}

    backend = OpenAICompatibleBackend("http://upstream/v1")
    backend.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=upstream), base_url="http://upstream/v1"
    )
    client = TestClient(create_app(backend))
    assert ids(client) == ["llama"]


def test_upstream_failure_is_502():
    class Broken(MockBackend):
        async def models(self):
            raise httpx.ConnectError("refused")

    r = TestClient(create_app(Broken(time_scale=0))).get("/v1/models")
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


def test_cli_served_models_flag_and_toml_list(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, parse_args

    app = build_app(parse_args(["--served-models", "a, b"]))
    assert ids(TestClient(app)) == ["a", "b"]
    config = tmp_path / "gw.toml"
    config.write_text('served_models = ["x"]\n')
    assert ids(TestClient(build_app(parse_args(["--config", str(config)])))) == ["x"]
    assert ids(TestClient(build_app(parse_args([])))) == ["mock"]

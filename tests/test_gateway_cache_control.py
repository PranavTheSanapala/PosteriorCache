from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.semantic import SemanticCache

URL = "/v1/chat/completions"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def body(text="price of AAPL?", stream=False):
    out = {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0}
    if stream:
        out["stream"] = True
    return out


def setup(**kw):
    clock = Clock()
    backend = MockBackend(time_scale=0)
    cache = ResponseCache(clock=clock)
    return clock, backend, TestClient(create_app(backend, cache=cache, **kw))


def test_no_cache_refreshes_entry():
    clock, backend, client = setup()
    client.post(URL, json=body())
    clock.t = 50
    r = client.post(URL, json=body(), headers={"Cache-Control": "no-cache"})
    assert r.headers["x-posteriorcache"] == "miss"
    assert backend.calls == 2
    clock.t = 60
    hit = client.post(URL, json=body())
    assert hit.headers["x-posteriorcache"] == "hit"
    assert hit.headers["age"] == "10"  # the refreshed entry, not the original


def test_max_age_serves_fresh_and_skips_stale():
    clock, backend, client = setup()
    client.post(URL, json=body())
    clock.t = 20
    fresh = client.post(URL, json=body(), headers={"Cache-Control": "max-age=30"})
    assert fresh.headers["x-posteriorcache"] == "hit" and fresh.headers["age"] == "20"
    clock.t = 45
    stale = client.post(URL, json=body(), headers={"Cache-Control": "max-age=30"})
    assert stale.headers["x-posteriorcache"] == "miss"
    assert backend.calls == 2
    stats = client.get("/stats").json()
    assert stats["cache"]["stale"] == 1
    assert stats["gateway"]["cache_control"]["max_age"] == 2


def test_no_store_does_not_cache():
    _, backend, client = setup()
    client.post(URL, json=body(), headers={"Cache-Control": "no-store"})
    r = client.post(URL, json=body())
    assert r.headers["x-posteriorcache"] == "miss"
    assert backend.calls == 2


def test_ttl_header_shortens_lifetime():
    clock, backend, client = setup()
    client.post(URL, json=body(), headers={"X-PosteriorCache-TTL": "5"})
    clock.t = 4
    assert client.post(URL, json=body()).headers["x-posteriorcache"] == "hit"
    clock.t = 6
    assert client.post(URL, json=body()).headers["x-posteriorcache"] == "miss"
    assert backend.calls == 2


def test_streaming_honours_directives():
    clock, backend, client = setup()
    client.post(URL, json=body())
    clock.t = 40
    hit = client.post(URL, json=body(stream=True))
    assert hit.headers["x-posteriorcache"] == "hit" and hit.headers["age"] == "40"
    r = client.post(URL, json=body(stream=True), headers={"Cache-Control": "max-age=10"})
    assert r.headers["x-posteriorcache"] == "miss"
    assert "[DONE]" in r.text
    assert backend.calls == 2
    clock.t = 41
    again = client.post(URL, json=body())
    assert again.headers["age"] == "1"  # the streamed refresh was stored


def test_max_age_skips_semantic_cache():
    clock, backend, client = setup(semantic=SemanticCache(threshold=0.5))
    client.post(URL, json=body("price of AAPL today?"))
    near = client.post(URL, json=body("price of AAPL today"))
    assert near.headers["x-posteriorcache"] == "semantic"
    r = client.post(URL, json=body("price of AAPL today"), headers={"Cache-Control": "max-age=60"})
    assert r.headers["x-posteriorcache"] == "miss"


def test_metrics_expose_directives():
    _, _, client = setup()
    client.post(URL, json=body(), headers={"Cache-Control": "no-cache, no-store"})
    text = client.get("/metrics").text
    assert 'posteriorcache_cache_control_total{directive="no_cache"} 1' in text
    assert 'posteriorcache_cache_control_total{directive="no_store"} 1' in text
    assert "posteriorcache_cache_stale_total 0" in text

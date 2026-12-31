import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.cascade import CascadeBackend
from softmaxx.gateway.ledger import SpendLedger
from softmaxx.gateway.tenants import (
    ANONYMOUS,
    OTHERS,
    RateLimited,
    TenantLimiter,
    TokenBucket,
    UnknownKey,
    key_name,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_token_bucket_refills_up_to_capacity():
    b = TokenBucket(rate=2.0, capacity=4.0, now=0.0)
    b.level = 0.0
    b.refill(1.0)
    assert b.level == 2.0
    b.refill(10.0)
    assert b.level == 4.0
    assert b.wait_for(5.0) == pytest.approx(0.5)


def test_identify_by_header_key_or_anonymous():
    lim = TenantLimiter()
    assert lim.identify({}) == ANONYMOUS
    assert lim.identify({"authorization": "Bearer sk-1"}) == key_name("sk-1")
    assert lim.identify({"x-softmaxx-tenant": "team-a", "authorization": "Bearer sk-1"}) == "team-a"


def test_the_key_of_a_nameless_tenant_is_shown_nowhere():
    lim, ledger = TenantLimiter(), SpendLedger()
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=lim, ledger=ledger))
    sent = client.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer sk-secret"})
    assert sent.status_code == 200
    for path in ("/stats", "/metrics"):
        page = client.get(path).text
        assert key_name("sk-secret") in page
        assert "sk-secret" not in page
    assert list(ledger.tenants()) == [key_name("sk-secret")]


def test_a_name_made_from_a_key_cannot_be_claimed():
    lim, seen = TenantLimiter(), key_name("sk-1")
    assert lim.identify({"x-softmaxx-tenant": seen}) == ANONYMOUS
    assert lim.identify({"x-softmaxx-tenant": seen, "authorization": "Bearer sk-2"}) == key_name("sk-2")


@pytest.mark.parametrize("written", ["sk-1", key_name("sk-1")])
def test_a_nameless_tenant_is_configured_by_key_or_by_name(written):
    lim = TenantLimiter(rps=1, burst=1, overrides={written: {"rps": 9, "burst": 2}}, clock=FakeClock())
    tenant = lim.identify({"authorization": "Bearer sk-1"})
    lim.admit(tenant)
    lim.admit(tenant)


def test_key_table_maps_and_rejects_unknown_keys():
    lim = TenantLimiter(api_keys={"sk-a": "alice"})
    assert lim.identify({"authorization": "Bearer sk-a"}) == "alice"
    with pytest.raises(UnknownKey):
        lim.identify({"authorization": "Bearer sk-x"})
    with pytest.raises(UnknownKey):
        lim.identify({"x-softmaxx-tenant": "alice"})  # header can't impersonate


def test_request_bucket_throttles_burst_then_refills():
    clock = FakeClock()
    lim = TenantLimiter(rps=2, burst=3, clock=clock)
    for _ in range(3):
        lim.admit("a")
    with pytest.raises(RateLimited) as exc:
        lim.admit("a")
    assert exc.value.reason == "requests"
    assert exc.value.retry_after == pytest.approx(0.5)
    lim.admit("b")  # other tenants are unaffected
    clock.now = 0.5
    lim.admit("a")
    assert lim.usage["a"].requests == 4 and lim.usage["a"].throttled == 1


def test_token_budget_charges_only_backend_outcomes():
    clock = FakeClock()
    lim = TenantLimiter(tokens_per_minute=600, clock=clock)  # 10 tokens/s
    lim.admit("a")
    lim.check_budget("a")
    lim.record("a", "miss", 500)
    lim.record("a", "hit", 500)  # free: answered from cache
    lim.check_budget("a")  # 100 left
    lim.record("a", "miss", 300)  # overdraw to -200
    with pytest.raises(RateLimited) as exc:
        lim.check_budget("a")
    assert exc.value.reason == "tokens"
    assert exc.value.retry_after == pytest.approx(20.1)
    clock.now = 21.0
    lim.check_budget("a")
    s = lim.stats()["a"]
    assert s["backend_tokens"] == 800 and s["saved_tokens"] == 500
    assert s["by_outcome"] == {"miss": 2, "hit": 1}


def test_overrides_give_a_tenant_its_own_limits():
    lim = TenantLimiter(rps=1, burst=1, overrides={"vip": {"rps": 100, "burst": 100}}, clock=FakeClock())
    lim.admit("free")
    with pytest.raises(RateLimited):
        lim.admit("free")
    for _ in range(50):
        lim.admit("vip")


def test_no_limits_means_accounting_only():
    lim = TenantLimiter(clock=FakeClock())
    for _ in range(1000):
        lim.admit("a")
        lim.check_budget("a")
    lim.record("a", "miss", 10)
    assert lim.stats()["a"]["requests"] == 1000
    assert "token_budget_remaining" not in lim.stats()["a"]


# --- gateway integration -------------------------------------------------



def body(text="hi", **extra):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, **extra}


def test_gateway_throttles_one_tenant_and_not_another():
    clock = FakeClock()
    lim = TenantLimiter(rps=1, burst=2, clock=clock)
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=lim))
    noisy = {"X-Softmaxx-Tenant": "noisy"}
    codes = [client.post("/v1/chat/completions", json=body(str(i)), headers=noisy).status_code for i in range(4)]
    assert codes == [200, 200, 429, 429]
    r = client.post("/v1/chat/completions", json=body("x"), headers=noisy)
    assert r.headers["x-softmaxx"] == "throttled"
    assert r.headers["retry-after"] == "1"
    assert r.json()["error"]["type"] == "rate_limit_exceeded"
    quiet = client.post("/v1/chat/completions", json=body("q"), headers={"X-Softmaxx-Tenant": "quiet"})
    assert quiet.status_code == 200
    stats = client.get("/stats").json()
    assert stats["tenants"]["noisy"]["throttled"] == 3
    assert stats["gateway"]["requests_throttled"] == 3


def test_cache_hits_are_free_against_the_token_budget():
    clock = FakeClock()
    lim = TenantLimiter(tokens_per_minute=1, clock=clock)  # one miss overdraws it
    backend = MockBackend(time_scale=0)
    client = TestClient(create_app(backend, tenants=lim))
    assert client.post("/v1/chat/completions", json=body("a")).headers["x-softmaxx"] == "miss"
    for _ in range(3):  # repeats come from cache: allowed despite the empty budget
        assert client.post("/v1/chat/completions", json=body("a")).headers["x-softmaxx"] == "hit"
    r = client.post("/v1/chat/completions", json=body("new prompt"))
    assert r.status_code == 429 and r.json()["error"]["code"] == "tokens"
    assert backend.calls == 1
    s = lim.stats()["anonymous"]
    assert s["saved_tokens"] == 3 * s["backend_tokens"] > 0


def test_streamed_miss_is_charged_and_budget_blocks_next_stream():
    lim = TenantLimiter(tokens_per_minute=1, clock=FakeClock())
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=lim))
    r = client.post("/v1/chat/completions", json=body("s", stream=True))
    assert r.status_code == 200 and "[DONE]" in r.text
    assert lim.stats()["anonymous"]["backend_tokens"] > 0
    r2 = client.post("/v1/chat/completions", json=body("t", stream=True))
    assert r2.status_code == 429


def test_api_keys_required_when_configured_and_metrics_exported():
    lim = TenantLimiter(api_keys={"sk-a": "alice"}, clock=FakeClock())
    client = TestClient(create_app(MockBackend(time_scale=0), tenants=lim, metrics_token="metrics"))
    assert client.post("/v1/chat/completions", json=body()).status_code == 401
    bad = client.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401 and bad.json()["error"]["code"] == "invalid_api_key"
    ok = client.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer sk-a"})
    assert ok.status_code == 200
    text = client.get("/metrics", headers={"Authorization": "Bearer metrics"}).text
    assert 'softmaxx_tenant_requests_total{tenant="alice"} 1' in text
    assert 'softmaxx_tenant_tokens_total{tenant="alice",source="backend"}' in text


def test_cli_builds_tenant_limiter(tmp_path):
    from softmaxx.gateway.__main__ import build_app, build_parser, parse_args

    assert build_app(build_parser().parse_args([])).state.tenants is None
    app = build_app(build_parser().parse_args(["--tenant-rps", "5", "--api-keys", "k1=a,k2=b"]))
    assert app.state.tenants.api_keys == {"k1": "a", "k2": "b"}
    cfg = tmp_path / "g.toml"
    cfg.write_text(
        "[gateway]\ntenant_tpm = 1000\n[gateway.api_keys]\nsk-x = \"team-x\"\n"
        "[gateway.tenant_limits.team-x]\ntokens_per_minute = 50000\n"
    )
    lim = build_app(parse_args(["--config", str(cfg)])).state.tenants
    assert lim.api_keys == {"sk-x": "team-x"}
    assert lim._setting("team-x", "tokens_per_minute") == 50000
    assert lim._setting("other", "tokens_per_minute") == 1000


def test_caps_and_admins_can_be_written_as_keys(tmp_path):
    from softmaxx.gateway.__main__ import build_app, parse_args

    cfg = tmp_path / "gw.toml"
    cfg.write_text(
        "[gateway]\ntenant_rps = 100\nledger_admins = \"sk-ops\"\n[gateway.tenant_caps]\nsk-x = 0.5\n"
    )
    client = TestClient(build_app(parse_args(["--config", str(cfg)])))
    mine = client.get("/v1/usage", headers={"Authorization": "Bearer sk-x"}).json()
    assert mine["budget"]["cap_dollars"] == 0.5
    others = "/v1/usage?tenant=someone"
    assert client.get(others, headers={"Authorization": "Bearer sk-x"}).status_code == 403
    assert client.get(others, headers={"Authorization": "Bearer sk-ops"}).status_code == 200


def test_names_clients_make_up_do_not_pile_up():
    lim = TenantLimiter(rps=1, burst=1, tokens_per_minute=600, clock=FakeClock(), max_tenants=2)
    for i in range(50):
        lim.admit(f"visitor {i}")
        lim.record(f"visitor {i}", "miss", 10)
    lim.record("visitor 0", "hit", 5)  # was dropped while its request ran
    assert len(lim.usage) == len(lim.requests) == len(lim.tokens) == 2
    stats = lim.stats()
    assert set(stats) == {"visitor 48", "visitor 49", OTHERS}
    assert sum(row["requests"] for row in stats.values()) == 50
    assert sum(row["backend_tokens"] for row in stats.values()) == 500
    assert stats[OTHERS]["by_outcome"] == {"miss": 48, "hit": 1}
    with pytest.raises(RateLimited):
        lim.admit("visitor 49")  # one that is known is still held to its limit


def test_tenants_with_a_key_are_all_kept():
    lim = TenantLimiter(api_keys={f"k{i}": f"t{i}" for i in range(5)}, max_tenants=2)
    for i in range(5):
        lim.admit(f"t{i}")
    assert len(lim.stats()) == 5


def test_a_quote_in_a_name_does_not_break_the_metrics_page():
    small = MockBackend()
    cascade = CascadeBackend(small, small, min_logprob=-9.0, alias=None)
    with TestClient(create_app(cascade, tenants=TenantLimiter(), ledger=SpendLedger(default_price=(1.0, 1.0)))) as client:
        name = 'the "big\\ one'
        headers = {"X-Softmaxx-Tenant": name, "X-Softmaxx-Category": name}
        body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
        assert client.post("/v1/chat/completions", json=body, headers=headers).status_code == 200
        page = client.get("/metrics").text
    named = [line for line in page.splitlines() if "big" in line]
    assert len(named) >= 7
    assert all('="the \\"big\\\\ one"' in line for line in named)
